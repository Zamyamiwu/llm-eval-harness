from __future__ import annotations

import re
import time
from typing import Any

from llm_eval.graders._extract import extract_json_value
from llm_eval.interfaces import BaseGrader
from llm_eval.models import EvalTask, GradeResult, GraderType, ModelResponse


def _matches_type(value: Any, type_spec: str) -> bool:
    normalized = type_spec.strip().lower()
    if normalized in {"str", "string"}:
        return isinstance(value, str)
    if normalized in {"int", "integer"}:
        return isinstance(value, int) and not isinstance(value, bool)
    if normalized == "float":
        return isinstance(value, float)
    if normalized == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if normalized in {"bool", "boolean"}:
        return isinstance(value, bool)
    if normalized in {"list", "array"}:
        return isinstance(value, list)
    if normalized in {"dict", "object"}:
        return isinstance(value, dict)
    if normalized in {"null", "none"}:
        return value is None
    if normalized == "any":
        return True
    raise ValueError(f"Unsupported type specification in task.expected: {type_spec!r}")


def _strict_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) != isinstance(expected, bool):
        return False
    if isinstance(actual, dict) and isinstance(expected, dict):
        if set(actual.keys()) != set(expected.keys()):
            return False
        return all(_strict_equal(actual[k], expected[k]) for k in expected)
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return False
        return all(_strict_equal(a, b) for a, b in zip(actual, expected, strict=True))
    if (
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and isinstance(expected, (int, float))
        and not isinstance(expected, bool)
    ):
        return float(actual) == float(expected) and actual == expected
    return bool(actual == expected)


def _is_subset(expected_sub: Any, actual: Any) -> bool:
    if isinstance(expected_sub, dict):
        if not isinstance(actual, dict):
            return False
        for key, sub_val in expected_sub.items():
            if key not in actual:
                return False
            if not _is_subset(sub_val, actual[key]):
                return False
        return True

    if isinstance(expected_sub, list):
        if not isinstance(actual, list):
            return False
        return all(
            any(_is_subset(req_item, cand_item) for cand_item in actual)
            for req_item in expected_sub
        )

    return _strict_equal(actual, expected_sub)


def _lookup_key_or_path(data: dict[str, Any], key: str) -> tuple[bool, Any]:
    if key in data:
        return True, data[key]
    if "." in key:
        current: Any = data
        for part in key.split("."):
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return False, None
        return True, current
    return False, None


def _contains_key_anywhere(node: Any, target_key: str) -> bool:
    if isinstance(node, dict):
        if target_key in node:
            return True
        if "." in target_key:
            found, _ = _lookup_key_or_path(node, target_key)
            if found:
                return True
        return any(_contains_key_anywhere(val, target_key) for val in node.values())
    if isinstance(node, list):
        return any(_contains_key_anywhere(item, target_key) for item in node)
    return False


def _validate_json_schema_node(
    instance: Any, schema: dict[str, Any], path: str = "$"
) -> str | None:
    if "type" in schema:
        raw_type = schema["type"]
        allowed_types = [raw_type] if isinstance(raw_type, str) else list(raw_type)
        if not any(_matches_type(instance, str(t)) for t in allowed_types):
            return f"At {path}: expected type {allowed_types}, got {type(instance).__name__}"

    if "const" in schema and not _strict_equal(instance, schema["const"]):
        return f"At {path}: value {instance!r} did not match const {schema['const']!r}"

    if "enum" in schema:
        enum_vals = schema["enum"]
        if isinstance(enum_vals, list) and not any(
            _strict_equal(instance, opt) for opt in enum_vals
        ):
            return f"At {path}: value {instance!r} not in enum {enum_vals!r}"

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            return f"At {path}: {instance} < minimum {schema['minimum']}"
        if "maximum" in schema and instance > schema["maximum"]:
            return f"At {path}: {instance} > maximum {schema['maximum']}"

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            return f"At {path}: length {len(instance)} < minLength {schema['minLength']}"
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            return f"At {path}: length {len(instance)} > maxLength {schema['maxLength']}"
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            return f"At {path}: string did not match pattern {schema['pattern']!r}"

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            return f"At {path}: item count {len(instance)} < minItems {schema['minItems']}"
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            return f"At {path}: item count {len(instance)} > maxItems {schema['maxItems']}"
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, elem in enumerate(instance):
                err = _validate_json_schema_node(elem, schema["items"], f"{path}[{idx}]")
                if err is not None:
                    return err

    if isinstance(instance, dict):
        req_fields = schema.get("required")
        if isinstance(req_fields, list):
            for req in req_fields:
                if req not in instance:
                    return f"At {path}: missing required key {req!r}"

        props = schema.get("properties")
        if isinstance(props, dict):
            for prop_key, prop_schema in props.items():
                if prop_key in instance and isinstance(prop_schema, dict):
                    err = _validate_json_schema_node(
                        instance[prop_key],
                        prop_schema,
                        f"{path}.{prop_key}",
                    )
                    if err is not None:
                        return err

            if schema.get("additionalProperties") is False:
                extra_keys = set(instance.keys()) - set(props.keys())
                if extra_keys:
                    return f"At {path}: unexpected additional keys {sorted(extra_keys)}"

    return None


def validate_against_expected(payload: Any, expected: dict[str, Any]) -> str | None:
    """Validate parsed JSON payload against schema, required keys, types, exact/subset, and forbidden keys."""
    if isinstance(expected.get("schema"), dict):
        err = _validate_json_schema_node(payload, expected["schema"])
        if err is not None:
            return err

    if "properties" in expected and isinstance(expected["properties"], dict):
        err = _validate_json_schema_node(payload, expected)
        if err is not None:
            return err

    if (
        "exact_match" in expected
        and not isinstance(expected["exact_match"], bool)
        and not _strict_equal(payload, expected["exact_match"])
    ):
        return "Payload failed strict exact_match assertion"

    # Unless root schema explicitly allows non-object payloads, remaining key assertions expect a JSON object
    needs_object = (
        any(
            key in expected
            for key in (
                "required_keys",
                "required",
                "types",
                "field_types",
                "exact",
                "exact_fields",
                "expected_values",
                "subset",
                "forbidden_keys",
                "contradiction_keys",
                "disallowed_keys",
                "prohibited_keys",
                "forbidden_values",
            )
        )
        or not expected
    )

    if needs_object and not isinstance(payload, dict):
        if "exact" in expected and not isinstance(expected["exact"], dict):
            if not _strict_equal(payload, expected["exact"]):
                return "Payload failed exact assertion"
            return None
        return f"Expected top-level JSON object, got {type(payload).__name__}"

    if not isinstance(payload, dict):
        return None

    # 1. Forbidden contradiction keys (checked before anything else)
    for forbidden_field in (
        "forbidden_keys",
        "contradiction_keys",
        "disallowed_keys",
        "prohibited_keys",
    ):
        raw_forbidden = expected.get(forbidden_field)
        if isinstance(raw_forbidden, list):
            for bad_key in raw_forbidden:
                key_str = str(bad_key)
                if _contains_key_anywhere(payload, key_str):
                    return f"Forbidden contradiction key present: {key_str!r}"

    # 2. Required keys
    for req_field in ("required_keys", "required"):
        raw_req = expected.get(req_field)
        if isinstance(raw_req, list):
            for req_key in raw_req:
                key_str = str(req_key)
                found, _ = _lookup_key_or_path(payload, key_str)
                if not found:
                    return f"Missing required key: {key_str!r}"

    # 3. Field types
    for types_field in ("types", "field_types"):
        raw_types = expected.get(types_field)
        if isinstance(raw_types, dict):
            for field_name, spec in raw_types.items():
                found, val = _lookup_key_or_path(payload, str(field_name))
                if not found:
                    return f"Missing typed key: {field_name!r}"
                specs = [spec] if isinstance(spec, str) else list(spec)
                if not any(_matches_type(val, str(s)) for s in specs):
                    return (
                        f"Key {field_name!r} failed type check: expected {specs}, "
                        f"got {type(val).__name__}"
                    )

    # 4. Exact assertions
    if "exact" in expected:
        exact_spec = expected["exact"]
        if isinstance(exact_spec, dict):
            other_declared_keys: set[str] = set()
            for k_list_name in ("required_keys", "required"):
                k_list = expected.get(k_list_name)
                if isinstance(k_list, list):
                    other_declared_keys.update(str(x).split(".")[0] for x in k_list)
            for k_dict_name in ("types", "field_types", "properties", "subset"):
                k_dict = expected.get(k_dict_name)
                if isinstance(k_dict, dict):
                    other_declared_keys.update(str(x).split(".")[0] for x in k_dict)

            has_additional_declarations = bool(other_declared_keys - set(exact_spec.keys()))
            if not has_additional_declarations and "subset" not in expected:
                if not _strict_equal(payload, exact_spec):
                    return "Payload did not match exact JSON object specification"
            else:
                for key, exp_val in exact_spec.items():
                    found, actual_val = _lookup_key_or_path(payload, str(key))
                    if not found:
                        return f"Missing exact-assertion key: {key!r}"
                    if not _strict_equal(actual_val, exp_val):
                        return (
                            f"Exact assertion failed for {key!r}: "
                            f"got {actual_val!r}, expected {exp_val!r}"
                        )
        elif not _strict_equal(payload, exact_spec):
            return "Payload did not match exact specification"

    for per_field_exact in ("exact_fields", "expected_values"):
        spec_dict = expected.get(per_field_exact)
        if isinstance(spec_dict, dict):
            for key, exp_val in spec_dict.items():
                found, actual_val = _lookup_key_or_path(payload, str(key))
                if not found:
                    return f"Missing key for {per_field_exact}: {key!r}"
                if not _strict_equal(actual_val, exp_val):
                    return f"Assertion failed for {key!r}: got {actual_val!r}, expected {exp_val!r}"

    # 5. Subset assertions
    if "subset" in expected and not _is_subset(expected["subset"], payload):
        return "Payload failed subset assertion"

    # 6. Forbidden field values / contradiction values
    forbidden_vals = expected.get("forbidden_values")
    if isinstance(forbidden_vals, dict):
        for key, bad_values in forbidden_vals.items():
            found, actual_val = _lookup_key_or_path(payload, str(key))
            if found:
                candidates = bad_values if isinstance(bad_values, list) else [bad_values]
                if any(_strict_equal(actual_val, bad) for bad in candidates):
                    return f"Forbidden contradiction value {actual_val!r} in key {key!r}"

    if expected.get("allow_extra_keys") is False or expected.get("exact_match") is True:
        allowed_keys: set[str] = set()
        for k_list_name in ("required_keys", "required"):
            k_list = expected.get(k_list_name)
            if isinstance(k_list, list):
                allowed_keys.update(str(x).split(".")[0] for x in k_list)
        for k_dict_name in (
            "types",
            "field_types",
            "properties",
            "exact",
            "exact_fields",
            "expected_values",
            "subset",
        ):
            k_dict = expected.get(k_dict_name)
            if isinstance(k_dict, dict):
                allowed_keys.update(str(x).split(".")[0] for x in k_dict)
        extra = set(payload.keys()) - allowed_keys
        if extra:
            return f"Unexpected extra keys: {sorted(extra)}"

    return None


class JsonSchemaGrader(BaseGrader):
    """Deterministic JSON structure, type, exact/subset, and contradiction-key grader."""

    @property
    def grader_type(self) -> GraderType:
        return "json_schema"

    async def grade(self, task: EvalTask, response: ModelResponse) -> GradeResult:
        start = time.perf_counter()

        if response.error is not None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Model response error: {response.error}",
                execution_ms=elapsed_ms,
            )

        try:
            payload = extract_json_value(response.raw_text)
            validation_error = validate_against_expected(payload, task.expected)
            passed = validation_error is None
            reason = (
                "JSON payload satisfied all schema and content assertions"
                if passed
                else f"JSON validation failed: {validation_error}"
            )
        except ValueError as exc:
            passed = False
            reason = f"JSON extraction/validation error: {exc}"

        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return GradeResult(
            task_id=task.task_id,
            model_id=response.model_id,
            trial_index=response.trial_index,
            track=task.track,
            passed=passed,
            score=1.0 if passed else 0.0,
            grader_type=self.grader_type,
            reason=reason,
            execution_ms=elapsed_ms,
        )
