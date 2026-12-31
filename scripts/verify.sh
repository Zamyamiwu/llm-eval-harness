#!/usr/bin/env bash
set -euo pipefail

VERBOSE=0
if [[ "${1:-}" == "--verbose" ]]; then
    VERBOSE=1
fi

TMP_DIR="$(mktemp -d)"
cleanup() {
    rm -rf "$TMP_DIR"
}
trap cleanup EXIT

RUFF_LOG="$TMP_DIR/ruff.log"
MYPY_LOG="$TMP_DIR/mypy.log"
PYTEST_LOG="$TMP_DIR/pytest.log"

RUFF_STATUS="PASS"
MYPY_STATUS="PASS"
PYTEST_STATUS="PASS"
OVERALL_STATUS="PASS"

# Run ruff check
if ! uv run --frozen ruff check . > "$RUFF_LOG" 2>&1; then
    RUFF_STATUS="FAIL"
    OVERALL_STATUS="FAIL"
fi

# Run mypy
if ! uv run --frozen mypy src/ > "$MYPY_LOG" 2>&1; then
    MYPY_STATUS="FAIL"
    OVERALL_STATUS="FAIL"
fi

# Run pytest -q
if ! uv run --frozen pytest -q > "$PYTEST_LOG" 2>&1; then
    PYTEST_STATUS="FAIL"
    OVERALL_STATUS="FAIL"
fi

# Extract pytest summary line
PYTEST_SUMMARY="$(grep -E 'passed|failed|error' "$PYTEST_LOG" | tail -n 1 || true)"
if [[ -z "$PYTEST_SUMMARY" ]]; then
    PYTEST_SUMMARY="$(tail -n 1 "$PYTEST_LOG" || true)"
fi

if [[ "$VERBOSE" -eq 1 ]]; then
    echo "=== RUFF OUTPUT ==="
    cat "$RUFF_LOG"
    echo ""
    echo "=== MYPY OUTPUT ==="
    cat "$MYPY_LOG"
    echo ""
    echo "=== PYTEST OUTPUT ==="
    cat "$PYTEST_LOG"
    echo ""
    echo "=== SUMMARY ==="
fi

# Print strict 5-line summary
echo "STATUS: $OVERALL_STATUS"
echo "RUFF: $RUFF_STATUS"
echo "MYPY: $MYPY_STATUS"
echo "PYTEST: $PYTEST_STATUS ($PYTEST_SUMMARY)"
if [[ "$OVERALL_STATUS" == "PASS" ]]; then
    echo "READY FOR HANDOFF"
else
    echo "HINT: Run ./scripts/verify.sh --verbose for full output"
    exit 1
fi
