"""Self-contained static HTML dashboard with XSS-safe JSON embedding and SVG charts."""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

from llm_eval.dashboard.report import compute_wave5a_summaries, resolve_effective_metrics
from llm_eval.metrics.engine import TrialInput, _unpack_trial, compute_pareto_frontier
from llm_eval.models import RunSummary, TrackType, TrialRecord, redact_secrets

_TRACK_ORDER: tuple[TrackType, ...] = (
    "math_stats",
    "systems_code",
    "long_context",
    "abstention",
)

_TRACK_LABELS: dict[TrackType, str] = {
    "math_stats": "Math & Stats",
    "systems_code": "Systems Code",
    "long_context": "Long Context",
    "abstention": "Abstention",
}

_PALETTE: tuple[str, ...] = (
    "#2563eb",
    "#059669",
    "#d97706",
    "#7c3aed",
    "#dc2626",
    "#0891b2",
    "#4f46e5",
    "#db2777",
)


def _esc(value: object) -> str:
    """Escape untrusted text for HTML bodies and quoted attributes."""
    return html.escape(redact_secrets(str(value)), quote=True)


def _scrub_nested(value: Any) -> Any:
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, Mapping):
        return {redact_secrets(str(k)): _scrub_nested(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_nested(v) for v in value]
    return value


def serialize_safe_script_json(data: Any) -> str:
    """Serialize data for inline <script> blocks while neutralizing script breakout/XSS."""
    raw = json.dumps(_scrub_nested(data), ensure_ascii=True, sort_keys=True)
    return (
        raw.replace("</", "<\\/")
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_initial_pareto_svg(
    ranked_models: Sequence[str],
    metrics_by_model: Mapping[str, Mapping[str, float]],
    pareto_set: set[str],
    trials_per_task: int,
) -> str:
    width, height = 640, 340
    pad_l, pad_r, pad_t, pad_b = 64, 32, 28, 52
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    if not ranked_models:
        return (
            f'<svg id="pareto-svg" viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Pareto Frontier Scatter Plot">'
            f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" fill="#64748b">'
            "No model metrics available"
            "</text></svg>"
        )

    costs = [float(metrics_by_model[m]["cost_per_100_runs_usd"]) for m in ranked_models]
    min_cost = min(costs)
    max_cost = max(costs)
    cost_span = max(max_cost - min_cost, 1e-9)

    def x_pos(cost: float) -> float:
        if max_cost == min_cost:
            return pad_l + plot_w / 2.0
        return pad_l + ((cost - min_cost) / cost_span) * plot_w

    def y_pos(acc: float) -> float:
        clamped = min(max(acc, 0.0), 1.0)
        return pad_t + (1.0 - clamped) * plot_h

    svg_parts: list[str] = [
        (
            f'<svg id="pareto-svg" viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Pareto Frontier Scatter Plot">'
        ),
    ]

    for step in range(5):
        frac = step / 4.0
        gy = y_pos(frac)
        svg_parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3,3" />'
        )
        svg_parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{frac * 100:.0f}%</text>'
        )

    svg_parts.append(
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" '
        'stroke="#94a3b8" stroke-width="1.5" />'
    )
    svg_parts.append(
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" '
        f'y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.5" />'
    )

    frontier_models = sorted(
        (m for m in ranked_models if m in pareto_set),
        key=lambda m: (
            float(metrics_by_model[m]["cost_per_100_runs_usd"]),
            float(metrics_by_model[m]["pass_pow_k"]),
        ),
    )
    if len(frontier_models) >= 2:
        pts = " ".join(
            f"{x_pos(float(metrics_by_model[m]['cost_per_100_runs_usd'])):.1f},"
            f"{y_pos(float(metrics_by_model[m]['pass_pow_k'])):.1f}"
            for m in frontier_models
        )
        svg_parts.append(
            f'<polyline points="{pts}" fill="none" stroke="#059669" '
            'stroke-width="2.2" stroke-dasharray="5,4" />'
        )

    for idx, model_id in enumerate(ranked_models):
        m = metrics_by_model[model_id]
        cx = x_pos(float(m["cost_per_100_runs_usd"]))
        cy = y_pos(float(m["pass_pow_k"]))
        is_pareto = model_id in pareto_set
        color = "#059669" if is_pareto else _PALETTE[idx % len(_PALETTE)]
        radius = "7.5" if is_pareto else "5.5"
        stroke = "#064e3b" if is_pareto else "#ffffff"
        safe_model = _esc(model_id)
        svg_parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius}" fill="{color}" '
            f'stroke="{stroke}" stroke-width="2" data-model="{safe_model}" />'
        )
        svg_parts.append(
            f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-size="11" fill="#1e293b">'
            f"{safe_model}</text>"
        )

    svg_parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        'font-size="12" font-weight="600" fill="#334155">Cost / 100 Runs (USD)</text>'
    )
    svg_parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})" '
        f'font-size="12" font-weight="600" fill="#334155">Accuracy (pass^{trials_per_task})</text>'
    )
    svg_parts.append("</svg>")
    return "".join(svg_parts)


def _render_initial_track_svg(
    ranked_models: Sequence[str],
    metrics_by_track: Mapping[str, Mapping[TrackType, Mapping[str, float]]],
    trials_per_task: int,
) -> str:
    width, height = 640, 340
    pad_l, pad_r, pad_t, pad_b = 58, 24, 28, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    present_tracks = [
        track
        for track in _TRACK_ORDER
        if any(track in metrics_by_track.get(m, {}) for m in ranked_models)
    ]

    if not ranked_models or not present_tracks:
        return (
            f'<svg id="track-svg" viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Per-Track Accuracy Bar Chart">'
            f'<text x="{width // 2}" y="{height // 2}" text-anchor="middle" fill="#64748b">'
            "No per-track breakdown available"
            "</text></svg>"
        )

    svg_parts: list[str] = [
        (
            f'<svg id="track-svg" viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Per-Track Accuracy Bar Chart">'
        ),
    ]

    for step in range(5):
        frac = step / 4.0
        gy = pad_t + (1.0 - frac) * plot_h
        svg_parts.append(
            f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{width - pad_r}" y2="{gy:.1f}" '
            'stroke="#e2e8f0" stroke-dasharray="3,3" />'
        )
        svg_parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{frac * 100:.0f}%</text>'
        )

    group_w = plot_w / len(present_tracks)
    bar_area_w = group_w * 0.72
    bar_w = max(bar_area_w / max(len(ranked_models), 1), 6.0)

    for t_idx, track in enumerate(present_tracks):
        group_x = pad_l + t_idx * group_w + (group_w - bar_area_w) / 2.0
        for m_idx, model_id in enumerate(ranked_models):
            tm = metrics_by_track.get(model_id, {}).get(track)
            val = float(tm.get("pass_pow_k", 0.0)) if tm is not None else 0.0
            clamped = min(max(val, 0.0), 1.0)
            bh = clamped * plot_h
            bx = group_x + m_idx * bar_w
            by = pad_t + plot_h - bh
            color = _PALETTE[m_idx % len(_PALETTE)]
            svg_parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bar_w - 2.0, 3.0):.1f}" '
                f'height="{bh:.1f}" fill="{color}" rx="2" '
                f'data-model="{_esc(model_id)}" data-track="{_esc(track)}" />'
            )
        label_x = pad_l + (t_idx + 0.5) * group_w
        svg_parts.append(
            f'<text x="{label_x:.1f}" y="{height - 22}" text-anchor="middle" '
            f'font-size="11" fill="#334155">{_esc(_TRACK_LABELS.get(track, track))}</text>'
        )

    svg_parts.append(
        f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" '
        f'y2="{height - pad_b}" stroke="#94a3b8" stroke-width="1.5" />'
    )
    svg_parts.append(
        f'<text x="16" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})" '
        f'font-size="12" font-weight="600" fill="#334155">Track pass^{trials_per_task}</text>'
    )
    svg_parts.append("</svg>")
    return "".join(svg_parts)


def generate_html_dashboard(
    summary: RunSummary,
    trials: Sequence[TrialInput] = (),
) -> str:
    """Generate a self-contained static HTML dashboard with interactive charts and XSS defenses."""
    effective_by_model, effective_by_track = resolve_effective_metrics(summary, trials)
    pareto_list = compute_pareto_frontier(effective_by_model)
    pareto_set = set(pareto_list)

    ranked_models = sorted(
        effective_by_model.keys(),
        key=lambda m: (
            -effective_by_model[m]["pass_pow_k"],
            -effective_by_model[m]["pass_at_1"],
            effective_by_model[m]["cost_per_100_runs_usd"],
            m,
        ),
    )

    wave5a_by_model = compute_wave5a_summaries(
        summary,
        trials,
        effective_by_model,
        ranked_models,
    )
    has_any_repair = any(w5.has_repair for w5 in wave5a_by_model.values())

    wave5a_payload: dict[str, dict[str, Any]] = {
        mid: {
            "trials_passed": w5.trials_passed,
            "trials_total": w5.trials_total,
            "wilson_ci": [w5.wilson_low, w5.wilson_high],
            "bayes_mean": w5.bayes_mean,
            "bayes_cri": [w5.bayes_low, w5.bayes_high],
            "systemic_incompetence": w5.systemic_incompetence,
            "aleatoric_flip_rate": w5.aleatoric_flip_rate,
            "data_noise": w5.data_noise,
            "prediction_noise": w5.prediction_noise,
            "total_variance": w5.total_variance,
            "noise_ratio": w5.noise_ratio,
            "has_repair": w5.has_repair,
            "pass_at_1_repair": w5.pass_at_1_repair,
            "delta_repair": w5.delta_repair,
        }
        for mid, w5 in wave5a_by_model.items()
    }

    trial_payload: list[dict[str, Any]] = []
    for item in trials[:500]:
        r, g, t = _unpack_trial(item)
        rep_attempted = item.repair_attempted if isinstance(item, TrialRecord) else False
        rep_passed = item.repair_passed if isinstance(item, TrialRecord) else None
        rep_lat = item.repair_latency_ms if isinstance(item, TrialRecord) else None
        rep_cost = item.repair_cost_usd if isinstance(item, TrialRecord) else 0.0
        rep_reason = item.repair_failure_reason if isinstance(item, TrialRecord) else None
        trial_payload.append(
            {
                "task_id": r.task_id,
                "model_id": r.model_id,
                "trial_index": r.trial_index,
                "track": t or "",
                "passed": g.passed,
                "score": g.score,
                "latency_ms": r.total_latency_ms,
                "ttft_ms": r.ttft_ms,
                "cost_usd": r.estimated_usd_cost,
                "reason": g.reason,
                "error": r.error,
                "repair_attempted": rep_attempted,
                "repair_passed": rep_passed,
                "repair_latency_ms": rep_lat,
                "repair_cost_usd": rep_cost,
                "repair_failure_reason": rep_reason,
            }
        )

    dashboard_payload = {
        "run_id": summary.run_id,
        "suite_name": summary.suite_name,
        "suite_hash": summary.suite_hash,
        "git_commit": summary.git_commit,
        "created_at_utc": summary.created_at_utc.isoformat(),
        "task_count": summary.task_count,
        "trials_per_task": summary.trials_per_task,
        "temperature": summary.temperature,
        "ranked_models": ranked_models,
        "pareto_frontier": pareto_list,
        "metrics_by_model": effective_by_model,
        "metrics_by_track": effective_by_track,
        "wave5a_by_model": wave5a_payload,
        "trials": trial_payload,
    }
    safe_json = serialize_safe_script_json(dashboard_payload)

    pareto_svg = _render_initial_pareto_svg(
        ranked_models,
        effective_by_model,
        pareto_set,
        summary.trials_per_task,
    )
    track_svg = _render_initial_track_svg(
        ranked_models,
        effective_by_track,
        summary.trials_per_task,
    )

    leaderboard_rows: list[str] = []
    for idx, model_id in enumerate(ranked_models, start=1):
        m = effective_by_model[model_id]
        w5 = wave5a_by_model[model_id]
        badge_html = (
            '<span class="badge badge-pareto">Pareto Optimal</span>'
            if model_id in pareto_set
            else '<span class="badge badge-muted">Dominated</span>'
        )
        if w5.has_repair and w5.pass_at_1_repair is not None and w5.delta_repair is not None:
            rep_at1_html = f"{w5.pass_at_1_repair * 100.0:.1f}%"
            d_pp = w5.delta_repair * 100.0
            d_sign = "+" if d_pp >= 0.0 else ""
            d_cls = "badge badge-pareto" if d_pp > 1e-9 else "badge badge-muted"
            rep_delta_html = f'<span class="{d_cls}">{d_sign}{d_pp:.1f}pp</span>'
        else:
            rep_at1_html = "—"
            rep_delta_html = "—"

        leaderboard_rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f'<td class="mono">{_esc(model_id)}</td>'
            f"<td>{badge_html}</td>"
            f"<td>{m['pass_at_1'] * 100.0:.1f}%</td>"
            f"<td>{m['pass_pow_k'] * 100.0:.1f}%</td>"
            f"<td>{rep_at1_html}</td>"
            f"<td>{rep_delta_html}</td>"
            f"<td>{m['latency_p50_ms']:.1f} ms</td>"
            f"<td>{m['latency_p95_ms']:.1f} ms</td>"
            f"<td>{m['avg_ttft_ms']:.1f} ms</td>"
            f"<td>${m['total_usd_cost']:.4f}</td>"
            f"<td>${m['cost_per_100_runs_usd']:.4f}</td>"
            "</tr>"
        )
    if not leaderboard_rows:
        leaderboard_rows.append(
            '<tr><td colspan="12" class="empty">No models evaluated in this run.</td></tr>'
        )

    wave5a_rows: list[str] = []
    for model_id in ranked_models:
        w5 = wave5a_by_model[model_id]
        pred_pct = min(100.0, max(0.0, w5.noise_ratio * 100.0))
        data_pct = 100.0 - pred_pct if w5.total_variance > 0.0 else 0.0
        noise_bar_html = (
            '<div class="noise-bar" title="Blue: Data Noise | Amber: Prediction Noise">'
            f'<span class="noise-data" style="width:{data_pct:.1f}%"></span>'
            f'<span class="noise-pred" style="width:{pred_pct:.1f}%"></span>'
            "</div>"
        )
        if w5.has_repair and w5.pass_at_1_repair is not None and w5.delta_repair is not None:
            d_pp = w5.delta_repair * 100.0
            d_sign = "+" if d_pp >= 0.0 else ""
            repair_summary_html = (
                f"{w5.pass_at_1_repair * 100.0:.1f}% ({d_sign}{d_pp:.1f}pp)"
            )
        else:
            repair_summary_html = "—"

        wave5a_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(model_id)}</td>'
            f"<td>{w5.trials_passed}/{w5.trials_total}</td>"
            f"<td>[{w5.wilson_low * 100.0:.1f}%, {w5.wilson_high * 100.0:.1f}%]</td>"
            f"<td>{w5.bayes_mean * 100.0:.1f}% "
            f"[{w5.bayes_low * 100.0:.1f}%, {w5.bayes_high * 100.0:.1f}%]</td>"
            f"<td>{w5.systemic_incompetence * 100.0:.1f}%</td>"
            f"<td>{w5.aleatoric_flip_rate * 100.0:.1f}%</td>"
            f"<td>Data: {w5.data_noise:.4f} | Pred: {w5.prediction_noise:.4f} "
            f"({pred_pct:.1f}% pred){noise_bar_html}</td>"
            f"<td>{repair_summary_html}</td>"
            "</tr>"
        )
    if not wave5a_rows:
        wave5a_rows.append(
            '<tr><td colspan="8" class="empty">No Wave 5A statistical metrics available.</td></tr>'
        )

    trial_rows: list[str] = []
    for item in trials[:200]:
        resp, grade, track = _unpack_trial(item)
        status_cls = "status-pass" if grade.passed else "status-fail"
        status_txt = "PASS" if grade.passed else "FAIL"
        if isinstance(item, TrialRecord) and item.repair_attempted:
            lat_note = (
                f"{item.repair_latency_ms:.1f} ms"
                if item.repair_latency_ms is not None
                else "—"
            )
            if item.repair_passed:
                repair_cell = (
                    f'<span class="status-pass">PASS</span> '
                    f"({lat_note}, ${item.repair_cost_usd:.4f})"
                )
            else:
                fail_note = _esc(item.repair_failure_reason or "failed")
                repair_cell = (
                    f'<span class="status-fail">FAIL</span> ({lat_note}): {fail_note}'
                )
        else:
            repair_cell = "—"

        trial_rows.append(
            "<tr>"
            f'<td class="mono">{_esc(resp.task_id)}</td>'
            f'<td class="mono">{_esc(resp.model_id)}</td>'
            f"<td>{resp.trial_index}</td>"
            f"<td>{_esc(track or '—')}</td>"
            f'<td><span class="{status_cls}">{status_txt}</span></td>'
            f"<td>{repair_cell}</td>"
            f"<td>{grade.score:.2f}</td>"
            f"<td>{resp.total_latency_ms:.1f} ms</td>"
            f"<td>{_esc(grade.reason)}</td>"
            f"<td>{_esc(resp.error or '')}</td>"
            "</tr>"
        )
    if not trial_rows:
        trial_rows.append(
            '<tr><td colspan="10" class="empty">No individual trial records loaded.</td></tr>'
        )

    repair_btn_html = (
        '<button type="button" class="toggle-btn" id="btn-metric-repair">pass@1_repair</button>'
        if has_any_repair
        else ""
    )

    k = summary.trials_per_task
    title_suite = _esc(summary.suite_name or summary.run_id)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;" />
  <title>LLM Eval Dashboard — {title_suite}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --surface: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --accent: #2563eb;
      --emerald: #059669;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }}
    .container {{ max-width: 1320px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      margin-bottom: 20px;
    }}
    h1 {{ margin: 0; font-size: 1.6rem; }}
    h2 {{ margin: 0 0 12px 0; font-size: 1.1rem; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 12px;
      margin-bottom: 20px;
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    .kpi-label {{ font-size: 0.75rem; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }}
    .kpi-value {{ font-size: 1.15rem; font-weight: 700; margin-top: 4px; word-break: break-all; }}
    .charts-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 16px;
      margin-bottom: 20px;
    }}
    .toolbar {{
      display: flex;
      gap: 8px;
      align-items: center;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    button.toggle-btn {{
      border: 1px solid var(--border);
      background: #f1f5f9;
      color: var(--text);
      border-radius: 6px;
      padding: 5px 10px;
      font-size: 0.8rem;
      cursor: pointer;
    }}
    button.toggle-btn.active {{
      background: var(--accent);
      color: #ffffff;
      border-color: var(--accent);
    }}
    svg {{ width: 100%; height: auto; display: block; }}
    .tooltip-box {{
      min-height: 22px;
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 6px;
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.86rem;
    }}
    th, td {{
      padding: 9px 10px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }}
    .badge {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.74rem;
      font-weight: 600;
    }}
    .badge-pareto {{ background: #d1fae5; color: #065f46; }}
    .badge-muted {{ background: #f1f5f9; color: #64748b; }}
    .status-pass {{ color: #059669; font-weight: 700; }}
    .status-fail {{ color: #dc2626; font-weight: 700; }}
    .noise-bar {{
      display: flex;
      height: 6px;
      width: 100%;
      min-width: 110px;
      background: #e2e8f0;
      border-radius: 999px;
      overflow: hidden;
      margin-top: 4px;
    }}
    .noise-data {{ background: #2563eb; display: block; height: 100%; }}
    .noise-pred {{ background: #d97706; display: block; height: 100%; }}
    .empty {{ text-align: center; color: var(--muted); padding: 18px; }}
    .section-gap {{ margin-bottom: 20px; }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>LLM Evaluation Dashboard</h1>
      <div class="mono" style="color: var(--muted); font-size: 0.85rem;">Created: {_esc(summary.created_at_utc.isoformat())}</div>
    </header>

    <section class="kpi-grid">
      <div class="card"><div class="kpi-label">Run ID</div><div class="kpi-value mono">{_esc(summary.run_id)}</div></div>
      <div class="card"><div class="kpi-label">Suite</div><div class="kpi-value">{_esc(summary.suite_name or "default")}</div></div>
      <div class="card"><div class="kpi-label">Suite Hash</div><div class="kpi-value mono">{_esc(summary.suite_hash)}</div></div>
      <div class="card"><div class="kpi-label">Git Commit</div><div class="kpi-value mono">{_esc(summary.git_commit)}</div></div>
      <div class="card"><div class="kpi-label">Tasks / Trials (k)</div><div class="kpi-value">{summary.task_count} / k={k}</div></div>
      <div class="card"><div class="kpi-label">Pareto Frontier</div><div class="kpi-value">{len(pareto_set)} / {len(ranked_models)} models</div></div>
    </section>

    <section class="charts-grid">
      <div class="card">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
          <h2>Pareto Scatter: Accuracy vs Cost</h2>
          <div class="toolbar">
            <button type="button" class="toggle-btn active" id="btn-metric-pow">pass^{k}</button>
            <button type="button" class="toggle-btn" id="btn-metric-at1">pass@1</button>
            {repair_btn_html}
          </div>
        </div>
        <div id="pareto-container">{pareto_svg}</div>
        <div id="pareto-tooltip" class="tooltip-box">Hover a point to inspect model accuracy and cost.</div>
      </div>

      <div class="card">
        <h2>Per-Track Breakdown</h2>
        <div id="track-container">{track_svg}</div>
        <div id="track-tooltip" class="tooltip-box">Hover a bar to inspect track-level model accuracy.</div>
      </div>
    </section>

    <section class="card section-gap">
      <h2>Model Leaderboard</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Model</th>
              <th>Frontier</th>
              <th>pass@1</th>
              <th>pass^{k}</th>
              <th>pass@1_repair</th>
              <th>&Delta;_repair</th>
              <th>Latency p50</th>
              <th>Latency p95</th>
              <th>Avg TTFT</th>
              <th>Total Cost</th>
              <th>Cost / 100 Runs</th>
            </tr>
          </thead>
          <tbody>
            {"".join(leaderboard_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card section-gap" id="wave5a-section">
      <h2>Statistical, Bayesian, Stability &amp; Noise Analysis</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>Trials</th>
              <th>Wilson 95% CI</th>
              <th>Bayes@N (95% CrI)</th>
              <th>Systemic Incompetence (I_sys)</th>
              <th>Aleatoric Flip (U_flip)</th>
              <th>Data vs. Prediction Noise</th>
              <th>pass@1_repair (&Delta;_repair)</th>
            </tr>
          </thead>
          <tbody>
            {"".join(wave5a_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Trial Inspector</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Task ID</th>
              <th>Model</th>
              <th>Trial</th>
              <th>Track</th>
              <th>Status</th>
              <th>1-Turn Repair</th>
              <th>Score</th>
              <th>Latency</th>
              <th>Reason</th>
              <th>Error</th>
            </tr>
          </thead>
          <tbody>
            {"".join(trial_rows)}
          </tbody>
        </table>
      </div>
    </section>
  </div>

  <script id="eval-payload" type="application/json">{safe_json}</script>
  <script>
    (function () {{
      "use strict";
      var payloadEl = document.getElementById("eval-payload");
      if (!payloadEl || !payloadEl.textContent) return;
      var DATA = JSON.parse(payloadEl.textContent);
      var SVG_NS = "http://www.w3.org/2000/svg";
      var PALETTE = ["#2563eb", "#059669", "#d97706", "#7c3aed", "#dc2626", "#0891b2", "#4f46e5", "#db2777"];
      var TRACK_ORDER = ["math_stats", "systems_code", "long_context", "abstention"];
      var TRACK_LABELS = {{
        math_stats: "Math & Stats",
        systems_code: "Systems Code",
        long_context: "Long Context",
        abstention: "Abstention"
      }};
      var activeMetric = "pass_pow_k";

      function clearChildren(node) {{
        while (node.firstChild) {{
          node.removeChild(node.firstChild);
        }}
      }}

      function svgEl(tag, attrs, text) {{
        var el = document.createElementNS(SVG_NS, tag);
        if (attrs) {{
          Object.keys(attrs).forEach(function (k) {{
            el.setAttribute(k, String(attrs[k]));
          }});
        }}
        if (typeof text === "string") {{
          el.textContent = text;
        }}
        return el;
      }}

      function renderPareto(metricKey) {{
        var container = document.getElementById("pareto-container");
        var tooltip = document.getElementById("pareto-tooltip");
        if (!container) return;
        clearChildren(container);
        var models = DATA.ranked_models || [];
        var width = 640, height = 340;
        var padL = 64, padR = 32, padT = 28, padB = 52;
        var plotW = width - padL - padR;
        var plotH = height - padT - padB;
        var svg = svgEl("svg", {{ viewBox: "0 0 " + width + " " + height, role: "img" }});

        if (!models.length) {{
          svg.appendChild(svgEl("text", {{ x: width / 2, y: height / 2, "text-anchor": "middle", fill: "#64748b" }}, "No model metrics available"));
          container.appendChild(svg);
          return;
        }}

        var costs = models.map(function (m) {{ return Number((DATA.metrics_by_model[m] || {{}}).cost_per_100_runs_usd || 0); }});
        var minCost = Math.min.apply(null, costs);
        var maxCost = Math.max.apply(null, costs);
        var span = Math.max(maxCost - minCost, 1e-9);

        function xPos(c) {{
          return maxCost === minCost ? padL + plotW / 2 : padL + ((c - minCost) / span) * plotW;
        }}
        function yPos(a) {{
          var clamped = Math.min(Math.max(a, 0), 1);
          return padT + (1 - clamped) * plotH;
        }}

        for (var s = 0; s <= 4; s++) {{
          var frac = s / 4;
          var gy = yPos(frac);
          svg.appendChild(svgEl("line", {{ x1: padL, y1: gy, x2: width - padR, y2: gy, stroke: "#e2e8f0", "stroke-dasharray": "3,3" }}));
          svg.appendChild(svgEl("text", {{ x: padL - 8, y: gy + 4, "text-anchor": "end", "font-size": 11, fill: "#64748b" }}, Math.round(frac * 100) + "%"));
        }}
        svg.appendChild(svgEl("line", {{ x1: padL, y1: padT, x2: padL, y2: height - padB, stroke: "#94a3b8", "stroke-width": 1.5 }}));
        svg.appendChild(svgEl("line", {{ x1: padL, y1: height - padB, x2: width - padR, y2: height - padB, stroke: "#94a3b8", "stroke-width": 1.5 }}));

        var paretoSet = {{}};
        (DATA.pareto_frontier || []).forEach(function (m) {{ paretoSet[m] = true; }});
        if (metricKey === "pass_pow_k") {{
          var fModels = models.filter(function (m) {{ return !!paretoSet[m]; }}).sort(function (a, b) {{
            return Number(DATA.metrics_by_model[a].cost_per_100_runs_usd) - Number(DATA.metrics_by_model[b].cost_per_100_runs_usd);
          }});
          if (fModels.length >= 2) {{
            var pts = fModels.map(function (m) {{
              var mm = DATA.metrics_by_model[m];
              return xPos(Number(mm.cost_per_100_runs_usd)).toFixed(1) + "," + yPos(Number(mm[metricKey] || 0)).toFixed(1);
            }}).join(" ");
            svg.appendChild(svgEl("polyline", {{ points: pts, fill: "none", stroke: "#059669", "stroke-width": 2.2, "stroke-dasharray": "5,4" }}));
          }}
        }}

        models.forEach(function (modelId, idx) {{
          var mm = DATA.metrics_by_model[modelId] || {{}};
          var cost = Number(mm.cost_per_100_runs_usd || 0);
          var acc = Number(mm[metricKey] || 0);
          var cx = xPos(cost), cy = yPos(acc);
          var isPareto = !!paretoSet[modelId];
          var circle = svgEl("circle", {{
            cx: cx.toFixed(1),
            cy: cy.toFixed(1),
            r: isPareto ? 7.5 : 5.5,
            fill: isPareto ? "#059669" : PALETTE[idx % PALETTE.length],
            stroke: isPareto ? "#064e3b" : "#ffffff",
            "stroke-width": 2
          }});
          circle.addEventListener("mouseenter", function () {{
            if (tooltip) {{
              tooltip.textContent = modelId + " — " + (acc * 100).toFixed(1) + "% | $" + cost.toFixed(4) + " / 100 runs" + (isPareto ? " (Pareto Optimal)" : "");
            }}
          }});
          svg.appendChild(circle);
          svg.appendChild(svgEl("text", {{ x: (cx + 9).toFixed(1), y: (cy + 4).toFixed(1), "font-size": 11, fill: "#1e293b" }}, modelId));
        }});

        var yLabel = metricKey === "pass_pow_k" ? ("Accuracy (pass^" + DATA.trials_per_task + ")") : (metricKey === "pass_at_1_repair" ? "Accuracy (pass@1_repair)" : "Accuracy (pass@1)");
        svg.appendChild(svgEl("text", {{ x: padL + plotW / 2, y: height - 12, "text-anchor": "middle", "font-size": 12, "font-weight": 600, fill: "#334155" }}, "Cost / 100 Runs (USD)"));
        svg.appendChild(svgEl("text", {{ x: 16, y: padT + plotH / 2, "text-anchor": "middle", transform: "rotate(-90 16 " + (padT + plotH / 2) + ")", "font-size": 12, "font-weight": 600, fill: "#334155" }}, yLabel));
        container.appendChild(svg);
      }}

      function renderTracks(metricKey) {{
        var container = document.getElementById("track-container");
        var tooltip = document.getElementById("track-tooltip");
        if (!container) return;
        clearChildren(container);
        var models = DATA.ranked_models || [];
        var byTrack = DATA.metrics_by_track || {{}};
        var present = TRACK_ORDER.filter(function (tr) {{
          return models.some(function (m) {{ return byTrack[m] && byTrack[m][tr]; }});
        }});
        var width = 640, height = 340;
        var padL = 58, padR = 24, padT = 28, padB = 56;
        var plotW = width - padL - padR;
        var plotH = height - padT - padB;
        var svg = svgEl("svg", {{ viewBox: "0 0 " + width + " " + height, role: "img" }});

        if (!models.length || !present.length) {{
          svg.appendChild(svgEl("text", {{ x: width / 2, y: height / 2, "text-anchor": "middle", fill: "#64748b" }}, "No per-track breakdown available"));
          container.appendChild(svg);
          return;
        }}

        for (var s = 0; s <= 4; s++) {{
          var frac = s / 4;
          var gy = padT + (1 - frac) * plotH;
          svg.appendChild(svgEl("line", {{ x1: padL, y1: gy, x2: width - padR, y2: gy, stroke: "#e2e8f0", "stroke-dasharray": "3,3" }}));
          svg.appendChild(svgEl("text", {{ x: padL - 8, y: gy + 4, "text-anchor": "end", "font-size": 11, fill: "#64748b" }}, Math.round(frac * 100) + "%"));
        }}

        var groupW = plotW / present.length;
        var barAreaW = groupW * 0.72;
        var barW = Math.max(barAreaW / Math.max(models.length, 1), 6);

        present.forEach(function (track, tIdx) {{
          var groupX = padL + tIdx * groupW + (groupW - barAreaW) / 2;
          models.forEach(function (modelId, mIdx) {{
            var tm = (byTrack[modelId] || {{}})[track];
            var val = tm ? Number(tm[metricKey] || 0) : 0;
            var clamped = Math.min(Math.max(val, 0), 1);
            var bh = clamped * plotH;
            var bx = groupX + mIdx * barW;
            var by = padT + plotH - bh;
            var rect = svgEl("rect", {{
              x: bx.toFixed(1),
              y: by.toFixed(1),
              width: Math.max(barW - 2, 3).toFixed(1),
              height: bh.toFixed(1),
              fill: PALETTE[mIdx % PALETTE.length],
              rx: 2
            }});
            rect.addEventListener("mouseenter", function () {{
              if (tooltip) {{
                tooltip.textContent = modelId + " [" + (TRACK_LABELS[track] || track) + "]: " + (val * 100).toFixed(1) + "%";
              }}
            }});
            svg.appendChild(rect);
          }});
          svg.appendChild(svgEl("text", {{ x: (padL + (tIdx + 0.5) * groupW).toFixed(1), y: height - 22, "text-anchor": "middle", "font-size": 11, fill: "#334155" }}, TRACK_LABELS[track] || track));
        }});

        svg.appendChild(svgEl("line", {{ x1: padL, y1: height - padB, x2: width - padR, y2: height - padB, stroke: "#94a3b8", "stroke-width": 1.5 }}));
        var yLabel = metricKey === "pass_pow_k" ? ("Track pass^" + DATA.trials_per_task) : (metricKey === "pass_at_1_repair" ? "Track pass@1_repair" : "Track pass@1");
        svg.appendChild(svgEl("text", {{ x: 16, y: padT + plotH / 2, "text-anchor": "middle", transform: "rotate(-90 16 " + (padT + plotH / 2) + ")", "font-size": 12, "font-weight": 600, fill: "#334155" }}, yLabel));
        container.appendChild(svg);
      }}

      var btnPow = document.getElementById("btn-metric-pow");
      var btnAt1 = document.getElementById("btn-metric-at1");
      var btnRep = document.getElementById("btn-metric-repair");
      function setActiveMetric(nextKey) {{
        activeMetric = nextKey;
        [btnPow, btnAt1, btnRep].forEach(function (b) {{
          if (b) b.classList.remove("active");
        }});
        if (nextKey === "pass_pow_k" && btnPow) btnPow.classList.add("active");
        if (nextKey === "pass_at_1" && btnAt1) btnAt1.classList.add("active");
        if (nextKey === "pass_at_1_repair" && btnRep) btnRep.classList.add("active");
        renderPareto(activeMetric);
        renderTracks(activeMetric);
      }}
      if (btnPow) {{
        btnPow.addEventListener("click", function () {{ setActiveMetric("pass_pow_k"); }});
      }}
      if (btnAt1) {{
        btnAt1.addEventListener("click", function () {{ setActiveMetric("pass_at_1"); }});
      }}
      if (btnRep) {{
        btnRep.addEventListener("click", function () {{ setActiveMetric("pass_at_1_repair"); }});
      }}
      renderPareto(activeMetric);
      renderTracks(activeMetric);
    }})();
  </script>
</body>
</html>
"""
