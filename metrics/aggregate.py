"""Multi-repeat aggregation and paired policy comparison (mean +/- std) per nis/experiment-plan.md."""

from __future__ import annotations

import statistics
from typing import Any, Mapping, Sequence

from .compare import _config_values_equal, _is_migration_only_config_key

METRIC_SPECS: tuple[tuple[str, str, str, int], ...] = (
    ("initial_wait_mean_s", "Среднее ожидание, с", "с", 4),
    ("initial_wait_p95_s", "P95 ожидания, с", "с", 4),
    ("initial_wait_p99_s", "P99 ожидания, с", "с", 4),
    ("total_time_mean_s", "Среднее полное время, с", "с", 4),
    ("total_time_p95_s", "P95 полного времени, с", "с", 4),
    ("total_time_p99_s", "P99 полного времени, с", "с", 4),
    ("slo_violation_rate_pct", "Нарушения SLO, %", "п.п.", 2),
    ("memory_mean_blocks", "Средняя память, блоки", "бл.", 2),
    ("memory_peak_blocks", "Пиковая память, блоки", "бл.", 2),
    ("migrations_completed", "Успешные миграции, шт.", "шт.", 2),
    ("migrations_cancelled", "Отменённые миграции, шт.", "шт.", 2),
    ("duration_s", "Длительность запуска, с", "с", 4),
)


def extract_run_scalars(metrics: Mapping[str, Any]) -> dict[str, float | None]:
    """Extract comparable scalar metrics from a compute_metrics() dictionary."""
    ov = metrics.get("overall", {})
    wt = ov.get("initial_wait_s", {})
    tt = ov.get("total_time_s", {})
    slo = ov.get("slo", {})
    mem = metrics.get("memory_blocks", {})
    migs = metrics.get("migrations", {})
    win = metrics.get("window", {})

    def _f(val: Any) -> float | None:
        return None if val is None else float(val)

    return {
        "initial_wait_mean_s": _f(wt.get("mean")),
        "initial_wait_p95_s": _f(wt.get("p95")),
        "initial_wait_p99_s": _f(wt.get("p99")),
        "total_time_mean_s": _f(tt.get("mean")),
        "total_time_p95_s": _f(tt.get("p95")),
        "total_time_p99_s": _f(tt.get("p99")),
        "slo_violation_rate_pct": _f(slo.get("violation_rate_pct")),
        "memory_mean_blocks": _f(mem.get("mean_total")),
        "memory_peak_blocks": _f(mem.get("peak_total")),
        "migrations_completed": _f(migs.get("completed")),
        "migrations_cancelled": _f(migs.get("cancelled")),
        "duration_s": _f(win.get("duration_s")),
    }


def summarize_series(values: Sequence[float]) -> dict[str, Any]:
    """Compute count, mean, and sample std (ddof=1; 0.0 for single sample)."""
    n = len(values)
    if n == 0:
        return {"count": 0, "mean": None, "std": None}
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n >= 2 else 0.0
    return {"count": n, "mean": mean, "std": std}


def aggregate_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics across repeats (mean and sample standard deviation)."""
    if not runs:
        raise ValueError("Cannot aggregate an empty sequence of runs")

    scalars = [extract_run_scalars(r) for r in runs]
    completed_count = sum(1 for r in runs if r.get("completed", True))
    incomplete_count = len(runs) - completed_count
    policies = sorted({str(r.get("policy")) for r in runs if r.get("policy") is not None})

    stats: dict[str, dict[str, Any]] = {}
    for key, _, _, _ in METRIC_SPECS:
        vals = [s[key] for s in scalars if s[key] is not None]
        stats[key] = summarize_series(vals)

    return {
        "mode": "single",
        "run_count": len(runs),
        "completed_count": completed_count,
        "incomplete_count": incomplete_count,
        "policies": policies,
        "run_ids": [r.get("run_id") for r in runs],
        "metrics": stats,
    }


def aggregate_paired_runs(
    baseline_runs: Sequence[Mapping[str, Any]],
    candidate_runs: Sequence[Mapping[str, Any]],
    *,
    baseline_label: str | None = None,
    candidate_label: str | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Aggregate paired repeats (candidate - baseline) with mean +/- std of metrics and deltas."""
    if not baseline_runs or not candidate_runs:
        raise ValueError("Both baseline_runs and candidate_runs must be non-empty")
    if len(baseline_runs) != len(candidate_runs):
        raise ValueError(
            f"Paired aggregation requires equal run counts: "
            f"baseline={len(baseline_runs)}, candidate={len(candidate_runs)}"
        )

    pairing_issues: list[str] = []
    pairing_warnings: list[str] = []
    for idx, (b_run, c_run) in enumerate(zip(baseline_runs, candidate_runs)):
        b_sha = b_run.get("trace_sha256")
        c_sha = c_run.get("trace_sha256")
        if b_sha and c_sha and b_sha != c_sha:
            pairing_issues.append(
                f"Repeat {idx}: trace_sha256 mismatch ({b_sha[:12]} vs {c_sha[:12]})"
            )
        elif bool(b_sha) != bool(c_sha):
            pairing_warnings.append(
                f"Repeat {idx}: only one run records trace_sha256"
            )
        b_cnt = b_run.get("counts", {}).get("arrived")
        c_cnt = c_run.get("counts", {}).get("arrived")
        if b_cnt is not None and c_cnt is not None and b_cnt != c_cnt:
            pairing_issues.append(
                f"Repeat {idx}: arrived request count mismatch ({b_cnt} vs {c_cnt})"
            )
        if not _config_values_equal(b_run.get("instances"), c_run.get("instances")):
            pairing_issues.append(
                f"Repeat {idx}: instances mismatch ({b_run.get('instances')} vs {c_run.get('instances')})"
            )
        if b_run.get("block_size_tokens") != c_run.get("block_size_tokens"):
            pairing_issues.append(
                f"Repeat {idx}: block_size_tokens mismatch "
                f"({b_run.get('block_size_tokens')} vs {c_run.get('block_size_tokens')})"
            )
        if b_run.get("profile_version") != c_run.get("profile_version"):
            pairing_issues.append(
                f"Repeat {idx}: profile_version mismatch "
                f"({b_run.get('profile_version')!r} vs {c_run.get('profile_version')!r})"
            )
        b_cfg = b_run.get("config") or {}
        c_cfg = c_run.get("config") or {}
        for key in sorted(set(b_cfg.keys()) | set(c_cfg.keys())):
            if _is_migration_only_config_key(key):
                continue
            if key not in b_cfg or key not in c_cfg or not _config_values_equal(b_cfg[key], c_cfg[key]):
                pairing_issues.append(
                    f"Repeat {idx}: config['{key}'] mismatch ({b_cfg.get(key)!r} vs {c_cfg.get(key)!r})"
                )

    if strict and pairing_issues:
        raise ValueError(
            "Incompatible paired runs cannot be aggregated:\n"
            + "\n".join(f"  - {msg}" for msg in pairing_issues)
        )

    pairing_warnings.extend(pairing_issues)

    b_agg = aggregate_runs(baseline_runs)
    c_agg = aggregate_runs(candidate_runs)

    b_scalars = [extract_run_scalars(r) for r in baseline_runs]
    c_scalars = [extract_run_scalars(r) for r in candidate_runs]

    deltas: dict[str, dict[str, Any]] = {}
    for key, _, _, _ in METRIC_SPECS:
        diffs = [
            cs[key] - bs[key]
            for bs, cs in zip(b_scalars, c_scalars)
            if bs[key] is not None and cs[key] is not None
        ]
        delta_key = "slo_violation_rate_pp" if key == "slo_violation_rate_pct" else key
        deltas[delta_key] = summarize_series(diffs)

    resolved_base = baseline_label or (
        b_agg["policies"][0] if len(b_agg["policies"]) == 1 else "baseline"
    )
    resolved_cand = candidate_label or (
        c_agg["policies"][0] if len(c_agg["policies"]) == 1 else "candidate"
    )

    return {
        "mode": "paired",
        "repeat_count": len(baseline_runs),
        "baseline_label": resolved_base,
        "candidate_label": resolved_cand,
        "pairing_warnings": pairing_warnings,
        "baseline": b_agg,
        "candidate": c_agg,
        "delta_candidate_minus_baseline": deltas,
    }


def _fmt_mean_std(stat: Mapping[str, Any], digits: int, signed: bool = False) -> str:
    mean = stat.get("mean")
    std = stat.get("std")
    if mean is None:
        return "—"
    fmt_m = f"+.{digits}f" if signed else f".{digits}f"
    if std is None:
        return format(mean, fmt_m)
    return f"{format(mean, fmt_m)} ± {std:.{digits}f}"


def format_aggregate_markdown(summary: Mapping[str, Any]) -> str:
    """Format single-policy or paired repeat aggregation as a Markdown table."""
    lines: list[str] = []
    if summary.get("mode") == "paired":
        b_lbl = summary["baseline_label"]
        c_lbl = summary["candidate_label"]
        lines.append(
            f"## Сводка запусков (`{c_lbl}` и `{b_lbl}`, по {summary['repeat_count']} на вариант)"
        )
        lines.append("")
        b_inc = summary["baseline"]["incomplete_count"]
        c_inc = summary["candidate"]["incomplete_count"]
        if b_inc or c_inc:
            lines.append(
                f"- Внимание: есть неполные запуски (`{b_lbl}`: {b_inc}, `{c_lbl}`: {c_inc})."
            )
        for warn in summary.get("pairing_warnings", []):
            lines.append(f"- Расхождение между запусками: {warn}")
        lines.append("")
        lines.append(
            f"| Метрика | `{b_lbl}` (ср. ± σ) | `{c_lbl}` (ср. ± σ) | Разница (`{c_lbl}` − `{b_lbl}`) |"
        )
        lines.append("| --- | ---: | ---: | ---: |")
        b_m = summary["baseline"]["metrics"]
        c_m = summary["candidate"]["metrics"]
        d_m = summary["delta_candidate_minus_baseline"]
        for key, label, diff_unit, digits in METRIC_SPECS:
            d_key = "slo_violation_rate_pp" if key == "slo_violation_rate_pct" else key
            d_str = _fmt_mean_std(d_m[d_key], digits, signed=True)
            if d_str != "—" and key == "slo_violation_rate_pct":
                d_str = f"{d_str} {diff_unit}"
            lines.append(
                f"| {label} | {_fmt_mean_std(b_m[key], digits)} | "
                f"{_fmt_mean_std(c_m[key], digits)} | {d_str} |"
            )
        return "\n".join(lines) + "\n"

    policies = ", ".join(summary.get("policies") or ["—"])
    lines.append(f"## Сводка по {summary['run_count']} повторам (политика: `{policies}`)")
    lines.append("")
    lines.append(
        f"- Полных запусков: **{summary['completed_count']}**, "
        f"неполных: **{summary['incomplete_count']}**."
    )
    lines.append("")
    lines.append("| Метрика | Среднее ± σ |")
    lines.append("| --- | ---: |")
    for key, label, _, digits in METRIC_SPECS:
        lines.append(f"| {label} | {_fmt_mean_std(summary['metrics'][key], digits)} |")
    return "\n".join(lines) + "\n"
