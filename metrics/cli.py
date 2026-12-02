"""Command-line interface for validating logs, calculating metrics, and comparing paired runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .aggregate import aggregate_paired_runs, aggregate_runs, format_aggregate_markdown
from .calculator import compute_metrics, format_metrics_markdown
from .compare import compare_paired_runs, format_paired_comparison_markdown, format_paired_comparison_text
from .schema import load_event_log
from .validator import validate_event_log

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KT1_EVENTS = REPO_ROOT / "nis" / "data" / "kt1-reference" / "events.jsonl"
DEFAULT_KT1_EXPECTED = REPO_ROOT / "nis" / "data" / "kt1-reference" / "expected_metrics.json"


def _emit(text: str, output_path: str | None) -> None:
    if output_path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def cmd_validate(args: argparse.Namespace) -> int:
    run_meta, events = load_event_log(args.events)
    report = validate_event_log(run_meta, events, allow_incomplete=args.allow_incomplete)
    _emit(json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", args.output)
    return 0 if report.ok else 1


def cmd_analyze(args: argparse.Namespace) -> int:
    run_meta, events = load_event_log(args.events)
    val = validate_event_log(run_meta, events, allow_incomplete=args.allow_incomplete)
    if not val.ok and not args.ignore_validation:
        sys.stderr.write(
            f"Validation failed with {len(val.errors)} error(s):\n"
            + "\n".join(f"  - [{e.code}] (seq={e.seq}, t={e.time}): {e.message}" for e in val.errors)
            + "\n"
        )
        return 1
    metrics = compute_metrics(run_meta, events)
    if args.format == "markdown":
        text = format_metrics_markdown(metrics)
    else:
        text = json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
    _emit(text, args.output)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    no_meta, no_events = load_event_log(args.no_migration)
    wi_meta, wi_events = load_event_log(args.with_migration)
    report = compare_paired_runs(
        no_meta,
        no_events,
        wi_meta,
        wi_events,
        waiting_request_id=args.waiting_request,
        allow_incomplete=args.allow_incomplete,
    )
    output_format = args.format
    if output_format is None:
        output_format = "text" if not args.output and sys.stdout.isatty() else "markdown"
    if output_format == "markdown":
        text = format_paired_comparison_markdown(report)
    elif output_format == "json":
        text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    else:
        text = format_paired_comparison_text(report)
    _emit(text, args.output)
    return 0 if report["valid_pairing"] else 1


def _assert_close(label: str, actual: Any, expected: Any, tol: float = 1e-9) -> str | None:
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if abs(float(actual) - float(expected)) > tol:
            return f"{label}: actual={actual}, expected={expected}"
        return None
    if actual != expected:
        return f"{label}: actual={actual!r}, expected={expected!r}"
    return None


def cmd_verify_kt1(args: argparse.Namespace) -> int:
    run_meta, events = load_event_log(args.events)
    val = validate_event_log(run_meta, events)
    if not val.ok:
        sys.stderr.write("KT1 reference log failed invariant validation:\n")
        for err in val.errors:
            sys.stderr.write(f"  - [{err.code}] {err.message}\n")
        return 1

    metrics = compute_metrics(run_meta, events)
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))

    checks = [
        ("overall.initial_wait_s.mean", metrics["overall"]["initial_wait_s"]["mean"], expected["initial_wait_mean_s"]),
        ("overall.slo.violation_rate_pct", metrics["overall"]["slo"]["violation_rate_pct"], expected["slo_violation_rate_pct"]),
        ("by_priority.high.slo.violation_rate_pct", metrics["by_priority"]["high"]["slo"]["violation_rate_pct"], expected["slo_violation_high_pct"]),
        ("by_priority.normal.slo.violation_rate_pct", metrics["by_priority"]["normal"]["slo"]["violation_rate_pct"], expected["slo_violation_normal_pct"]),
        ("memory_blocks.mean_total", metrics["memory_blocks"]["mean_total"], expected["memory_mean_blocks"]),
        ("memory_blocks.peak_total", metrics["memory_blocks"]["peak_total"], expected["memory_peak_blocks"]),
        ("migrations.completed", metrics["migrations"]["completed"], expected["migrations_completed"]),
        ("migrations.cancelled", metrics["migrations"]["cancelled"], expected["migrations_cancelled"]),
    ]
    mismatches = [msg for lbl, act, exp in checks if (msg := _assert_close(lbl, act, exp)) is not None]
    if mismatches:
        sys.stderr.write("KT1 verification FAILED:\n" + "\n".join(f"  - {m}" for m in mismatches) + "\n")
        return 1

    sys.stdout.write("KT1 manual reference verification PASSED (all 8 metrics + invariants match).\n")
    sys.stdout.write(format_metrics_markdown(metrics))
    return 0


def _load_metrics_input(
    path: str | Path,
    *,
    allow_incomplete: bool,
    ignore_validation: bool,
) -> dict[str, Any]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "overall" not in data or "memory_blocks" not in data:
            raise ValueError(f"{p}: JSON file is not a compute_metrics() output")
        return data
    run_meta, events = load_event_log(p)
    val = validate_event_log(run_meta, events, allow_incomplete=allow_incomplete)
    if not val.ok and not ignore_validation:
        err_lines = "\n".join(
            f"  - [{e.code}] (seq={e.seq}, t={e.time}): {e.message}" for e in val.errors
        )
        raise ValueError(f"{p}: validation failed with {len(val.errors)} error(s):\n{err_lines}")
    return compute_metrics(run_meta, events)


def cmd_aggregate(args: argparse.Namespace) -> int:
    has_paired = bool(args.baseline or args.candidate)
    if has_paired and args.inputs:
        sys.stderr.write("Error: pass either positional inputs OR --baseline/--candidate, not both.\n")
        return 1
    if has_paired:
        if not args.baseline or not args.candidate:
            sys.stderr.write("Error: paired mode requires both --baseline and --candidate.\n")
            return 1
        base_runs = [
            _load_metrics_input(
                p, allow_incomplete=args.allow_incomplete, ignore_validation=args.ignore_validation
            )
            for p in args.baseline
        ]
        cand_runs = [
            _load_metrics_input(
                p, allow_incomplete=args.allow_incomplete, ignore_validation=args.ignore_validation
            )
            for p in args.candidate
        ]
        summary = aggregate_paired_runs(
            base_runs,
            cand_runs,
            baseline_label=args.baseline_label,
            candidate_label=args.candidate_label,
            strict=not args.allow_mismatched,
        )
    else:
        if not args.inputs:
            sys.stderr.write("Error: provide at least one event log (.jsonl) or metrics (.json) file.\n")
            return 1
        runs = [
            _load_metrics_input(
                p, allow_incomplete=args.allow_incomplete, ignore_validation=args.ignore_validation
            )
            for p in args.inputs
        ]
        summary = aggregate_runs(runs)

    if args.format == "markdown":
        text = format_aggregate_markdown(summary)
    else:
        text = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    _emit(text, args.output)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m metrics",
        description="Validation, metrics calculation, and paired comparison for Llumnix simulator logs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Check all log invariants.")
    p_val.add_argument("events", help="Path to JSONL event log.")
    p_val.add_argument("--allow-incomplete", action="store_true", help="Do not fail on incomplete run.")
    p_val.add_argument("--output", help="Write JSON report to file.")
    p_val.set_defaults(func=cmd_validate)

    p_an = sub.add_parser("analyze", help="Validate log and compute metrics.")
    p_an.add_argument("events", help="Path to JSONL event log.")
    p_an.add_argument("--format", choices=("json", "markdown"), default="markdown")
    p_an.add_argument("--allow-incomplete", action="store_true")
    p_an.add_argument("--ignore-validation", action="store_true")
    p_an.add_argument("--output", help="Write output to file.")
    p_an.set_defaults(func=cmd_analyze)

    p_cmp = sub.add_parser("compare", help="Compare paired runs (without migration vs with migration).")
    p_cmp.add_argument("no_migration", help="Path to JSONL log without migration.")
    p_cmp.add_argument("with_migration", help="Path to JSONL log with migration.")
    p_cmp.add_argument("--waiting-request", help="Explicit request_id of the waiting request.")
    p_cmp.add_argument("--format", choices=("text", "json", "markdown"),
                       help="Default: text in the terminal, Markdown for files and redirected output.")
    p_cmp.add_argument("--allow-incomplete", action="store_true")
    p_cmp.add_argument("--output", help="Write output to file.")
    p_cmp.set_defaults(func=cmd_compare)

    p_kt1 = sub.add_parser("verify-kt1", help="Verify calculator and validator against KT1 manual reference.")
    p_kt1.add_argument("--events", default=str(DEFAULT_KT1_EVENTS))
    p_kt1.add_argument("--expected", default=str(DEFAULT_KT1_EXPECTED))
    p_kt1.set_defaults(func=cmd_verify_kt1)

    p_agg = sub.add_parser(
        "aggregate",
        help="Aggregate metrics across repeats (mean +/- std) or paired repeats across two policies.",
    )
    p_agg.add_argument("inputs", nargs="*", help="Single-policy repeat logs (.jsonl) or metrics (.json).")
    p_agg.add_argument("--baseline", nargs="+", help="Baseline repeat logs/metrics for paired aggregation.")
    p_agg.add_argument("--candidate", nargs="+", help="Candidate repeat logs/metrics for paired aggregation.")
    p_agg.add_argument("--baseline-label", default=None)
    p_agg.add_argument("--candidate-label", default=None)
    p_agg.add_argument("--format", choices=("json", "markdown"), default="markdown")
    p_agg.add_argument("--allow-incomplete", action="store_true")
    p_agg.add_argument("--ignore-validation", action="store_true")
    p_agg.add_argument(
        "--allow-mismatched",
        action="store_true",
        help="Allow aggregating paired runs with mismatched trace/config/profile (report warnings instead of failing).",
    )
    p_agg.add_argument("--output", help="Write output to file.")
    p_agg.set_defaults(func=cmd_aggregate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
