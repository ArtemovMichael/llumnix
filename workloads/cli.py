"""CLI for generating, validating, and calibrating workload traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .burstgpt import prepare_burstgpt_trace
from .kt2_trace import generate_kt2_memory_wait_trace
from .synthetic import (
    calibrate_slo_from_isolated,
    estimate_isolated_time_s,
    generate_synthetic_trace,
)
from .trace import (
    DEFAULT_MAX_MODEL_LEN,
    compute_file_sha256,
    load_trace,
    summarize_trace,
    validate_trace,
    verify_trace_metadata,
    write_trace,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_KT2_TRACE = REPO_ROOT / "nis" / "data" / "kt2-paired-trace" / "trace.jsonl"


def cmd_generate_kt2(args: argparse.Namespace) -> int:
    requests, meta = generate_kt2_memory_wait_trace()
    out, meta_path, sha = write_trace(args.output, requests, meta)
    sys.stdout.write(
        f"Generated KT2 trace: {out} ({len(requests)} requests, sha256={sha[:12]}...)\n"
    )
    if meta_path:
        sys.stdout.write(f"Metadata: {meta_path}\n")
    return 0


def cmd_generate_synthetic(args: argparse.Namespace) -> int:
    requests, meta = generate_synthetic_trace(
        count=args.count,
        rate=args.rate,
        seed=args.seed,
        cv=args.cv,
        p_long=args.p_long,
        p_high=args.p_high,
        short_len=args.short_len,
        long_len=args.long_len,
        slo_normal_s=args.slo_normal,
        slo_high_s=args.slo_high,
    )
    out, meta_path, sha = write_trace(args.output, requests, meta)
    sys.stdout.write(
        f"Generated synthetic trace: {out} ({len(requests)} requests, sha256={sha[:12]}...)\n"
    )
    if meta_path:
        sys.stdout.write(f"Metadata: {meta_path}\n")
    return 0


def cmd_prepare_burstgpt(args: argparse.Namespace) -> int:
    requests, meta = prepare_burstgpt_trace(
        args.input,
        start_index=args.start_index,
        count=args.count,
        model_filter=args.model,
        log_type_filter=args.log_type,
        max_model_len=args.max_model_len,
        interval_scale=args.interval_scale,
        p_high=args.p_high,
        seed=args.seed,
        slo_normal_s=args.slo_normal,
        slo_high_s=args.slo_high,
    )
    out, meta_path, sha = write_trace(args.output, requests, meta, max_model_len=args.max_model_len)
    sys.stdout.write(
        f"Prepared BurstGPT trace: {out} ({len(requests)} requests, sha256={sha[:12]}...)\n"
    )
    if meta_path:
        sys.stdout.write(f"Metadata: {meta_path}\n")
    return 0


def cmd_validate_trace(args: argparse.Namespace) -> int:
    trace_path = Path(args.trace)
    requests = load_trace(trace_path)
    errors = validate_trace(requests, max_model_len=args.max_model_len)

    meta_path = trace_path.with_name(trace_path.stem + ".meta.json")
    meta_status = "no sidecar"
    if args.check_meta or meta_path.exists():
        meta_errors = verify_trace_metadata(trace_path, requests)
        if meta_errors:
            errors.extend(meta_errors)
            meta_status = "meta MISMATCH"
        else:
            meta_status = "meta sha256 OK"

    if errors:
        sys.stderr.write(f"Trace invalid ({len(errors)} error(s)):\n")
        for err in errors[:20]:
            sys.stderr.write(f"  - {err}\n")
        return 1

    sha = compute_file_sha256(trace_path)
    summary = summarize_trace(requests)
    sys.stdout.write(
        f"Trace OK: {args.trace} ({summary['count']} requests, "
        f"span={summary['duration_s']:.3f}s, high={summary['high_count']}, "
        f"sha256={sha[:12]}..., {meta_status})\n"
    )
    return 0


def cmd_calibrate_slo(args: argparse.Namespace) -> int:
    requests = load_trace(args.trace)
    if not requests:
        sys.stderr.write(f"Trace is empty: {args.trace}\n")
        return 1
    errors = validate_trace(requests, max_model_len=args.max_model_len)
    if errors:
        sys.stderr.write(f"Trace invalid ({len(errors)} error(s)):\n")
        for err in errors[:20]:
            sys.stderr.write(f"  - {err}\n")
        return 1
    isolated = [estimate_isolated_time_s(r.input_tokens, r.output_tokens) for r in requests]
    res = calibrate_slo_from_isolated(isolated)
    res["trace"] = args.trace
    res["request_count"] = len(requests)
    text = json.dumps(res, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m workloads",
        description="Workload trace generators, validation, and isolated A10 SLO calibration.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kt2 = sub.add_parser("generate-kt2", help="Generate the short KT2 memory-wait trace.")
    p_kt2.add_argument("--output", default=str(DEFAULT_KT2_TRACE))
    p_kt2.set_defaults(func=cmd_generate_kt2)

    p_syn = sub.add_parser("generate-synthetic", help="Generate a synthetic trace per experiment-plan.md.")
    p_syn.add_argument("--count", type=int, required=True)
    p_syn.add_argument("--rate", type=float, required=True, help="Arrival rate lambda (req/s).")
    p_syn.add_argument("--seed", type=int, default=0)
    p_syn.add_argument("--cv", type=float, default=1.0, help="Inter-arrival CV (1=Poisson, 2=Gamma).")
    p_syn.add_argument("--p-long", type=float, default=0.2)
    p_syn.add_argument("--p-high", type=float, default=0.0)
    p_syn.add_argument("--short-len", type=int, default=128)
    p_syn.add_argument("--long-len", type=int, default=1024)
    p_syn.add_argument("--slo-normal", type=float, default=None)
    p_syn.add_argument("--slo-high", type=float, default=None)
    p_syn.add_argument("--output", required=True)
    p_syn.set_defaults(func=cmd_generate_synthetic)

    p_bg = sub.add_parser("prepare-burstgpt", help="Filter and scale a BurstGPT CSV trace.")
    p_bg.add_argument("--input", required=True)
    p_bg.add_argument("--output", required=True)
    p_bg.add_argument("--start-index", type=int, default=0)
    p_bg.add_argument("--count", type=int, default=None)
    p_bg.add_argument("--model", default=None)
    p_bg.add_argument("--log-type", default=None)
    p_bg.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p_bg.add_argument("--interval-scale", type=float, default=1.0)
    p_bg.add_argument("--p-high", type=float, default=0.0)
    p_bg.add_argument("--seed", type=int, default=0)
    p_bg.add_argument("--slo-normal", type=float, default=None)
    p_bg.add_argument("--slo-high", type=float, default=None)
    p_bg.set_defaults(func=cmd_prepare_burstgpt)

    p_val = sub.add_parser("validate-trace", help="Validate a JSONL workload trace.")
    p_val.add_argument("trace")
    p_val.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p_val.add_argument(
        "--check-meta",
        action="store_true",
        help="Require <stem>.meta.json sidecar and verify SHA-256 + request_count.",
    )
    p_val.set_defaults(func=cmd_validate_trace)

    p_cal = sub.add_parser("calibrate-slo", help="Estimate tau (P95 isolated time) and SLO thresholds.")
    p_cal.add_argument("trace")
    p_cal.add_argument("--max-model-len", type=int, default=DEFAULT_MAX_MODEL_LEN)
    p_cal.add_argument("--output", help="Write calibration JSON to file.")
    p_cal.set_defaults(func=cmd_calibrate_slo)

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
