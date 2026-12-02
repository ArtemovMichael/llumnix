"""BurstGPT CSV loader, filter, exclusion logger, and interval scaler per nis/experiment-plan.md."""

from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import random
from typing import Any

from .trace import DEFAULT_MAX_MODEL_LEN, TIME_EPS, TraceRequest


def _find_column(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def prepare_burstgpt_trace(
    csv_path: str | Path,
    *,
    start_index: int = 0,
    count: int | None = None,
    model_filter: str | None = None,
    log_type_filter: str | None = None,
    max_model_len: int = DEFAULT_MAX_MODEL_LEN,
    interval_scale: float = 1.0,
    p_high: float = 0.0,
    seed: int = 0,
    slo_normal_s: float | None = None,
    slo_high_s: float | None = None,
) -> tuple[list[TraceRequest], dict[str, Any]]:
    """Filter BurstGPT CSV, slice a fragment, scale arrival intervals, and return (requests, meta)."""
    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    if count is not None and count <= 0:
        raise ValueError("count must be positive")
    if not math.isfinite(interval_scale) or interval_scale <= 0:
        raise ValueError("interval_scale must be finite and positive")
    if not (0.0 <= p_high <= 1.0):
        raise ValueError("p_high must be in [0, 1]")
    if slo_normal_s is not None and (not math.isfinite(slo_normal_s) or slo_normal_s <= 0):
        raise ValueError("slo_normal_s must be finite and positive")
    if slo_high_s is not None and (not math.isfinite(slo_high_s) or slo_high_s <= 0):
        raise ValueError("slo_high_s must be finite and positive")

    src = Path(csv_path)
    exclusions: Counter[str] = Counter()
    filtered_rows: list[tuple[float, int, int]] = []
    total_rows = 0

    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{src}: CSV has no header")

        col_ts = _find_column(reader.fieldnames, ("Timestamp", "timestamp", "time"))
        col_in = _find_column(
            reader.fieldnames, ("Request tokens", "request_tokens", "input_tokens", "prompt_tokens")
        )
        col_out = _find_column(
            reader.fieldnames,
            ("Response tokens", "response_tokens", "output_tokens", "completion_tokens"),
        )
        col_model = _find_column(reader.fieldnames, ("Model", "model"))
        col_type = _find_column(reader.fieldnames, ("Log Type", "log_type", "type"))
        col_status = _find_column(reader.fieldnames, ("Status", "status", "success"))

        if not col_ts or not col_in or not col_out:
            raise ValueError(
                f"{src}: missing required columns (found {reader.fieldnames}; "
                "need Timestamp, Request tokens, Response tokens)"
            )
        if model_filter is not None and col_model is None:
            raise ValueError(
                f"{src}: model_filter={model_filter!r} requested, but CSV has no Model column "
                f"(found {reader.fieldnames})"
            )
        if log_type_filter is not None and col_type is None:
            raise ValueError(
                f"{src}: log_type_filter={log_type_filter!r} requested, but CSV has no Log Type column "
                f"(found {reader.fieldnames})"
            )

        for row in reader:
            total_rows += 1
            if col_status is not None:
                raw_status = (row.get(col_status) or "").strip().lower()
                if raw_status and raw_status not in ("ok", "success", "succeeded", "200", "true", "1"):
                    exclusions["unsuccessful_status"] += 1
                    continue

            if model_filter is not None and col_model is not None:
                if (row.get(col_model) or "").strip() != model_filter:
                    exclusions["model_mismatch"] += 1
                    continue

            if log_type_filter is not None and col_type is not None:
                if (row.get(col_type) or "").strip() != log_type_filter:
                    exclusions["log_type_mismatch"] += 1
                    continue

            try:
                ts = float(row[col_ts])
                in_f = float(row[col_in])
                out_f = float(row[col_out])
            except (TypeError, ValueError):
                exclusions["parse_error"] += 1
                continue

            if (
                not math.isfinite(ts)
                or not math.isfinite(in_f)
                or not math.isfinite(out_f)
                or not in_f.is_integer()
                or not out_f.is_integer()
            ):
                exclusions["parse_error"] += 1
                continue

            in_tok = int(in_f)
            out_tok = int(out_f)

            if in_tok <= 0 or out_tok <= 0:
                exclusions["non_positive_lengths"] += 1
                continue

            if in_tok + out_tok > max_model_len:
                exclusions["exceeds_max_model_len"] += 1
                continue

            filtered_rows.append((ts, in_tok, out_tok))

    # Preserve original order and verify non-decreasing timestamps
    end_index = len(filtered_rows) if count is None else start_index + count
    fragment = filtered_rows[start_index:end_index]
    if not fragment:
        raise ValueError(
            f"Empty BurstGPT fragment [{start_index}:{end_index}] after filtering "
            f"(kept {len(filtered_rows)} of {total_rows} rows)"
        )
    if count is not None and len(fragment) < count:
        raise ValueError(
            f"Insufficient BurstGPT rows for fragment [{start_index}:{end_index}]: "
            f"requested {count}, got {len(fragment)} (kept {len(filtered_rows)} of {total_rows} rows)"
        )

    rng = random.Random(seed)
    t0 = fragment[0][0]
    prev_ts: float | None = None
    width = max(4, len(str(start_index + len(fragment) - 1)))
    requests: list[TraceRequest] = []
    for idx, (ts, in_tok, out_tok) in enumerate(fragment):
        if prev_ts is not None and ts < prev_ts - TIME_EPS:
            raise ValueError(
                f"BurstGPT timestamps are not non-decreasing at fragment index {idx}: "
                f"{ts} < previous {prev_ts}"
            )
        prev_ts = ts
        scaled_t = (ts - t0) * interval_scale
        if scaled_t < -TIME_EPS:
            raise ValueError(
                f"BurstGPT timestamps are not non-decreasing at fragment index {idx}: {ts} < {t0}"
            )
        priority = "high" if rng.random() < p_high else "normal"
        slo_s = slo_high_s if priority == "high" else slo_normal_s
        requests.append(
            TraceRequest(
                request_id=f"bgpt_{start_index + idx:0{width}d}",
                arrival_time_s=max(0.0, round(scaled_t, 6)),
                input_tokens=in_tok,
                output_tokens=out_tok,
                priority=priority,
                slo_s=slo_s,
            )
        )

    metadata: dict[str, Any] = {
        "source": "BurstGPT",
        "source_file": str(src.name),
        "filters": {
            "model": model_filter,
            "log_type": log_type_filter,
            "max_model_len": max_model_len,
            "positive_lengths_only": True,
            "successful_only": True,
        },
        "filtering_stats": {
            "total_input_rows": total_rows,
            "kept_rows": len(filtered_rows),
            "excluded_rows": sum(exclusions.values()),
            "exclusions_by_reason": dict(exclusions),
        },
        "fragment": {
            "start_index": start_index,
            "end_index": start_index + len(fragment),
            "interval_scale": interval_scale,
            "original_t0_s": t0,
            "original_t_end_s": fragment[-1][0],
            "p_high": p_high,
            "seed": seed,
            "slo_normal_s": slo_normal_s,
            "slo_high_s": slo_high_s,
        },
    }
    return requests, metadata
