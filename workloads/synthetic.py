"""Synthetic trace generator and isolated A10 SLO calibration per nis/experiment-plan.md."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from metrics.calculator import quantile_ceil
from .trace import TraceRequest

# Fitted step latency coefficients for LLaMA-7B FP16 on A10 (nis/project.md)
PREFILL_A_MS = 13.09
PREFILL_B_MS = 0.20783
PREFILL_D_MS = 0.00000899

DECODE_A_MS = 30.17
DECODE_B_MS = 0.14361
DECODE_D_MS = 0.001103

PREFILL_TOKEN_BUDGET = 2048


def estimate_isolated_time_s(input_tokens: int, output_tokens: int) -> float:
    """Estimate isolated (batch=1, no queue/migration) execution time in seconds via nis/project.md."""
    if input_tokens <= 0 or output_tokens <= 0:
        raise ValueError("input_tokens and output_tokens must be positive")

    total_ms = 0.0
    rem_in = input_tokens
    ctx = 0
    while rem_in > 0:
        q = min(PREFILL_TOKEN_BUDGET, rem_in)
        a_term = q * ctx + q * (q + 1) / 2.0
        total_ms += PREFILL_A_MS + PREFILL_B_MS * q + PREFILL_D_MS * a_term
        ctx += q
        rem_in -= q

    # Last prefill step emits the first output token; remaining output_tokens - 1 steps are decode.
    for _ in range(output_tokens - 1):
        a_term = ctx + 1.0
        total_ms += DECODE_A_MS + DECODE_B_MS * 1.0 + DECODE_D_MS * a_term
        ctx += 1

    return total_ms / 1000.0


def calibrate_slo_from_isolated(isolated_times_s: Sequence[float]) -> dict[str, float]:
    """Compute tau = P95(isolated_times), S_normal = 2*tau, S_high = 1.5*tau."""
    if not isolated_times_s:
        raise ValueError("isolated_times_s must be non-empty")
    tau = quantile_ceil(isolated_times_s, 95, 100)
    return {
        "tau_p95_s": tau,
        "slo_normal_s": 2.0 * tau,
        "slo_high_s": 1.5 * tau,
        "isolated_mean_s": sum(isolated_times_s) / len(isolated_times_s),
        "isolated_min_s": min(isolated_times_s),
        "isolated_max_s": max(isolated_times_s),
    }


def generate_synthetic_trace(
    *,
    count: int,
    rate: float,
    seed: int,
    cv: float = 1.0,
    p_long: float = 0.2,
    p_high: float = 0.0,
    short_len: int = 128,
    long_len: int = 1024,
    slo_normal_s: float | None = None,
    slo_high_s: float | None = None,
) -> tuple[list[TraceRequest], dict[str, Any]]:
    """Generate synthetic trace per nis/experiment-plan.md (Poisson/Gamma arrivals, bimodal lengths)."""
    if count <= 0:
        raise ValueError("count must be positive")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("rate (lambda) must be finite and positive")
    if not math.isfinite(cv) or cv <= 0:
        raise ValueError("cv must be finite and positive")
    if not (0.0 <= p_long <= 1.0):
        raise ValueError("p_long must be in [0, 1]")
    if not (0.0 <= p_high <= 1.0):
        raise ValueError("p_high must be in [0, 1]")
    if short_len <= 0 or long_len <= 0:
        raise ValueError("short_len and long_len must be positive")
    if slo_normal_s is not None and (not math.isfinite(slo_normal_s) or slo_normal_s <= 0):
        raise ValueError("slo_normal_s must be finite and positive")
    if slo_high_s is not None and (not math.isfinite(slo_high_s) or slo_high_s <= 0):
        raise ValueError("slo_high_s must be finite and positive")

    # Separate deterministic RNG streams so varying one parameter (e.g. cv or rate)
    # preserves all other request attributes (lengths, priorities) for the same seed.
    rng_arr = random.Random(f"{seed}:arrivals")
    rng_len = random.Random(f"{seed}:lengths")
    rng_prio = random.Random(f"{seed}:priorities")
    shape = 1.0 / (cv * cv)
    scale = (cv * cv) / rate

    requests: list[TraceRequest] = []
    t = 0.0
    width = max(4, len(str(count)))

    for idx in range(count):
        if idx > 0:
            if abs(cv - 1.0) < 1e-12:
                dt = rng_arr.expovariate(rate)
            else:
                dt = rng_arr.gammavariate(shape, scale)
            t += dt

        inp = long_len if rng_len.random() < p_long else short_len
        out = long_len if rng_len.random() < p_long else short_len
        priority = "high" if rng_prio.random() < p_high else "normal"
        slo_s = slo_high_s if priority == "high" else slo_normal_s

        requests.append(
            TraceRequest(
                request_id=f"syn_{idx:0{width}d}",
                arrival_time_s=round(t, 6),
                input_tokens=inp,
                output_tokens=out,
                priority=priority,
                slo_s=slo_s,
            )
        )

    metadata: dict[str, Any] = {
        "source": "synthetic",
        "generator": "workloads.synthetic.generate_synthetic_trace",
        "params": {
            "count": count,
            "rate_rps": rate,
            "cv": cv,
            "p_long": p_long,
            "p_high": p_high,
            "short_len": short_len,
            "long_len": long_len,
            "seed": seed,
            "slo_normal_s": slo_normal_s,
            "slo_high_s": slo_high_s,
        },
        "summary": {
            "duration_s": requests[-1].arrival_time_s if requests else 0.0,
            "high_count": sum(1 for r in requests if r.priority == "high"),
            "long_input_count": sum(1 for r in requests if r.input_tokens == long_len),
            "long_output_count": sum(1 for r in requests if r.output_tokens == long_len),
        },
    }
    return requests, metadata
