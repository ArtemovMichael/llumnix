"""Short reproducible trace for the KT2 paired run (without migration vs with migration)."""

from __future__ import annotations

import math
from typing import Any

from .synthetic import estimate_isolated_time_s
from .trace import TraceRequest

# A10 profile constants from nis/project.md and nis/data/llama7b-a10/metadata.json
A10_CAPACITY_BLOCKS = 963
BLOCK_SIZE_TOKENS = 16


def generate_kt2_memory_wait_trace() -> tuple[list[TraceRequest], dict[str, Any]]:
    """Create the 17-request KT2 trace where request r16 waits for KV memory on instance A.

    Design rationale (2 identical A10 instances A and B, M = 963 blocks, 16 tokens/block):
    - r00..r15 arrive in 8 staggered pairs (t = 0.00/0.01, 0.50/0.51, ..., 3.50/3.51).
      Each even request (1728 in, 160 out) has initial KV = 108 blocks and peak KV = 118 blocks.
      Each odd request  (1792 in,  64 out) has initial KV = 112 blocks and peak KV = 116 blocks.
    - Because each pair finishes single-request prefill (< 0.42 s) before the next pair arrives
      at +0.50 s, and U_A < U_B at every even arrival while U_A + 108 > U_B at every odd arrival,
      Round-Robin, Least-Loaded, and Llumnix (max F) all produce the exact same initial assignment:
      even requests -> A (8 active), odd requests -> B (8 active).
    - Peak KV on A without r16 is 8 * 118 = 944 <= 963; peak KV on B is 8 * 116 = 928 <= 963
      (no unintended preemption).
    - At t = 4.10 s (after all 16 requests finished prefill and entered decode, while B is still
      busy until ~6.02 s), r16 (1920 in = 120 blocks, 64 out, max 124 blocks) arrives.
      At t = 4.10 s, U_A (~874) < U_B (~905), so all policies route r16 to A, where
      U_A + 120 > 963 -> r16 must wait in A's queue (F_A < 0).
    - Around t ~ 6.02 s, B's first short request finishes (freeing 116 blocks -> F_B > 2).
      With migration, Llumnix migrates one decode request from A to B (copy ~0.38 s, pause 25 ms),
      allowing r16 to start around t ~ 6.5 s (wait ~2.4 s, meets SLO = 7.0 s).
      Without migration, r16 waits until A's first long request finishes at t ~ 10.4 s
      (wait ~6.3 s, violates SLO = 7.0 s).
    """
    requests: list[TraceRequest] = []
    for k in range(8):
        t_pair = round(0.5 * k, 2)
        requests.append(
            TraceRequest(
                request_id=f"r{2 * k:02d}",
                arrival_time_s=t_pair,
                input_tokens=1728,
                output_tokens=160,
                priority="normal",
                slo_s=15.0,
            )
        )
        requests.append(
            TraceRequest(
                request_id=f"r{2 * k + 1:02d}",
                arrival_time_s=round(t_pair + 0.01, 2),
                input_tokens=1792,
                output_tokens=64,
                priority="normal",
                slo_s=15.0,
            )
        )

    requests.append(
        TraceRequest(
            request_id="r16",
            arrival_time_s=4.10,
            input_tokens=1920,
            output_tokens=64,
            priority="normal",
            slo_s=7.0,
        )
    )

    isolated_a = estimate_isolated_time_s(1728, 160)
    isolated_b = estimate_isolated_time_s(1792, 64)
    isolated_wait = estimate_isolated_time_s(1920, 64)

    a_init_blocks = 8 * math.ceil(1728 / BLOCK_SIZE_TOKENS)
    a_peak_blocks = 8 * math.ceil((1728 + 160 - 1) / BLOCK_SIZE_TOKENS)
    b_peak_blocks = 8 * math.ceil((1792 + 64 - 1) / BLOCK_SIZE_TOKENS)
    r16_init_blocks = math.ceil(1920 / BLOCK_SIZE_TOKENS)
    r16_peak_blocks = math.ceil((1920 + 64 - 1) / BLOCK_SIZE_TOKENS)
    a_post_mig_peak_blocks = 7 * math.ceil((1728 + 160 - 1) / BLOCK_SIZE_TOKENS) + r16_peak_blocks
    b_post_mig_peak_blocks = (
        7 * math.ceil((1792 + 64 - 1) / BLOCK_SIZE_TOKENS)
        + math.ceil((1728 + 160 - 1) / BLOCK_SIZE_TOKENS)
    )

    metadata: dict[str, Any] = {
        "source": "kt2_handcrafted_memory_wait",
        "generator": "workloads.kt2_trace.generate_kt2_memory_wait_trace",
        "waiting_request_id": "r16",
        "target_cluster": {
            "instances": ["A", "B"],
            "capacity_blocks_per_instance": A10_CAPACITY_BLOCKS,
            "block_size_tokens": BLOCK_SIZE_TOKENS,
            "max_num_seqs": 16,
            "max_model_len": 2048,
        },
        "expected_initial_assignment": {
            "A": [f"r{2 * k:02d}" for k in range(8)] + ["r16"],
            "B": [f"r{2 * k + 1:02d}" for k in range(8)],
        },
        "analytical_checks": {
            "a_initial_kv_blocks": a_init_blocks,
            "a_peak_kv_without_r16_blocks": a_peak_blocks,
            "b_peak_kv_blocks": b_peak_blocks,
            "r16_required_initial_blocks": r16_init_blocks,
            "a_plus_r16_initial_blocks": a_init_blocks + r16_init_blocks,
            "r16_must_wait_on_a": (a_init_blocks + r16_init_blocks) > A10_CAPACITY_BLOCKS,
            "a_peak_after_one_migration_plus_r16_blocks": a_post_mig_peak_blocks,
            "zero_preemption_on_a_after_one_migration": a_post_mig_peak_blocks <= A10_CAPACITY_BLOCKS,
            "b_peak_after_one_migration_blocks": b_post_mig_peak_blocks,
            "zero_preemption_on_b_after_one_migration": b_post_mig_peak_blocks <= A10_CAPACITY_BLOCKS,
            "isolated_time_s": {
                "a_background_1728_160": round(isolated_a, 4),
                "b_background_1792_64": round(isolated_b, 4),
                "r16_waiting_1920_64": round(isolated_wait, 4),
            },
        },
    }
    return requests, metadata
