"""Tests for KT2 short trace, synthetic workload generator, SLO calibration, and BurstGPT filter."""

from __future__ import annotations

import contextlib
import io
import json
import math
from pathlib import Path
import statistics
import tempfile
import unittest

from workloads.burstgpt import prepare_burstgpt_trace
from workloads.cli import main as workloads_cli_main
from workloads.synthetic import (
    calibrate_slo_from_isolated,
    estimate_isolated_time_s,
    generate_synthetic_trace,
)
from workloads.trace import compute_file_sha256, load_trace, validate_trace, verify_trace_metadata

REPO_ROOT = Path(__file__).resolve().parent.parent
KT2_TRACE = REPO_ROOT / "nis" / "data" / "kt2-paired-trace" / "trace.jsonl"
KT2_META = REPO_ROOT / "nis" / "data" / "kt2-paired-trace" / "trace.meta.json"


class TestWorkloads(unittest.TestCase):
    def test_kt2_trace_artifact_is_valid_and_matches_checksum(self) -> None:
        reqs = load_trace(KT2_TRACE)
        meta = json.loads(KT2_META.read_text(encoding="utf-8"))

        self.assertEqual(validate_trace(reqs), [])
        self.assertEqual(len(reqs), 17)
        self.assertEqual(compute_file_sha256(KT2_TRACE), meta["sha256"])
        self.assertEqual(verify_trace_metadata(KT2_TRACE, reqs), [])
        self.assertTrue(meta["analytical_checks"]["r16_must_wait_on_a"])
        self.assertTrue(meta["analytical_checks"]["zero_preemption_on_a_after_one_migration"])
        self.assertTrue(meta["analytical_checks"]["zero_preemption_on_b_after_one_migration"])
        self.assertLessEqual(meta["analytical_checks"]["b_peak_after_one_migration_blocks"], 963)

    def test_synthetic_reproducibility_and_distributions(self) -> None:
        r1, m1 = generate_synthetic_trace(count=200, rate=2.0, seed=42, cv=1.0, p_long=0.2, p_high=0.1)
        r2, _ = generate_synthetic_trace(count=200, rate=2.0, seed=42, cv=1.0, p_long=0.2, p_high=0.1)
        r3, _ = generate_synthetic_trace(count=200, rate=2.0, seed=43, cv=1.0, p_long=0.2, p_high=0.1)

        self.assertEqual(r1, r2)
        self.assertNotEqual(r1, r3)
        self.assertEqual(validate_trace(r1), [])
        self.assertEqual(r1[0].arrival_time_s, 0.0)
        self.assertEqual(m1["params"]["seed"], 42)

        # Check Gamma CV=2.0 empirical mean and CV on larger sample
        bursty, _ = generate_synthetic_trace(count=4000, rate=2.0, seed=7, cv=2.0, p_long=0.0, p_high=0.0)
        self.assertEqual(validate_trace(bursty), [])
        deltas = [
            bursty[i].arrival_time_s - bursty[i - 1].arrival_time_s
            for i in range(1, len(bursty))
        ]
        emp_mean = statistics.mean(deltas)
        emp_cv = statistics.stdev(deltas) / emp_mean
        self.assertTrue(0.42 <= emp_mean <= 0.58, f"Unexpected Gamma mean: {emp_mean}")
        self.assertTrue(1.75 <= emp_cv <= 2.25, f"Unexpected Gamma CV: {emp_cv}")
        self.assertTrue(all(r.input_tokens == 128 and r.output_tokens == 128 for r in bursty))
        self.assertTrue(all(r.priority == "normal" for r in bursty))

    def test_isolated_latency_and_slo_calibration(self) -> None:
        # Check exact A10 formula from nis/project.md for input=128, output=128
        t_short = estimate_isolated_time_s(128, 128)
        # Prefill ~ 39.8 ms + 127 decode steps * ~30.5 ms ~ 3.9 s
        self.assertTrue(3.7 < t_short < 4.2, f"Unexpected isolated time: {t_short}")

        cal = calibrate_slo_from_isolated([1.0, 2.0, 3.0, 4.0, 5.0])
        # ceil(0.95 * 5) = 5 -> tau = 5.0
        self.assertAlmostEqual(cal["tau_p95_s"], 5.0, places=12)
        self.assertAlmostEqual(cal["slo_normal_s"], 10.0, places=12)
        self.assertAlmostEqual(cal["slo_high_s"], 7.5, places=12)

    def test_burstgpt_filtering_and_interval_scaling(self) -> None:
        csv_content = "\n".join(
            [
                "Timestamp,Model,Request tokens,Response tokens,Log Type,Status",
                "10.0,ChatGPT,100,50,Conversation log,ok",
                "12.0,ChatGPT,0,50,Conversation log,ok",          # non_positive_lengths
                "13.0,ChatGPT,1500,600,Conversation log,ok",      # exceeds_max_model_len (2100 > 2048)
                "14.0,GPT-4,200,100,Conversation log,ok",         # model_mismatch
                "15.0,ChatGPT,200,100,API log,ok",                # log_type_mismatch
                "16.0,ChatGPT,200,100,Conversation log,error",    # unsuccessful_status
                "17.0,ChatGPT,200,100,Conversation log,",         # unsuccessful_status (empty)
                "20.0,ChatGPT,300,120,Conversation log,ok",
                "25.0,ChatGPT,512,64,Conversation log,ok",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "sample_burstgpt.csv"
            csv_path.write_text(csv_content, encoding="utf-8")

            reqs, meta = prepare_burstgpt_trace(
                csv_path,
                model_filter="ChatGPT",
                log_type_filter="Conversation log",
                interval_scale=0.5,
                p_high=0.0,
                seed=0,
            )

        self.assertEqual(validate_trace(reqs), [])
        self.assertEqual(len(reqs), 3)
        # Timestamps 10, 20, 25 -> shifted 0, 10, 15 -> scaled by 0.5 -> 0.0, 5.0, 7.5
        self.assertEqual([r.arrival_time_s for r in reqs], [0.0, 5.0, 7.5])
        self.assertEqual([(r.input_tokens, r.output_tokens) for r in reqs], [(100, 50), (300, 120), (512, 64)])
        ex = meta["filtering_stats"]["exclusions_by_reason"]
        self.assertEqual(ex["non_positive_lengths"], 1)
        self.assertEqual(ex["exceeds_max_model_len"], 1)
        self.assertEqual(ex["model_mismatch"], 1)
        self.assertEqual(ex["log_type_mismatch"], 1)
        self.assertEqual(ex["unsuccessful_status"], 2)
        self.assertEqual(meta["filtering_stats"]["kept_rows"], 3)

    def test_synthetic_single_parameter_change_preserves_other_attributes(self) -> None:
        base, _ = generate_synthetic_trace(count=100, rate=1.0, seed=123, cv=1.0, p_long=0.2, p_high=0.1)
        bursty, _ = generate_synthetic_trace(count=100, rate=1.0, seed=123, cv=2.0, p_long=0.2, p_high=0.1)
        faster, _ = generate_synthetic_trace(count=100, rate=2.0, seed=123, cv=1.0, p_long=0.2, p_high=0.1)
        more_long, _ = generate_synthetic_trace(count=100, rate=1.0, seed=123, cv=1.0, p_long=0.5, p_high=0.1)
        no_high, _ = generate_synthetic_trace(count=100, rate=1.0, seed=123, cv=1.0, p_long=0.2, p_high=0.0)

        # Changing cv or rate preserves exact lengths & priorities
        self.assertEqual(
            [(r.input_tokens, r.output_tokens, r.priority) for r in base],
            [(r.input_tokens, r.output_tokens, r.priority) for r in bursty],
        )
        self.assertEqual(
            [(r.input_tokens, r.output_tokens, r.priority) for r in base],
            [(r.input_tokens, r.output_tokens, r.priority) for r in faster],
        )
        # Changing p_long preserves exact arrival times & priorities
        self.assertEqual(
            [(r.arrival_time_s, r.priority) for r in base],
            [(r.arrival_time_s, r.priority) for r in more_long],
        )
        # Changing p_high preserves exact arrival times & lengths
        self.assertEqual(
            [(r.arrival_time_s, r.input_tokens, r.output_tokens) for r in base],
            [(r.arrival_time_s, r.input_tokens, r.output_tokens) for r in no_high],
        )

    def test_burstgpt_edge_cases_and_non_finite_trace_validation(self) -> None:
        from workloads.trace import TraceRequest

        # Non-finite arrival / slo caught by validate_trace
        errs = validate_trace(
            [TraceRequest("r1", float("nan"), 100, 50, "normal", float("inf"))]
        )
        self.assertEqual(len(errs), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Out-of-order timestamps (10, 20, 15) must raise ValueError
            bad_ts = Path(tmpdir) / "bad_ts.csv"
            bad_ts.write_text(
                "Timestamp,Request tokens,Response tokens\n10.0,100,50\n20.0,100,50\n15.0,100,50\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                prepare_burstgpt_trace(bad_ts)

            # 2. Requesting model_filter when Model column is absent must raise ValueError
            with self.assertRaises(ValueError):
                prepare_burstgpt_trace(bad_ts, model_filter="ChatGPT")

            # 3. BOM header, NaN/float rows excluded as parse_error, exact count check, 5-digit ID padding
            bom_csv = Path(tmpdir) / "bom.csv"
            rows = ["\ufeffTimestamp,Request tokens,Response tokens"]
            rows.append("nan,100,50")
            rows.append("1.0,100.5,50")
            for i in range(5):
                rows.append(f"{10.0 + i},100,50")
            bom_csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

            reqs, meta = prepare_burstgpt_trace(bom_csv, start_index=0, count=5)
            self.assertEqual(len(reqs), 5)
            self.assertEqual(meta["filtering_stats"]["exclusions_by_reason"]["parse_error"], 2)

            with self.assertRaises(ValueError):
                prepare_burstgpt_trace(bom_csv, start_index=3, count=5)

            # Check zero-padding when start_index + len >= 10000
            big_csv = Path(tmpdir) / "big.csv"
            big_rows = ["Timestamp,Request tokens,Response tokens"] + [
                f"{float(i)},100,50" for i in range(10002)
            ]
            big_csv.write_text("\n".join(big_rows) + "\n", encoding="utf-8")
            tail, _ = prepare_burstgpt_trace(big_csv, start_index=9998, count=4)
            self.assertEqual(
                [r.request_id for r in tail],
                ["bgpt_09998", "bgpt_09999", "bgpt_10000", "bgpt_10001"],
            )

    def test_workloads_cli_end_to_end_and_tampered_checksum_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            syn_path = Path(tmpdir) / "syn.jsonl"
            slo_path = Path(tmpdir) / "slo.json"
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
                self.assertEqual(
                    workloads_cli_main(
                        [
                            "generate-synthetic",
                            "--count",
                            "50",
                            "--rate",
                            "1.0",
                            "--seed",
                            "5",
                            "--output",
                            str(syn_path),
                        ]
                    ),
                    0,
                )
                self.assertEqual(workloads_cli_main(["validate-trace", str(syn_path), "--check-meta"]), 0)
                self.assertEqual(
                    workloads_cli_main(["calibrate-slo", str(syn_path), "--output", str(slo_path)]),
                    0,
                )
            self.assertIn("meta sha256 OK", out_buf.getvalue())
            cal = json.loads(slo_path.read_text(encoding="utf-8"))
            self.assertEqual(cal["request_count"], 50)
            self.assertGreater(cal["slo_normal_s"], cal["slo_high_s"])

            # Tampering with trace must fail checksum verification
            syn_path.write_text(syn_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            err_tamper = io.StringIO()
            with contextlib.redirect_stderr(err_tamper):
                self.assertEqual(workloads_cli_main(["validate-trace", str(syn_path), "--check-meta"]), 1)
            self.assertIn("sha256 mismatch", err_tamper.getvalue())

            # Missing file returns clean exit code 1 (no uncaught exception)
            err_missing = io.StringIO()
            with contextlib.redirect_stderr(err_missing):
                self.assertEqual(workloads_cli_main(["validate-trace", str(Path(tmpdir) / "missing.jsonl")]), 1)
            self.assertIn("Error:", err_missing.getvalue())

    def test_trace_loader_and_validator_reject_float_and_bool_coercion(self) -> None:
        from workloads.trace import TraceRequest

        bad_rows = [
            '{"request_id": "r1", "arrival_time_s": 0.0, "input_tokens": 128.9, "output_tokens": 64, "priority": "normal"}',
            '{"request_id": "r1", "arrival_time_s": 0.0, "input_tokens": 128, "output_tokens": true, "priority": "normal"}',
            '{"request_id": "r1", "arrival_time_s": true, "input_tokens": 128, "output_tokens": 64, "priority": "normal"}',
            '{"request_id": "r1", "arrival_time_s": 0.0, "input_tokens": 128, "output_tokens": 64, "priority": "normal", "slo_s": false}',
            '{"request_id": 123, "arrival_time_s": 0.0, "input_tokens": 128, "output_tokens": 64, "priority": "normal"}',
            '{"request_id": "r1", "arrival_time_s": 0.0, "input_tokens": 128, "output_tokens": 64, "priority": 1}',
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, line in enumerate(bad_rows):
                p = Path(tmpdir) / f"bad_{idx}.jsonl"
                p.write_text(line + "\n", encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"load_trace should reject {line}"):
                    load_trace(p)
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = workloads_cli_main(["validate-trace", str(p)])
                self.assertEqual(rc, 1)

        # Direct validate_trace call must also reject float/bool tokens without coercion
        errs = validate_trace([TraceRequest("r1", 0.0, 128.9, True, "normal", False)])  # type: ignore[arg-type]
        joined = "\n".join(errs)
        self.assertIn("non-integer input_tokens", joined)
        self.assertIn("non-integer output_tokens", joined)
        self.assertIn("invalid slo_s", joined)


if __name__ == "__main__":
    unittest.main()
