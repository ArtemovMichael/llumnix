"""Tests for metrics calculator edge cases, EventLogger round-trip, and paired comparison."""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import tempfile
import unittest

from metrics.aggregate import aggregate_paired_runs, aggregate_runs, format_aggregate_markdown
from metrics.calculator import compute_metrics, format_metrics_markdown, quantile_ceil
from metrics.cli import main as metrics_cli_main
from metrics.compare import compare_paired_runs, format_paired_comparison_markdown
from metrics.schema import Event, EventLogger, RunMeta, load_event_log, write_event_log
from metrics.validator import validate_event_log


class TestCalculatorAndCompare(unittest.TestCase):
    def test_quantile_ceil_exact_integer_math(self) -> None:
        # Check tricky N values where float 0.95 * N could lose precision
        for n in (1, 2, 20, 60, 100, 140, 200):
            xs = [float(i) for i in range(1, n + 1)]
            expected_95 = float((95 * n + 99) // 100)
            expected_99 = float((99 * n + 99) // 100)
            self.assertEqual(quantile_ceil(xs, 95, 100), expected_95)
            self.assertEqual(quantile_ceil(xs, 99, 100), expected_99)

    def test_empty_priority_class_and_strict_slo_and_preemption_first_prefill(self) -> None:
        meta = RunMeta(
            run_id="edge-case",
            policy="llumnix",
            migration_enabled=False,
            instances={"A": {"capacity_blocks": 20}},
        )
        # r1 arrives at 1.0, starts prefill at 1.1 (wait=0.1), preempted at 1.15,
        # re-prefills at 1.2, finishes at 1.3 -> total = 0.3 == slo_s (NOT violated despite 1.3-1.0 float)
        events = [
            Event(1.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=0.3),
            Event(1.1, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 5, "reserved_blocks": 0}}),
            Event(1.15, 3, "request_preempt", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(1.2, 4, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 5, "reserved_blocks": 0}}),
            Event(1.3, 5, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        val = validate_event_log(meta, events)
        self.assertTrue(val.ok, val.errors)

        m = compute_metrics(meta, events)
        self.assertAlmostEqual(m["requests"][0]["initial_wait_s"], 0.1, places=12)
        self.assertEqual(m["requests"][0]["preemptions"], 1)
        self.assertFalse(m["requests"][0]["slo_violated"])
        self.assertEqual(m["by_priority"]["high"], {"count": 0, "status": "нет запросов"})
        self.assertIn("нет запросов", format_metrics_markdown(m))

    def test_event_logger_round_trip_and_two_stage_migration_comparison(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            no_path = Path(tmpdir) / "no_mig.jsonl"
            wi_path = Path(tmpdir) / "with_mig.jsonl"

            meta_no = RunMeta(
                run_id="pair-no-mig",
                policy="llumnix_no_migration",
                migration_enabled=False,
                instances={"A": {"capacity_blocks": 12}, "B": {"capacity_blocks": 12}},
            )
            with EventLogger(no_path, meta_no) as log:
                log.request_arrive(time=0.0, request_id="r1", instance="A", priority="normal", slo_s=10.0)
                log.prefill_start(time=0.0, request_id="r1", instance="A", memory={"A": (6, 0), "B": (0, 0)})
                log.request_arrive(time=1.0, request_id="r2", instance="A", priority="normal", slo_s=5.0)
                # Without migration, r2 waits until r1 finishes at t=6.0
                log.request_finish(time=6.0, request_id="r1", instance="A", memory={"A": (0, 0)})
                log.prefill_start(time=6.0, request_id="r2", instance="A", memory={"A": (8, 0)})
                log.request_finish(time=8.0, request_id="r2", instance="A", memory={"A": (0, 0)})
                log.run_end(time=8.0, status="completed")

            meta_wi = RunMeta(
                run_id="pair-with-mig",
                policy="llumnix",
                migration_enabled=True,
                instances={"A": {"capacity_blocks": 12}, "B": {"capacity_blocks": 12}},
            )
            with EventLogger(wi_path, meta_wi) as log:
                log.request_arrive(time=0.0, request_id="r1", instance="A", priority="normal", slo_s=10.0)
                log.prefill_start(time=0.0, request_id="r1", instance="A", memory={"A": (6, 0), "B": (0, 0)})
                log.request_arrive(time=1.0, request_id="r2", instance="A", priority="normal", slo_s=5.0)
                log.migration_start(
                    time=1.1,
                    migration_id="m1",
                    request_id="r1",
                    src_instance="A",
                    dst_instance="B",
                    reserved_blocks=6,
                    memory={"B": (0, 6)},
                )
                log.migration_pause_start(
                    time=1.475,
                    migration_id="m1",
                    request_id="r1",
                    src_instance="A",
                    dst_instance="B",
                    precopy_duration_s=0.375,
                )
                log.migration_complete(
                    time=1.500,
                    migration_id="m1",
                    request_id="r1",
                    src_instance="A",
                    dst_instance="B",
                    copy_duration_s=0.400,
                    pause_duration_s=0.025,
                    copied_blocks=6,
                    memory={"A": (0, 0), "B": (6, 0)},
                )
                log.prefill_start(time=1.500, request_id="r2", instance="A", memory={"A": (8, 0)})
                log.request_finish(time=3.500, request_id="r2", instance="A", memory={"A": (0, 0)})
                log.request_finish(time=6.025, request_id="r1", instance="B", memory={"B": (0, 0)})
                log.run_end(time=6.025, status="completed")

            m_no, ev_no = load_event_log(no_path)
            m_wi, ev_wi = load_event_log(wi_path)
            cmp_rep = compare_paired_runs(m_no, ev_no, m_wi, ev_wi)

            self.assertTrue(cmp_rep["valid_pairing"], cmp_rep["pairing_issues"])
            self.assertTrue(cmp_rep["initial_assignment_matches"])
            self.assertEqual(cmp_rep["waiting_request"]["request_id"], "r2")
            self.assertAlmostEqual(
                cmp_rep["waiting_request"]["no_migration"]["first_prefill_start_s"], 6.0, places=9
            )
            self.assertAlmostEqual(
                cmp_rep["waiting_request"]["with_migration"]["first_prefill_start_s"], 1.5, places=9
            )
            self.assertTrue(cmp_rep["waiting_request"]["no_migration"]["slo_violated"])
            self.assertFalse(cmp_rep["waiting_request"]["with_migration"]["slo_violated"])

            mig_detail = cmp_rep["migrations_with_migration"]["details"][0]
            self.assertAlmostEqual(mig_detail["kv_copy_duration_s"], 0.400, places=9)
            self.assertAlmostEqual(mig_detail["pause_duration_s"], 0.025, places=9)

            md = format_paired_comparison_markdown(cmp_rep)
            self.assertIn("Копирование KV-кэша", md)
            self.assertIn("Остановка (пауза) запроса", md)
            self.assertIn("seq=", md)
            self.assertEqual(cmp_rep["waiting_request"]["no_migration"]["first_prefill_seq"], 5)
            self.assertEqual(cmp_rep["waiting_request"]["with_migration"]["first_prefill_seq"], 7)

    def test_compare_detects_mismatched_initial_assignment(self) -> None:
        meta = RunMeta("r", "llumnix", False, {"A": {"capacity_blocks": 10}, "B": {"capacity_blocks": 10}})
        ev_a = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 2, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        ev_b = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="B", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="B", memory={"B": {"used_blocks": 2, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="B", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        rep = compare_paired_runs(meta, ev_a, meta, ev_b)
        self.assertFalse(rep["initial_assignment_matches"])
        self.assertFalse(rep["valid_pairing"])

    def test_compare_empty_runs_missing_waiting_request_and_slo_mismatch(self) -> None:
        meta = RunMeta("r", "llumnix", False, {"A": {"capacity_blocks": 10}})
        # Empty logs must not crash markdown rendering
        empty_rep = compare_paired_runs(meta, [], meta, [])
        md_empty = format_paired_comparison_markdown(empty_rep)
        self.assertIn("Среднее ожидание", md_empty)
        self.assertNotIn("— п.п.", md_empty)

        ev_a = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=5.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 2, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        ev_b = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=6.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 2, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        rep = compare_paired_runs(meta, ev_a, meta, ev_b, waiting_request_id="r99")
        self.assertFalse(rep["valid_pairing"])
        joined = "\n".join(rep["pairing_issues"])
        self.assertIn("slo_s differs", joined)
        self.assertIn("r99", joined)

    def test_calculator_preserves_seq_order_within_time_eps_and_validates_quantile(self) -> None:
        meta = RunMeta("r", "llumnix", False, {"A": {"capacity_blocks": 10}})
        # seq=2 has timestamp 5e-13 earlier than seq=1 (within TIME_EPS=1e-12)
        events = [
            Event(1.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(1.0 - 5e-13, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 2, "reserved_blocks": 0}}),
            Event(2.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        self.assertTrue(validate_event_log(meta, events).ok)
        m = compute_metrics(meta, events)
        self.assertIsNotNone(m["requests"][0]["first_prefill_start_s"])
        with self.assertRaises(ValueError):
            quantile_ceil([1.0, 2.0], 0, 100)
        with self.assertRaises(ValueError):
            quantile_ceil([1.0, 2.0], 101, 100)

    def test_event_logger_safety_in_memory_extra_and_run_meta_from_trace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            trace_file = Path(tmpdir) / "t.jsonl"
            trace_file.write_text(
                '{"request_id": "r1", "arrival_time_s": 0.0, "input_tokens": 128, "output_tokens": 128, "priority": "normal"}\n',
                encoding="utf-8",
            )
            meta = RunMeta.from_trace(
                trace_file,
                run_id="r-meta",
                policy="llumnix",
                migration_enabled=True,
                instances={"A": {"capacity_blocks": 20}},
                config={"k": 1.0},
            )
            self.assertEqual(len(meta.trace_sha256 or ""), 64)

            # Writing without open() must raise RuntimeError
            unopened = EventLogger(Path(tmpdir) / "never_opened.jsonl", meta)
            with self.assertRaises(RuntimeError):
                unopened.request_arrive(time=0.0, request_id="r1", instance="A")

            # In-memory logger (path=None) + extra fields round-trip via write_event_log
            mem_log = EventLogger(None, meta)
            mem_log.request_arrive(time=0.0, request_id="r1", instance="A", extra={"F_A": 20.0})
            mem_log.prefill_start(time=0.0, request_id="r1", instance="A", memory={"A": (8, 0)})
            mem_log.request_finish(time=1.0, request_id="r1", instance="A", memory={"A": (0, 0)})
            mem_log.run_end(time=1.0, status="completed")

            out_log = Path(tmpdir) / "saved.jsonl"
            write_event_log(out_log, meta, mem_log.events)
            loaded_meta, loaded_events = load_event_log(out_log)
            self.assertEqual(loaded_meta.config, {"k": 1.0})
            self.assertEqual(loaded_events[0].extra, {"F_A": 20.0})

            m = compute_metrics(loaded_meta, loaded_events)
            self.assertEqual(m["config"], {"k": 1.0})
            self.assertAlmostEqual(m["memory_blocks"]["mean_used"], 8.0, places=12)
            self.assertAlmostEqual(m["memory_blocks"]["mean_reserved"], 0.0, places=12)
            self.assertIn("По экземплярам", format_metrics_markdown(m))

    def test_compare_markdown_displays_validation_errors(self) -> None:
        meta = RunMeta("r", "llumnix", False, {"A": {"capacity_blocks": 5}})
        bad_ev = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 9, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        rep = compare_paired_runs(meta, bad_ev, meta, bad_ev)
        self.assertFalse(rep["valid_pairing"])
        md = format_paired_comparison_markdown(rep)
        self.assertIn("MEMORY_OVER_CAPACITY", md)

    def test_aggregate_single_and_paired_repeats_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            def _write_run(name: str, policy: str, wait: float, total: float, slo: float, sha: str) -> Path:
                p = Path(tmpdir) / name
                meta = RunMeta(
                    run_id=name,
                    policy=policy,
                    migration_enabled=(policy == "llumnix"),
                    instances={"A": {"capacity_blocks": 20}},
                    trace_sha256=sha,
                )
                with EventLogger(p, meta) as log:
                    log.request_arrive(time=0.0, request_id="r1", instance="A", priority="normal", slo_s=slo)
                    log.prefill_start(time=wait, request_id="r1", instance="A", memory={"A": (4, 0)})
                    log.request_finish(time=total, request_id="r1", instance="A", memory={"A": (0, 0)})
                    log.run_end(time=total, status="completed")
                return p

            b0 = _write_run("b0.jsonl", "least_loaded", 2.0, 5.0, 4.0, "aaa111")  # late (100%)
            b1 = _write_run("b1.jsonl", "least_loaded", 4.0, 7.0, 8.0, "bbb222")  # on time (0%)
            c0 = _write_run("c0.jsonl", "llumnix", 1.0, 3.0, 4.0, "aaa111")       # on time (0%)
            c1 = _write_run("c1.jsonl", "llumnix", 2.0, 5.0, 8.0, "bbb222")       # on time (0%)

            m_b = [compute_metrics(*load_event_log(p)) for p in (b0, b1)]
            m_c = [compute_metrics(*load_event_log(p)) for p in (c0, c1)]

            single = aggregate_runs(m_b)
            self.assertAlmostEqual(single["metrics"]["initial_wait_mean_s"]["mean"], 3.0, places=12)
            self.assertAlmostEqual(single["metrics"]["slo_violation_rate_pct"]["mean"], 50.0, places=12)
            self.assertIn("±", format_aggregate_markdown(single))

            paired = aggregate_paired_runs(m_b, m_c)
            self.assertEqual(paired["pairing_warnings"], [])
            # Wait diffs: (1-2)=-1, (2-4)=-2 -> mean=-1.5
            self.assertAlmostEqual(
                paired["delta_candidate_minus_baseline"]["initial_wait_mean_s"]["mean"],
                -1.5,
                places=12,
            )
            # SLO diffs: (0-100)=-100 pp, (0-0)=0 pp -> mean=-50 pp
            self.assertAlmostEqual(
                paired["delta_candidate_minus_baseline"]["slo_violation_rate_pp"]["mean"],
                -50.0,
                places=12,
            )
            md = format_aggregate_markdown(paired)
            self.assertIn("п.п.", md)

            # End-to-end CLI commands (validate, analyze, compare, aggregate, missing file)
            out_md = Path(tmpdir) / "agg.md"
            self.assertEqual(metrics_cli_main(["validate", str(b0), "--output", str(Path(tmpdir) / "v.json")]), 0)
            self.assertEqual(metrics_cli_main(["analyze", str(b0), "--format", "json", "--output", str(Path(tmpdir) / "b0.json")]), 0)
            self.assertEqual(metrics_cli_main(["compare", str(b0), str(c0), "--format", "markdown", "--output", str(Path(tmpdir) / "cmp.md")]), 0)
            self.assertEqual(
                metrics_cli_main(
                    [
                        "aggregate",
                        "--baseline",
                        str(Path(tmpdir) / "b0.json"),
                        str(b1),
                        "--candidate",
                        str(c0),
                        str(c1),
                        "--output",
                        str(out_md),
                    ]
                ),
                0,
            )
            self.assertIn("-50.00", out_md.read_text(encoding="utf-8"))
            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_missing = metrics_cli_main(["validate", str(Path(tmpdir) / "does_not_exist.jsonl")])
            self.assertEqual(rc_missing, 1)
            self.assertIn("Error:", err_buf.getvalue())

    def test_compare_and_aggregate_reject_mismatched_config_memory_and_profile(self) -> None:
        base_events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=5.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        meta_no = RunMeta(
            run_id="no-mig",
            policy="llumnix_no_migration",
            migration_enabled=False,
            instances={"A": {"capacity_blocks": 963}, "B": {"capacity_blocks": 963}},
            block_size_tokens=16,
            profile_version="llama7b-a10-v1",
            trace_sha256="aaaa1111",
            config={"mixed_step_factor": 1.0, "step_model": "a10-fit-v1"},
        )
        # Valid pair: migration-only config keys on with_mig are allowed
        meta_ok = RunMeta(
            run_id="with-mig",
            policy="llumnix",
            migration_enabled=True,
            instances={"A": {"capacity_blocks": 963}, "B": {"capacity_blocks": 963}},
            block_size_tokens=16,
            profile_version="llama7b-a10-v1",
            trace_sha256="aaaa1111",
            config={
                "mixed_step_factor": 1.0,
                "step_model": "a10-fit-v1",
                "migration_cost": 1.0,
                "migration_check_period_s": 0.1,
            },
        )
        rep_ok = compare_paired_runs(meta_no, base_events, meta_ok, base_events)
        self.assertTrue(rep_ok["valid_pairing"], rep_ok["pairing_issues"])
        self.assertTrue(rep_ok["config_matches"])
        self.assertEqual(rep_ok["pairing_warnings"], [])

        # Mismatched capacity, block size, profile_version, trace_sha256, and step model config
        meta_diff = RunMeta(
            run_id="with-mig-diff",
            policy="llumnix",
            migration_enabled=True,
            instances={"A": {"capacity_blocks": 512}, "B": {"capacity_blocks": 512}},
            block_size_tokens=32,
            profile_version="llama7b-a10-v2",
            trace_sha256="bbbb2222",
            config={"mixed_step_factor": 1.5, "step_model": "a10-fit-v2"},
        )
        rep_bad = compare_paired_runs(meta_no, base_events, meta_diff, base_events)
        self.assertFalse(rep_bad["valid_pairing"])
        self.assertFalse(rep_bad["config_matches"])
        joined = "\n".join(rep_bad["pairing_issues"])
        self.assertIn("Instance capacities differ", joined)
        self.assertIn("block_size_tokens differs", joined)
        self.assertIn("profile_version differs", joined)
        self.assertIn("trace_sha256 differs", joined)
        self.assertIn("config['mixed_step_factor'] differs", joined)
        self.assertIn("config['step_model'] differs", joined)

        md = format_paired_comparison_markdown(rep_bad)
        self.assertIn("ЕСТЬ ПРОБЛЕМЫ", md)
        self.assertIn("совпадение конфигурации и профиля: **нет**", md)

        # Missing run_meta on one side is also rejected
        rep_half_meta = compare_paired_runs(meta_no, base_events, None, base_events)
        self.assertFalse(rep_half_meta["valid_pairing"])
        self.assertFalse(rep_half_meta["config_matches"])

        # CLI compare and CLI aggregate both reject mismatched runs by default
        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "no.jsonl"
            p2 = Path(tmpdir) / "wi.jsonl"
            write_event_log(p1, meta_no, base_events)
            write_event_log(p2, meta_diff, base_events)
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_cmp = metrics_cli_main(["compare", str(p1), str(p2), "--format", "markdown"])
            self.assertEqual(rc_cmp, 1)
            self.assertIn("profile_version differs", out_buf.getvalue())

            err_buf = io.StringIO()
            with contextlib.redirect_stderr(err_buf):
                rc_agg = metrics_cli_main(["aggregate", "--baseline", str(p1), "--candidate", str(p2)])
            self.assertEqual(rc_agg, 1)
            self.assertIn("Incompatible paired runs", err_buf.getvalue())

            out_allow = io.StringIO()
            with contextlib.redirect_stdout(out_allow):
                rc_allow = metrics_cli_main(
                    ["aggregate", "--baseline", str(p1), "--candidate", str(p2), "--allow-mismatched"]
                )
            self.assertEqual(rc_allow, 0)
            self.assertIn("profile_version mismatch", out_allow.getvalue())

        # aggregate_paired_runs raises ValueError by default, warns when strict=False
        m_no = compute_metrics(meta_no, base_events)
        m_diff = compute_metrics(meta_diff, base_events)
        with self.assertRaises(ValueError):
            aggregate_paired_runs([m_no], [m_diff])
        agg_warn_rep = aggregate_paired_runs([m_no], [m_diff], strict=False)
        agg_warn = "\n".join(agg_warn_rep["pairing_warnings"])
        self.assertIn("instances mismatch", agg_warn)
        self.assertIn("profile_version mismatch", agg_warn)
        self.assertIn("config['mixed_step_factor'] mismatch", agg_warn)

    def test_schema_rejects_bool_and_float_coercion_in_event_and_run_meta(self) -> None:
        bad_events = [
            {"time": True, "seq": 1, "event_type": "kv_update"},
            {"time": 0.0, "seq": True, "event_type": "kv_update"},
            {"time": 0.0, "seq": 1.5, "event_type": "kv_update"},
            {"time": 0.0, "seq": 1, "event_type": "request_arrive", "input_tokens": 128.9},
            {"time": 0.0, "seq": 1, "event_type": "request_arrive", "output_tokens": True},
            {
                "time": 0.0,
                "seq": 1,
                "event_type": "kv_update",
                "memory": {"A": {"used_blocks": 4.9, "reserved_blocks": 0}},
            },
        ]
        for payload in bad_events:
            with self.assertRaises((TypeError, ValueError), msg=f"Should reject {payload}"):
                Event.from_dict(payload)

        with self.assertRaises(TypeError):
            RunMeta.from_dict({"block_size_tokens": 16.5})
        with self.assertRaises(TypeError):
            RunMeta.from_dict({"migration_enabled": "yes"})
        with self.assertRaises(TypeError):
            RunMeta.from_dict({"instances": {"A": {"capacity_blocks": 12.5}}})
        with self.assertRaises(TypeError):
            RunMeta.from_dict({"instances": {"A": {"capacity_blocks": True}}})
        bad_meta = RunMeta("r", "llumnix", False, {"A": {"capacity_blocks": 12.5}})
        with self.assertRaises(TypeError):
            bad_meta.instance_capacities()

    def test_compare_rejects_declared_incomplete_unless_allowed_and_warns_one_sided_sha(self) -> None:
        meta_no = RunMeta(
            "no",
            "llumnix",
            False,
            {"A": {"capacity_blocks": 20}},
            profile_version="v1",
            trace_sha256="aaaa1111",
        )
        meta_wi = RunMeta(
            "wi",
            "llumnix",
            True,
            {"A": {"capacity_blocks": 20}},
            profile_version="v1",
        )
        ev_inc = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=5.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "run_end", status="incomplete", stop_reason="timeout"),
        ]
        ev_ok = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=5.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(1.0, 4, "run_end", status="completed"),
        ]

        rep_strict = compare_paired_runs(meta_no, ev_inc, meta_wi, ev_ok, allow_incomplete=False)
        self.assertFalse(rep_strict["valid_pairing"])
        self.assertIn("no_migration run is incomplete", "\n".join(rep_strict["pairing_issues"]))

        rep_allowed = compare_paired_runs(meta_no, ev_inc, meta_wi, ev_ok, allow_incomplete=True)
        self.assertTrue(rep_allowed["valid_pairing"], rep_allowed["pairing_issues"])

        # Passing migration_enabled=False as with_migration emits a warning
        rep_both_no = compare_paired_runs(meta_no, ev_ok, meta_no, ev_ok)
        self.assertTrue(rep_both_no["valid_pairing"], rep_both_no["pairing_issues"])
        self.assertTrue(
            any("migration_enabled=False" in w for w in rep_both_no["pairing_warnings"])
        )

        # aggregate_paired_runs warns when only one side records trace_sha256
        agg = aggregate_paired_runs(
            [compute_metrics(meta_no, ev_ok)],
            [compute_metrics(meta_wi, ev_ok)],
        )
        self.assertTrue(any("only one run records trace_sha256" in w for w in agg["pairing_warnings"]))


if __name__ == "__main__":
    unittest.main()
