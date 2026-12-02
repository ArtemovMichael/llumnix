"""Tests verifying the metrics pipeline against the KT1 manual reference from nis/checkpoints/01.md."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import unittest

from metrics.calculator import compute_metrics, format_metrics_markdown
from metrics.cli import main as metrics_cli_main
from metrics.schema import load_event_log
from metrics.validator import validate_event_log

REPO_ROOT = Path(__file__).resolve().parent.parent
KT1_EVENTS = REPO_ROOT / "nis" / "data" / "kt1-reference" / "events.jsonl"
KT1_EXPECTED = REPO_ROOT / "nis" / "data" / "kt1-reference" / "expected_metrics.json"


class TestKT1ManualReference(unittest.TestCase):
    def test_kt1_invariants_and_exact_metrics(self) -> None:
        run_meta, events = load_event_log(KT1_EVENTS)
        expected = json.loads(KT1_EXPECTED.read_text(encoding="utf-8"))

        val = validate_event_log(run_meta, events)
        self.assertTrue(val.ok, f"Unexpected validation errors: {val.errors}")
        self.assertTrue(val.is_complete)
        self.assertEqual(val.warnings, [])

        m = compute_metrics(run_meta, events)
        self.assertTrue(m["completed"])
        self.assertAlmostEqual(
            m["overall"]["initial_wait_s"]["mean"], expected["initial_wait_mean_s"], places=12
        )
        self.assertAlmostEqual(
            m["overall"]["slo"]["violation_rate_pct"], expected["slo_violation_rate_pct"], places=12
        )
        self.assertAlmostEqual(
            m["by_priority"]["high"]["slo"]["violation_rate_pct"],
            expected["slo_violation_high_pct"],
            places=12,
        )
        self.assertAlmostEqual(
            m["by_priority"]["normal"]["slo"]["violation_rate_pct"],
            expected["slo_violation_normal_pct"],
            places=12,
        )
        self.assertAlmostEqual(
            m["memory_blocks"]["mean_total"], expected["memory_mean_blocks"], places=12
        )
        self.assertEqual(m["memory_blocks"]["peak_total"], expected["memory_peak_blocks"])
        self.assertEqual(m["migrations"]["completed"], expected["migrations_completed"])
        self.assertEqual(m["migrations"]["cancelled"], expected["migrations_cancelled"])

        # Per-request exact checks: r1 violates (4 > 3), r2 does not (4 == 4)
        by_id = {r["request_id"]: r for r in m["requests"]}
        self.assertEqual(by_id["r1"]["initial_wait_s"], 0.0)
        self.assertEqual(by_id["r1"]["total_time_s"], 4.0)
        self.assertTrue(by_id["r1"]["slo_violated"])
        self.assertEqual(by_id["r2"]["initial_wait_s"], 2.0)
        self.assertEqual(by_id["r2"]["total_time_s"], 4.0)
        self.assertFalse(by_id["r2"]["slo_violated"])

        md = format_metrics_markdown(m)
        self.assertIn("8.0000", md)
        self.assertIn("14", md)

    def test_verify_kt1_cli_succeeds(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = metrics_cli_main(
                [
                    "verify-kt1",
                    "--events",
                    str(KT1_EVENTS),
                    "--expected",
                    str(KT1_EXPECTED),
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("PASSED", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
