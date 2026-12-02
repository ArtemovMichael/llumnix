"""Positive and negative tests for all simulator event-log invariants."""

from __future__ import annotations

import unittest

from metrics.schema import Event, RunMeta
from metrics.validator import validate_event_log


def _meta(cap: int = 12) -> RunMeta:
    return RunMeta(
        run_id="test-run",
        policy="llumnix",
        migration_enabled=True,
        instances={"A": {"capacity_blocks": cap}, "B": {"capacity_blocks": cap}},
    )


def _error_codes(meta: RunMeta | None, events: list[Event], **kwargs) -> set[str]:
    report = validate_event_log(meta, events, **kwargs)
    return {issue.code for issue in report.errors}


class TestEventLogValidator(unittest.TestCase):
    def test_valid_preemption_and_migration_cancel(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=10.0),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.5, 4, "migration_cancel", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reason="preempted", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(1.5, 5, "request_preempt", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(2.0, 6, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(3.0, 7, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(3.0, 8, "run_end", status="completed"),
        ]
        rep = validate_event_log(_meta(), events)
        self.assertTrue(rep.ok, rep.errors)
        self.assertTrue(rep.is_complete)
        self.assertEqual(rep.stats["migrations_cancelled"], 1)

    def test_valid_incomplete_run_declared(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(5.0, 3, "run_end", status="incomplete", stop_reason="time_limit"),
        ]
        rep = validate_event_log(_meta(), events)
        self.assertTrue(rep.ok, rep.errors)
        self.assertFalse(rep.is_complete)
        self.assertEqual(rep.stats["stop_reason"], "time_limit")

    def test_duplicate_request_id_and_seq_and_time_regression(self) -> None:
        events = [
            Event(1.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.5, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
        ]
        codes = _error_codes(_meta(), events, allow_incomplete=True)
        self.assertIn("DUPLICATE_REQUEST_ID", codes)
        self.assertIn("SEQ_NOT_INCREASING", codes)
        self.assertIn("TIME_REGRESSION", codes)

    def test_memory_negative_and_over_capacity(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 13, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": -1, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(cap=12), events, allow_incomplete=True)
        self.assertIn("MEMORY_OVER_CAPACITY", codes)
        self.assertIn("MEMORY_NEGATIVE", codes)

    def test_owner_mismatch_and_finished_request_mutation(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="B", memory={"B": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="B", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(2.0, 4, "prefill_start", request_id="r1", instance="B", memory={"B": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(3.0, 5, "request_finish", request_id="r1", instance="B", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(), events, allow_incomplete=True)
        self.assertIn("OWNER_MISMATCH", codes)
        self.assertIn("EVENT_ON_FINISHED_REQUEST", codes)
        self.assertIn("DUPLICATE_FINISH", codes)

    def test_reserve_not_released_on_cancel(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.5, 4, "migration_cancel", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reason="oom", memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(2.0, 5, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(), events)
        self.assertIn("RESERVE_NOT_RELEASED_ON_CANCEL", codes)
        self.assertIn("NON_ZERO_MEMORY_AT_END", codes)

    def test_non_atomic_migration_complete_and_pause_mismatch(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.4, 4, "migration_pause_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B"),
            Event(1.5, 5, "migration_complete", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", pause_duration_s=0.025, memory={"B": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(2.0, 6, "request_finish", request_id="r1", instance="B", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(), events, allow_incomplete=True)
        self.assertIn("NON_ATOMIC_MIGRATION_COMPLETE", codes)
        self.assertIn("PAUSE_DURATION_MISMATCH", codes)

    def test_finish_with_active_migration_and_unfinished_end(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.2, 4, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(1.3, 5, "request_arrive", request_id="r2", instance="A", priority="normal"),
        ]
        codes = _error_codes(_meta(), events)
        self.assertIn("FINISH_WITH_ACTIVE_MIGRATION", codes)
        self.assertIn("UNFINISHED_REQUESTS_AT_END", codes)
        self.assertIn("ACTIVE_MIGRATIONS_AT_END", codes)

    def test_finish_after_preempt_without_resume_is_rejected(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_preempt", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(2.0, 4, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(), events)
        self.assertIn("FINISH_OF_INACTIVE_REQUEST", codes)

    def test_migration_complete_reserve_leak_copy_exceeds_and_cancel_mismatches(self) -> None:
        events_complete = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.4, 4, "migration_pause_start", migration_id="m1", request_id="r1", src_instance="B", dst_instance="A"),
            Event(1.5, 5, "migration_complete", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", copy_duration_s=0.9, pause_duration_s=0.1, memory={"A": {"used_blocks": 0, "reserved_blocks": 0}, "B": {"used_blocks": 4, "reserved_blocks": 4}}),
        ]
        codes = _error_codes(_meta(), events_complete, allow_incomplete=True)
        self.assertIn("MIGRATION_ENDPOINT_MISMATCH", codes)
        self.assertIn("RESERVE_NOT_RELEASED_ON_COMPLETE", codes)
        self.assertIn("COPY_EXCEEDS_TOTAL", codes)

        events_cancel = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.2, 4, "migration_cancel", migration_id="m1", request_id="r2", src_instance="B", dst_instance="A", reason="oom", memory={"B": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        cancel_codes = _error_codes(_meta(), events_cancel, allow_incomplete=True)
        self.assertIn("MIGRATION_REQUEST_MISMATCH", cancel_codes)
        self.assertIn("MIGRATION_ENDPOINT_MISMATCH", cancel_codes)

    def test_kv_update_on_finished_request_and_non_finite_values(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal", slo_s=float("nan")),
            Event(0.0, 2, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(1.0, 3, "request_finish", request_id="r1", instance="A", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(1.5, 4, "kv_update", request_id="r1", instance="B", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
            Event(float("nan"), 5, "kv_update", memory={"A": {"used_blocks": 0, "reserved_blocks": 0}}),
        ]
        codes = _error_codes(_meta(), events, allow_incomplete=True)
        self.assertIn("INVALID_SLO", codes)
        self.assertIn("EVENT_ON_FINISHED_REQUEST", codes)
        self.assertIn("OWNER_MISMATCH", codes)
        self.assertIn("NON_FINITE_TIME", codes)

    def test_warnings_for_undeclared_instance_concurrent_mig_and_src_increase(self) -> None:
        events = [
            Event(0.0, 1, "request_arrive", request_id="r1", instance="A", priority="normal"),
            Event(0.0, 2, "request_arrive", request_id="r2", instance="A", priority="normal"),
            Event(0.0, 3, "prefill_start", request_id="r1", instance="A", memory={"A": {"used_blocks": 4, "reserved_blocks": 0}}),
            Event(0.0, 4, "prefill_start", request_id="r2", instance="A", memory={"A": {"used_blocks": 8, "reserved_blocks": 0}}),
            Event(1.0, 5, "migration_start", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", reserved_blocks=4, memory={"B": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.1, 6, "migration_start", migration_id="m2", request_id="r2", src_instance="A", dst_instance="C", reserved_blocks=4, memory={"C": {"used_blocks": 0, "reserved_blocks": 4}}),
            Event(1.5, 7, "migration_complete", migration_id="m1", request_id="r1", src_instance="A", dst_instance="B", memory={"A": {"used_blocks": 10, "reserved_blocks": 0}, "B": {"used_blocks": 4, "reserved_blocks": 0}}),
        ]
        rep = validate_event_log(_meta(), events, allow_incomplete=True)
        warn_codes = {w.code for w in rep.warnings}
        self.assertIn("CONCURRENT_INSTANCE_MIGRATION", warn_codes)
        self.assertIn("UNDECLARED_INSTANCE", warn_codes)
        self.assertIn("UNEXPECTED_SRC_MEMORY_INCREASE", warn_codes)


if __name__ == "__main__":
    unittest.main()
