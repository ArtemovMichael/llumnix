from pathlib import Path
import tempfile
import unittest

from metrics import RunMeta, compute_metrics, load_event_log, validate_event_log, write_event_log
from simulator.engine import MigrationDecision, Simulator
from workloads.trace import TraceRequest


def steps(events, phase=None):
    return [
        e for e in events if e.extra.get("kind") == "step_start"
        and (phase is None or e.extra["phase"] == phase)
    ]


def migrate_at_first_tick(time, nodes):
    if time == 0.1:
        return [MigrationDecision("source", "A", "B")]
    return []


class SimulatorTest(unittest.TestCase):
    def assert_valid(self, events, capacity):
        report = validate_event_log(None, events, instance_capacities=capacity)
        self.assertEqual(report.errors, [])
        self.assertTrue(compute_metrics(None, events)["completed"])

    def test_policy_snapshot_and_shared_journal(self):
        capacities = {"A": 96, "B": 96}
        decisions = []

        def dispatch(time, nodes, request):
            decisions.append((time, nodes, request))
            return "A" if request.id == "a" else "B"

        trace = [TraceRequest("a", 0, 128, 3), TraceRequest("b", 0, 1024, 3)]
        events = Simulator(capacities, dispatch).run(trace)
        self.assertEqual([d[2].id for d in decisions], ["a", "b"])
        self.assertEqual([r.id for r in decisions[1][1][0].queue], ["a"])
        self.assertEqual(decisions[0][2].required_blocks, 8)
        self.assertFalse(hasattr(decisions[0][2], "output_tokens"))
        self.assertEqual([e.time for e in steps(events, "prefill")], [0, 0])
        meta = RunMeta("engine-test", "fixed", False, {
            name: {"capacity_blocks": blocks} for name, blocks in capacities.items()
        })
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "events.jsonl"
            write_event_log(path, meta, events)
            saved_meta, saved_events = load_event_log(path)
        self.assertEqual(saved_meta, meta)
        self.assertEqual(saved_events, events)
        self.assert_valid(saved_events, capacities)

    def test_mixed_step_factor_uses_only_batches_with_different_input_lengths(self):
        def run(factor, lengths):
            trace = [TraceRequest(str(i), 0, length, 5) for i, length in enumerate(lengths)]
            events = Simulator({"A": 96}, lambda *_: "A", mixed_step_factor=factor).run(trace)
            self.assert_valid(events, {"A": 96})
            return steps(events)

        base = run(1, (128, 1024))
        slower = run(1.2, (128, 1024))
        self.assertEqual([e.extra["phase"] for e in base], ["prefill"] + ["decode"] * 4)
        for before, after in zip(base, slower):
            self.assertTrue(before.extra["mixed"])
            self.assertEqual(before.extra["batch"], after.extra["batch"])
            self.assertAlmostEqual(after.extra["duration_s"], 1.2 * before.extra["duration_s"])
        same = run(1, (128, 128))
        self.assertEqual(same, run(1.2, (128, 128)))
        self.assertFalse(any(e.extra["mixed"] for e in same))

    def test_background_copy_pause_and_atomic_handoff(self):
        capacities = {"A": 20, "B": 20}
        trace = [TraceRequest("source", 0, 128, 20)]
        events = Simulator(capacities, lambda *_: "A", migrate_at_first_tick).run(trace)
        start, = (e for e in events if e.event_type == "migration_start")
        pause, = (e for e in events if e.event_type == "migration_pause_start")
        done, = (e for e in events if e.event_type == "migration_complete")
        self.assertEqual(start.reserved_blocks, 8)
        self.assertEqual(done.copied_blocks, 9)
        self.assertAlmostEqual(done.precopy_duration_s, 8 * 8 * 1024**2 / 2.5e9, places=8)
        self.assertAlmostEqual(done.pause_duration_s, 0.025)
        self.assertEqual(done.memory, {
            "A": {"used_blocks": 0, "reserved_blocks": 0},
            "B": {"used_blocks": 9, "reserved_blocks": 0},
        })
        self.assertTrue(any(start.time <= e.time < pause.time for e in steps(events, "decode")))
        self.assertFalse(any(pause.time <= e.time < done.time for e in steps(events, "decode")))
        self.assertTrue(any(e.time == done.time and e.instance == "B" for e in steps(events, "decode")))
        self.assert_valid(events, capacities)

    def test_source_can_finish_during_copy_and_releases_reservation(self):
        capacities = {"A": 20, "B": 20}
        trace = [TraceRequest("source", 0, 128, 6)]
        events = Simulator(
            capacities, lambda *_: "A", migrate_at_first_tick, migration_cost=100,
        ).run(trace)
        cancel, = (e for e in events if e.event_type == "migration_cancel")
        self.assertEqual(cancel.reason, "source_finished")
        self.assertEqual(cancel.memory["B"], {"used_blocks": 0, "reserved_blocks": 0})
        self.assert_valid(events, capacities)

    def test_queued_prefill_does_not_evict_active_decode(self):
        trace = [TraceRequest("old", 0, 16, 3), TraceRequest("new", 0.001, 16, 1, "high")]
        events = Simulator({"A": 2}, lambda *_: "A").run(trace)
        old_done = next(e for e in events if e.event_type == "request_finish" and e.request_id == "old")
        new_start = next(e for e in events if e.event_type == "prefill_start" and e.request_id == "new")
        self.assertEqual(old_done.time, new_start.time)
        self.assertFalse(any(e.event_type == "request_preempt" for e in events))
        self.assert_valid(events, {"A": 2})

    def test_preempted_request_keeps_generated_tokens(self):
        trace = [TraceRequest("older", 0, 16, 18), TraceRequest("newer", 0.001, 16, 18)]
        events = Simulator({"A": 3}, lambda *_: "A").run(trace)
        self.assertTrue(any(e.event_type == "request_preempt" for e in events))
        self.assertTrue(any(e.event_type == "prefill_start" and e.extra["resume"] for e in events))
        self.assertEqual(
            {e.request_id: e.extra["generated_tokens"] for e in events if e.event_type == "request_finish"},
            {"older": 18, "newer": 18},
        )
        self.assert_valid(events, {"A": 3})

    def test_preempted_request_waits_for_room_to_resume_decode(self):
        trace = [TraceRequest("a", 0, 16, 8), TraceRequest("b", 0, 16, 8)]
        events = Simulator({"A": 3}, lambda *_: "A").run(trace)
        preempted, = [e for e in events if e.event_type == "request_preempt"]
        self.assertEqual(preempted.request_id, "b")
        self.assertEqual(preempted.extra["generated_tokens"], 1)
        a_done = next(e for e in events if e.event_type == "request_finish" and e.request_id == "a")
        b_resume = next(e for e in events if e.event_type == "prefill_start" and e.extra["resume"])
        self.assertLess(a_done.seq, b_resume.seq)
        self.assert_valid(events, {"A": 3})

    def test_decode_does_not_admit_normal_request_ahead_of_preempted_high(self):
        trace = [TraceRequest("r1", 0, 48, 16, "high"), TraceRequest("r4", 0, 64, 16, "high"),
                 TraceRequest("r2", 0.001, 16, 3)]
        events = Simulator({"A": 8}, lambda *_: "A").run(trace)
        preempted = next(e for e in events if e.event_type == "request_preempt")
        self.assertEqual(preempted.request_id, "r4")
        resumed = next(e for e in events if e.event_type == "prefill_start" and e.extra["resume"])
        self.assertEqual(resumed.request_id, "r4")
        normal_start = next(e for e in events if e.event_type == "prefill_start" and e.request_id == "r2")
        self.assertLess(resumed.seq, normal_start.seq)
        self.assert_valid(events, {"A": 8})

    def test_same_request_cannot_move_again_before_decode_progress(self):
        def return_to_other_node(time, nodes):
            for node in nodes:
                if node.active:
                    yield MigrationDecision("small", node.id, "B" if node.id == "A" else "A")

        capacities = {"A": 78, "B": 78}
        trace = [TraceRequest("small", 0.085247036, 8, 2, "high")]
        events = Simulator(
            capacities, lambda *_: "A", return_to_other_node, migration_cost=4,
        ).run(trace)
        done, = (e for e in events if e.event_type == "migration_complete")
        self.assertEqual(done.time, 0.2)
        finish, = (e for e in events if e.event_type == "request_finish")
        self.assertEqual(finish.instance, "B")
        self.assert_valid(events, capacities)

    def test_cancelling_a_paused_migration_wakes_idle_source(self):
        for source, destination in (("A", "B"), ("B", "A")):
            with self.subTest(source=source):
                def move(time, nodes):
                    return [MigrationDecision("source", source, destination)] if time == 0.1 else []

                trace = [TraceRequest("source", 0, 128, 20), TraceRequest("receiver", 0.1, 176, 20)]
                capacities = {"A": 20, "B": 20}
                events = Simulator(
                    capacities, lambda t, nodes, r: source if r.id == "source" else destination, move,
                ).run(trace)
                cancel, = (e for e in events if e.event_type == "migration_cancel")
                self.assertEqual(cancel.reason, "destination_growth")
                resumed = next(e for e in steps(events, "decode") if e.seq > cancel.seq and e.instance == source)
                self.assertEqual(resumed.time, cancel.time)
                self.assert_valid(events, capacities)

    def test_zero_cost_handoff(self):
        capacities = {"A": 20, "B": 20}
        trace = [TraceRequest("source", 0, 128, 20)]
        events = Simulator(
            capacities, lambda *_: "A", migrate_at_first_tick, migration_cost=0,
        ).run(trace)
        start, = (e for e in events if e.event_type == "migration_start")
        done, = (e for e in events if e.event_type == "migration_complete")
        self.assertEqual(start.time, done.time)
        self.assertEqual(done.copy_duration_s, 0)
        self.assertEqual(done.pause_duration_s, 0)
        self.assert_valid(events, capacities)


if __name__ == "__main__":
    unittest.main()
