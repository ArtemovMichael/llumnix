from dataclasses import replace
import unittest

from simulator.llumnix_policy import choose_migrations, choose_node, freeness
from simulator.engine import MigrationDecision, NodeState, RequestState, blocks


def running(request_id, tokens, priority="normal"):
    used = blocks(tokens)
    return RequestState(request_id, 0, tokens, priority, tokens, used, used, "decode", True)


class LlumnixReferenceTest(unittest.TestCase):
    def test_dispatch_prefers_more_freeness_per_running_request(self):
        a = NodeState("A", 100, 40, 0, tuple(running(f"a{i}", 160) for i in range(4)), (), False)
        b = NodeState("B", 100, 50, 0, (running("b1", 800),), (), False)
        arrival = RequestState("new", 1, 16, "normal", 0, 1, 0, "queued", False)
        self.assertEqual((freeness(a), freeness(b)), (15, 50))
        self.assertEqual(choose_node(1, (a, b), arrival), "B")
        self.assertEqual(choose_migrations(1, (a, b)), [])

    def test_dispatch_uses_configured_priority_headroom(self):
        a = NodeState("A", 20, 1, 0, (running("h1", 16, "high"),), (), False)
        b = NodeState("B", 20, 10, 0, (running("b1", 160),), (), False)
        arrival = RequestState("new", 1, 16, "normal", 0, 1, 0, "queued", False)
        self.assertEqual(choose_node(1, (a, b), arrival), "B")
        self.assertEqual(choose_node(1, (a, b), arrival, priority_headroom=8), "A")

    def test_queue_pressure_and_tie_by_id(self):
        queued = RequestState("waiting", 1, 208, "normal", 0, 13, 0, "queued", False)
        a = NodeState("A", 20, 8, 0, (running("a2", 64), running("a1", 64)), (queued,), False)
        b = NodeState("B", 20, 10, 0, (running("b1", 160),), (), False)
        self.assertEqual((freeness(a), freeness(b)), (-0.5, 10))
        self.assertEqual(choose_migrations(1, (b, a)), [MigrationDecision("a1", "A", "B")])

    def test_high_priority_headroom_and_candidate_order(self):
        active = (running("h1", 48, "high"), running("h2", 48, "high"), running("n1", 112))
        a = NodeState("A", 20, 13, 0, active, (), False)
        b = NodeState("B", 20, 6, 0, (running("b1", 96),), (), False)
        self.assertAlmostEqual(freeness(a, priority_headroom=8), -1 / 3)
        self.assertEqual(freeness(b, priority_headroom=8), 14)
        decisions = choose_migrations(1, (a, b), priority_headroom=8)
        self.assertEqual(decisions, [MigrationDecision("n1", "A", "B")])

    def test_migration_accounts_for_blocks_allocated_for_current_step(self):
        normal = replace(running("n1", 48), allocated_blocks=4)
        high = running("h1", 16, "high")
        a = NodeState("A", 20, 5, 0, (normal, high), (), False)
        b = NodeState("B", 20, 17, 0, (running("b1", 272),), (), False)

        decisions = choose_migrations(1, (a, b), priority_headroom=16)
        self.assertEqual(decisions, [MigrationDecision("h1", "A", "B")])
