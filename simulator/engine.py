"""CPU execution model. Routing and migration decisions come from a policy."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import heapq
from itertools import count
import math

from metrics import Event, EventLogger
from scripts.a10_profile import step_time_ms
from workloads.trace import TraceRequest, validate_trace

NS_PER_SECOND = 1_000_000_000
BLOCK_TOKENS = 16
BLOCK_BYTES = 8 * 1024**2
BATCH_LIMIT = 16
PREFILL_BUDGET = 2048
MIGRATION_INTERVAL = NS_PER_SECOND // 10


def blocks(tokens):
    return (tokens + BLOCK_TOKENS - 1) // BLOCK_TOKENS


@dataclass(frozen=True)
class RequestState:
    id: str
    arrival_time_s: float
    input_tokens: int
    priority: str
    context_tokens: int
    required_blocks: int
    allocated_blocks: int
    phase: str
    can_migrate: bool


@dataclass(frozen=True)
class NodeState:
    id: str
    capacity: int
    used: int
    reserved: int
    active: tuple[RequestState, ...]
    queue: tuple[RequestState, ...]
    migration_pending: bool


@dataclass(frozen=True)
class MigrationDecision:
    request_id: str
    source: str
    destination: str


@dataclass
class _Request:
    trace: TraceRequest
    computed: int = 0
    generated: int = 0
    allocated: int = 0
    started: bool = False
    tokens_at_migration: int = 0

    @property
    def queue_key(self):
        return self.trace.priority != "high", self.trace.arrival_time_s, self.trace.request_id

    @property
    def prefill_target(self):
        return self.trace.input_tokens + max(self.generated - 1, 0)

    @property
    def required_blocks(self):
        return blocks(self.trace.input_tokens + self.generated)

    @property
    def needs_prefill(self):
        return self.computed < self.prefill_target

    @property
    def can_migrate(self):
        return not self.needs_prefill and self.generated > self.tokens_at_migration

    def snapshot(self, phase):
        return RequestState(
            self.trace.request_id, self.trace.arrival_time_s, self.trace.input_tokens,
            self.trace.priority, self.computed, self.required_blocks, self.allocated,
            phase, phase == "decode" and self.can_migrate,
        )


@dataclass
class _Node:
    id: str
    capacity: int
    queue: list[_Request] = field(default_factory=list)
    active: list[_Request] = field(default_factory=list)
    busy: bool = False
    next_phase: str = "decode"
    blocked_head: str | None = None
    reserved: int = 0

    @property
    def used(self):
        return sum(request.allocated for request in self.active)

    @property
    def free(self):
        return self.capacity - self.used - self.reserved


@dataclass
class _Transfer:
    id: str
    request: _Request
    source: _Node
    destination: _Node
    stage: str = "planned"
    copied: int = 0
    started: int = 0
    copy_done: int = 0
    paused: int = 0
    final_blocks: int = 0


class Simulator:
    """One run on named nodes, using policy callbacks that receive read-only state."""

    def __init__(
        self,
        capacities: Mapping[str, int],
        choose_node: Callable[[float, tuple[NodeState, ...], RequestState], str],
        choose_migrations: Callable[[float, tuple[NodeState, ...]], Iterable[MigrationDecision]] | None = None,
        *,
        migration_cost: float = 1,
        mixed_step_factor: float = 1,
    ):
        if not capacities or any(
            not isinstance(name, str) or not name or type(value) is not int or value < 1
            for name, value in capacities.items()
        ):
            raise ValueError("Expected named nodes with positive KV capacities")
        if len(set(capacities.values())) != 1:
            raise ValueError("All nodes must have the same KV capacity")
        if not math.isfinite(migration_cost) or migration_cost < 0:
            raise ValueError("migration_cost must be finite and nonnegative")
        if not math.isfinite(mixed_step_factor) or mixed_step_factor < 0.01:
            raise ValueError("mixed_step_factor must be finite and >= 0.01")
        self.nodes = {name: _Node(name, value) for name, value in capacities.items()}
        self.choose_node = choose_node
        self.choose_migrations = choose_migrations
        self.migration_cost = migration_cost
        self.mixed_step_factor = mixed_step_factor
        self.now = 0
        self.pending = []
        self.sequence = count()
        self.migration_ids = count(1)
        self.arrivals = 0
        self.finished = 0
        self.transfers = {}
        self.log = EventLogger()
        self.started = False

    @property
    def time(self):
        return self.now / NS_PER_SECOND

    def memory(self):
        return {node.id: (node.used, node.reserved) for node in self.nodes.values()}

    def snapshot(self):
        busy = {node.id for move in self.transfers.values() for node in (move.source, move.destination)}
        nodes = []
        for node in self.nodes.values():
            active = []
            for request in node.active:
                migration = self.transfers.get(request.trace.request_id)
                if migration is not None and migration.stage == "paused":
                    phase = "paused"
                else:
                    phase = "prefill" if request.needs_prefill else "decode"
                active.append(request.snapshot(phase))
            nodes.append(NodeState(
                node.id, node.capacity, node.used, node.reserved, tuple(active),
                tuple(request.snapshot("queued") for request in node.queue), node.id in busy,
            ))
        return tuple(nodes)

    def schedule(self, when, event_type, payload=None):
        heapq.heappush(self.pending, (when, next(self.sequence), event_type, payload))

    def enqueue(self, node, request):
        node.queue.append(request)
        node.queue.sort(key=lambda r: r.queue_key)

    def admit(self, node):
        slots = BATCH_LIMIT - len(node.active) - (self.incoming(node) is not None)
        committed = sum(r.required_blocks if r.needs_prefill else r.allocated for r in node.active)
        available = node.capacity - node.reserved - committed
        while node.queue and slots > 0:
            head = node.queue[0]
            required = head.required_blocks
            if available < required:
                if node.blocked_head != head.trace.request_id:
                    self.log.kv_update(
                        time=self.time, instance=node.id, request_id=head.trace.request_id,
                        memory=self.memory(), extra={
                            "kind": "queue_blocked_memory", "required_blocks": required,
                            "available_blocks": max(available, 0),
                        },
                    )
                    node.blocked_head = head.trace.request_id
                break
            node.active.append(node.queue.pop(0))
            node.blocked_head = None
            available -= required
            slots -= 1

    def incoming(self, node):
        return next((m for m in self.transfers.values() if m.destination is node), None)

    def next_step(self, node):
        active = [
            r for r in node.active
            if r.trace.request_id not in self.transfers
            or self.transfers[r.trace.request_id].stage != "paused"
        ]
        prefill = [r for r in active if r.needs_prefill]
        decode = [r for r in active if not r.needs_prefill]
        if prefill and (not decode or node.next_phase == "prefill"):
            budget = PREFILL_BUDGET // len(prefill)
            return "prefill", [
                (r, min(budget, r.prefill_target - r.computed)) for r in prefill
            ]
        return "decode", [(r, 1) for r in decode]

    def run_step(self, node):
        phase, batch = self.next_step(node)
        if node.queue and (phase == "prefill" or node.next_phase == "prefill" or not batch):
            self.admit(node)
            phase, batch = self.next_step(node)
        while sum(blocks(r.computed + n) - r.allocated for r, n in batch) > node.free:
            unstarted = max(
                (r for r, _ in batch if not r.allocated),
                key=lambda r: r.queue_key,
                default=None,
            )
            incoming = self.incoming(node)
            if unstarted is not None:
                # The active batch can outgrow a previous admission.
                node.active.remove(unstarted)
                self.enqueue(node, unstarted)
            elif incoming is not None:
                self.cancel(incoming, "destination_growth")
            else:
                victim = max((r for r in node.active if r.allocated), key=lambda r: r.queue_key)
                if victim.trace.request_id in self.transfers:
                    self.cancel(self.transfers[victim.trace.request_id], "source_preempted")
                node.active.remove(victim)
                victim.computed = victim.allocated = 0
                self.enqueue(node, victim)
                self.log.request_preempt(
                    time=self.time, instance=node.id, request_id=victim.trace.request_id,
                    memory=self.memory(), extra={"generated_tokens": victim.generated},
                )
            phase, batch = self.next_step(node)
        if not batch:
            return

        length = sum(n for _, n in batch)
        attention = sum(n * r.computed + n * (n + 1) // 2 for r, n in batch)
        mixed = len({r.trace.input_tokens for r, _ in batch}) > 1
        duration = round(step_time_ms(phase, length, attention)
                         * (self.mixed_step_factor if mixed else 1) * 1_000_000)
        for request, tokens in batch:
            request.allocated = blocks(request.computed + tokens)
        for request, _ in batch:
            if request.computed == 0:
                self.log.prefill_start(
                    time=self.time, instance=node.id, request_id=request.trace.request_id,
                    memory=self.memory(), extra={"resume": request.started},
                )
                request.started = True
        node.busy = True
        node.next_phase = "decode" if phase == "prefill" else "prefill"
        self.log.kv_update(
            time=self.time, instance=node.id, memory=self.memory(), extra={
                "kind": "step_start", "phase": phase, "mixed": mixed,
                "duration_s": duration / NS_PER_SECOND,
                "batch": [
                    {"request_id": r.trace.request_id, "context_before": r.computed, "tokens": n}
                    for r, n in batch
                ],
            },
        )
        self.schedule(self.now + duration, "step_done", (node, phase, batch))

    def finish_step(self, node, phase, batch):
        node.busy = False
        for request, tokens in batch:
            request.computed += tokens
            if phase == "decode" or (request.generated == 0 and not request.needs_prefill):
                request.generated += 1
            if request.generated == request.trace.output_tokens:
                request_id = request.trace.request_id
                if request_id in self.transfers:
                    self.cancel(self.transfers[request_id], "source_finished")
                node.active.remove(request)
                self.finished += 1
                self.log.request_finish(
                    time=self.time, instance=node.id, request_id=request_id,
                    memory=self.memory(), extra={"generated_tokens": request.generated},
                )

    @staticmethod
    def feasible(destination, request):
        return request.can_migrate and destination.free >= request.allocated and len(destination.active) < BATCH_LIMIT

    def plan_migrations(self):
        busy = {node.id for m in self.transfers.values() for node in (m.source, m.destination)}
        for decision in self.choose_migrations(self.time, self.snapshot()):
            if (decision.source == decision.destination
                    or decision.source in busy or decision.destination in busy):
                continue
            source = self.nodes.get(decision.source)
            destination = self.nodes.get(decision.destination)
            if source is None or destination is None:
                continue
            request = next((r for r in source.active if r.trace.request_id == decision.request_id), None)
            if request is not None and self.feasible(destination, request):
                migration = _Transfer(str(next(self.migration_ids)), request, source, destination)
                self.transfers[decision.request_id] = migration
                busy.update((source.id, destination.id))

    def transfer_time(self, block_count):
        return round(NS_PER_SECOND * self.migration_cost * block_count * BLOCK_BYTES / 2.5e9)

    def migration_fields(self, migration):
        return {
            "time": self.time, "migration_id": migration.id,
            "request_id": migration.request.trace.request_id,
            "src_instance": migration.source.id, "dst_instance": migration.destination.id,
            "memory": self.memory(),
        }

    def advance_transfers(self):
        for migration in list(self.transfers.values()):
            request = migration.request
            source, destination = migration.source, migration.destination
            if source.busy:
                continue
            if migration.stage == "planned":
                if not self.feasible(destination, request):
                    self.cancel(migration, "conditions_changed")
                    continue
                migration.started = self.now
                migration.copied = request.computed // BLOCK_TOKENS
                destination.reserved = migration.copied
                migration.stage = "copying"
                self.log.migration_start(
                    **self.migration_fields(migration), reserved_blocks=migration.copied,
                )
                self.schedule(self.now + self.transfer_time(migration.copied), "copy_done", migration)
            elif migration.stage == "ready":
                remaining = request.allocated - migration.copied
                if remaining > destination.free:
                    self.cancel(migration, "destination_tail")
                    continue
                destination.reserved += remaining
                migration.final_blocks = remaining
                migration.paused = self.now
                migration.stage = "paused"
                self.log.migration_pause_start(
                    **self.migration_fields(migration), delta_reserved_blocks=remaining,
                    precopy_duration_s=(migration.copy_done - migration.started) / NS_PER_SECOND,
                )
                pause = max(round(25_000_000 * self.migration_cost), self.transfer_time(remaining))
                self.schedule(self.now + pause, "migration_commit", migration)

    def cancel(self, migration, reason):
        del self.transfers[migration.request.trace.request_id]
        migration.destination.reserved = 0
        if migration.stage != "planned":
            self.log.migration_cancel(**self.migration_fields(migration), reason=reason)
        self.schedule(self.now, "wake")

    def commit(self, migration):
        request = migration.request
        source, destination = migration.source, migration.destination
        assert request in source.active and destination.reserved == request.allocated
        source.active.remove(request)
        destination.active.append(request)
        request.tokens_at_migration = request.generated
        destination.reserved = 0
        del self.transfers[request.trace.request_id]
        precopy = migration.copy_done - migration.started
        final_copy = self.transfer_time(migration.final_blocks)
        pause = self.now - migration.paused
        self.log.migration_complete(
            **self.migration_fields(migration), copied_blocks=request.allocated,
            precopy_duration_s=precopy / NS_PER_SECOND,
            final_copy_duration_s=final_copy / NS_PER_SECOND,
            copy_duration_s=(precopy + final_copy) / NS_PER_SECOND,
            pause_duration_s=pause / NS_PER_SECOND, extra={
                "boundary_wait_s": (migration.paused - migration.copy_done) / NS_PER_SECOND,
            },
        )

    def run(self, trace: Sequence[TraceRequest]) -> list[Event]:
        if self.started:
            raise ValueError("Use a new Simulator per trace")
        if any(type(r.input_tokens) is not int or type(r.output_tokens) is not int for r in trace):
            raise ValueError("Request lengths must be integer token counts")
        errors = validate_trace(trace, max_model_len=PREFILL_BUDGET)
        if errors or not trace:
            raise ValueError(errors[0] if errors else "A trace needs at least one request")
        self.started = True
        for row in sorted(trace, key=lambda r: (r.arrival_time_s, r.request_id)):
            self.schedule(max(0, round(row.arrival_time_s * NS_PER_SECOND)), "arrival", _Request(row))
        if self.choose_migrations is not None:
            self.schedule(0, "tick")

        while self.pending and self.finished < len(trace):
            self.now = self.pending[0][0]
            check_migrations = False
            while self.pending and self.pending[0][0] == self.now:
                _, _, kind, payload = heapq.heappop(self.pending)
                if kind == "arrival":
                    row = payload.trace
                    name = self.choose_node(self.time, self.snapshot(), payload.snapshot("queued"))
                    if name not in self.nodes:
                        raise ValueError(f"{row.request_id}: policy returned unknown node {name!r}")
                    node = self.nodes[name]
                    if blocks(row.input_tokens + row.output_tokens - 1) > node.capacity:
                        raise ValueError(f"{row.request_id}: context exceeds the capacity of {node.id}")
                    self.arrivals += 1
                    self.enqueue(node, payload)
                    self.log.request_arrive(
                        time=self.time, request_id=row.request_id, instance=node.id,
                        priority=row.priority, slo_s=row.slo_s, input_tokens=row.input_tokens,
                        output_tokens=row.output_tokens, memory=self.memory(),
                    )
                elif kind == "step_done":
                    self.finish_step(*payload)
                elif kind == "tick":
                    check_migrations = True
                    following = self.now + MIGRATION_INTERVAL
                    if self.finished == self.arrivals and self.pending:
                        arrival = self.pending[0][0]
                        following = max(following, -(-arrival // MIGRATION_INTERVAL) * MIGRATION_INTERVAL)
                    self.schedule(following, "tick")
                elif kind == "wake":
                    continue
                elif self.transfers.get(payload.request.trace.request_id) is payload:
                    if kind == "copy_done":
                        payload.stage = "ready"
                        payload.copy_done = self.now
                    else:
                        self.commit(payload)
            if check_migrations and self.arrivals > self.finished:
                self.plan_migrations()
            self.advance_transfers()
            if self.pending and self.pending[0][0] == self.now:
                continue
            for node in self.nodes.values():
                if not node.busy:
                    self.run_step(node)
            self.check_state()
            if (
                self.finished < self.arrivals and not self.transfers
                and all(not node.busy for node in self.nodes.values())
                and (not self.pending or self.pending[0][0] != self.now)
            ):
                raise ValueError("Queued requests cannot make progress")
        assert self.finished == len(trace)
        assert not self.transfers
        assert all(not n.queue and not n.active and not n.reserved for n in self.nodes.values())
        self.log.run_end(time=self.time)
        return self.log.events

    def check_state(self):
        owners = set()
        for node in self.nodes.values():
            incoming = self.incoming(node)
            assert node.free >= 0 and node.reserved >= 0
            assert len(node.active) + (incoming is not None) <= BATCH_LIMIT
            assert incoming or node.reserved == 0
            for request in node.queue + node.active:
                assert request.trace.request_id not in owners
                owners.add(request.trace.request_id)
        assert len(owners) == self.arrivals - self.finished
