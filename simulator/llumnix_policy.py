"""Llumnix scheduling decisions."""

from .engine import BATCH_LIMIT, MigrationDecision, NodeState, RequestState


PRIORITY_HEADROOM = 675


def freeness(node: NodeState, priority_headroom: int = PRIORITY_HEADROOM) -> float:
    demand = node.queue[0].required_blocks if node.queue else 0
    headroom = priority_headroom if any(req.priority == "high" for req in node.active) else 0
    virtual_load = node.used + node.reserved + demand + headroom
    return (node.capacity - virtual_load) / max(len(node.active), 1)


def choose_node(
    _time: float, nodes: tuple[NodeState, ...], _request: RequestState, *, priority_headroom: int = PRIORITY_HEADROOM
) -> str:
    by_id = sorted(nodes, key=lambda node: node.id)
    return max(by_id, key=lambda node: freeness(node, priority_headroom)).id


def choose_migrations(
    _time: float, nodes: tuple[NodeState, ...], *, priority_headroom: int = PRIORITY_HEADROOM
) -> list[MigrationDecision]:
    by_id = sorted(nodes, key=lambda node: node.id)
    scores = [(freeness(node, priority_headroom), node) for node in by_id if not node.migration_pending]
    sources = [(score, node) for score, node in scores if score < 0]
    destinations = [(score, node) for score, node in scores if score > 2 and len(node.active) < BATCH_LIMIT]

    sources.sort(key=lambda item: item[0])
    destinations.sort(key=lambda item: item[0], reverse=True)

    decisions = []
    for _, source in sources:
        candidates = [req for req in source.active if req.can_migrate]
        candidates.sort(key=lambda req: (req.priority == "high", req.context_tokens, req.id))
        for index, (_, destination) in enumerate(destinations):
            free = destination.capacity - destination.used - destination.reserved
            request = next((req for req in candidates if req.allocated_blocks <= free), None)
            if request is not None:
                decisions.append(MigrationDecision(request.id, source.id, destination.id))
                destinations.pop(index)
                break
    return decisions
