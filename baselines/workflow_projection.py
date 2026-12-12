"""Compact, auditable workflow projection of an IntelliRouter execution trace.

Requires the evolving graph from Stage 3C.2, with exact `invokes_tool`
and `result_in_context` links. No third-party packages.

This is an offline projection of the recorded graph. It must not be used
as a live pre-routing state until time-scoped snapshots are implemented.
"""

from collections import Counter, defaultdict, deque


def build_workflow_graph(execution_graph):
    """Reduce chain/tool/inference spans to meaningful workflow nodes and links.

    Semantics:
      invokes_tool: exact tool_call_id matching
      result_in_context: tool result present in later model input
      within_delegation: inference nested inside delegation tool
      next_user_round: supervisor continuation across consecutive root runs

    `within_delegation` is structural; `result_in_context` denotes presence
    in model input, not proven semantic reliance.
    """
    raw = execution_graph.nodes
    source_edges = execution_graph.edges

    nodes = {
        rid: dict(node)
        for rid, node in raw.items()
        if node.get("kind") in {"llm_inference", "tool"}
    }
    edges = []
    existing = set()

    def add(source, target, relation, tool_call_id=None):
        if source not in nodes or target not in nodes:
            return
        key = (source, target, relation)
        if key in existing:
            return
        existing.add(key)
        link = {"source": source, "target": target, "relation": relation}
        if tool_call_id:
            link["tool_call_id"] = tool_call_id
        edges.append(link)

    # Preserve directly validated correlations; no timestamp/name heuristics.
    for e in source_edges:
        if e.get("relation") in {"invokes_tool", "result_in_context"}:
            add(e["source"], e["target"], e["relation"], e.get("tool_call_id"))

    def ancestors(rid):
        current = raw[rid].get("parent_run_id")
        visited = set()
        while current is not None and current in raw:
            if current in visited:
                raise ValueError("Cycle in raw execution parent hierarchy")
            visited.add(current)
            yield raw[current]
            current = raw[current].get("parent_run_id")

    # Every inference belongs to its nearest enclosing delegation, if any.
    # This is membership/nesting, NOT a claim that the delegation result
    # was already available to the inference.
    roots_by_inference = defaultdict(list)
    for rid, node in nodes.items():
        if node["kind"] != "llm_inference":
            continue
        chain = list(ancestors(rid))
        delegation = next(
            (a for a in chain if a.get("kind") == "tool" and
             a.get("tool_type") == "delegation"),
            None,
        )
        if delegation:
            add(delegation["run_id"], rid, "within_delegation")
        elif chain:
            root = chain[-1]
            if root.get("parent_run_id") is None:
                roots_by_inference[root["run_id"]].append(node)

    # Preserve multi-turn order with an edge between the supervisor's
    # last inference of the previous root round and first of the next.
    # This edge indicates conversation continuation, not proof of reliance.
    for e in source_edges:
        if e.get("relation") != "next_user_round":
            continue
        earlier = roots_by_inference.get(e["source"], [])
        later = roots_by_inference.get(e["target"], [])
        if earlier and later:
            last = max(earlier, key=lambda x: (x.get("started_at", ""), x["run_id"]))
            first = min(later, key=lambda x: (x.get("started_at", ""), x["run_id"]))
            add(last["run_id"], first["run_id"], "next_user_round")

    # Validate that the projected dependency representation is a DAG.
    incoming = Counter({rid: 0 for rid in nodes})
    outgoing = defaultdict(list)
    for e in edges:
        incoming[e["target"]] += 1
        outgoing[e["source"]].append(e["target"])

    ready = deque(rid for rid, degree in incoming.items() if degree == 0)
    visited_count = 0
    while ready:
        rid = ready.popleft()
        visited_count += 1
        for child in outgoing[rid]:
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)

    if visited_count != len(nodes):
        raise ValueError("Cycle found in projected workflow graph")

    summary = {
        "nodes": len(nodes),
        "edges": len(edges),
        "node_types": dict(Counter(n["kind"] for n in nodes.values())),
        "edge_types": dict(Counter(e["relation"] for e in edges)),
        "acyclic": True,
    }
    return {
        "task_id": execution_graph.task_id,
        "nodes": list(nodes.values()),
        "edges": edges,
        "summary": summary,
    }
