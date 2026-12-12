"""Causal, portable routing context from a live LangChain inference callback.

Reuses the established Stage-4 MACS adapter and RouterDecisionContext contract.
This is a MACS-specific adapter, NOT a replacement for the universal contract.
The current inference must already have a *start* event and an llm_input trace;
its output must not exist when this builder runs.
"""
from __future__ import annotations

try:
    from .macs_router_input_adapter import MACSRouterInputAdapter
    from .objective_resolution import resolve_inference_purpose
    from .router_input_contract import validate_router_context
except ImportError:  # Existing baseline modules are also imported top-level by notebooks.
    from macs_router_input_adapter import MACSRouterInputAdapter
    from objective_resolution import resolve_inference_purpose
    from router_input_contract import validate_router_context


class LiveRouterContextBuilder:
    """Build a time-safe decision input *before* a model request is dispatched.

    Uses historical adapter logic on the current, still-running graph. This
    reference implementation reads the append-only input trace on each call;
    use only during debugging until a cached live adapter is implemented.
    """

    def build(self, graph, run_id: str) -> dict:
        run_id = str(run_id)
        with graph._lock:
            node = graph.nodes.get(run_id)
            if not node or node.get('kind') != 'llm_inference':
                raise ValueError(f'{run_id}: expected an llm_inference node')
            if node.get('status') != 'running' or node.get('ended_at'):
                raise ValueError(f'{run_id}: must build context BEFORE inference completion')
            if run_id not in graph.pre_inference:
                raise ValueError(f'{run_id}: missing pre-inference snapshot')
            if not node.get('input_trace_id'):
                raise ValueError(f'{run_id}: missing llm_input trace reference')

        # The existing Stage-4 adapter explicitly filters nodes and dependencies
        # against the pre-inference timestamp and reads only llm_input traces.
        ctx = MACSRouterInputAdapter(
            graph, trace_path=graph.trace_path
        ).extract(run_id)
        if ctx['decision']['inference_id'] != run_id:
            raise ValueError('Decision context inference_id mismatch')
        ctx['decision']['source_mode'] = 'live'

        # One canonical purpose resolver, not a competing notebook heuristic.
        trigger = ctx['trigger']
        ctx['work_item']['inference_purpose'] = resolve_inference_purpose(
            trigger['type'],
            source_ref=trigger.get('source_ref'),
            events=trigger.get('events'),
        )
        validate_router_context(ctx)
        return ctx

