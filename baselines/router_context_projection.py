"""Portable, small display/index projection from a RouterDecisionContext."""
from __future__ import annotations

def current_task_from_context(ctx: dict, *, step_type: str) -> dict:
    """Small display/index projection; does not claim semantic task prediction."""
    work = ctx['work_item']
    trigger = ctx['trigger']
    state = ctx['graph_state']
    inputs = ctx.get('context') or {}
    return {
        'step_type': step_type,  # Observed callback EVENT, not a task classifier.
        'agent_id': work['agent_id'],
        'trigger': trigger['type'],
        'trigger_evidence': trigger['evidence'],
        'intent_hint': (work.get('inference_purpose') or {}).get('kind', 'unknown'),
        'objective': work.get('objective'),
        'objective_source': work.get('objective_source', 'unknown'),
        'delegation_depth': state.get('delegation_depth'),
        'newly_visible_tool_results': state.get('newly_visible_tool_results_in_scope'),
        'retained_tool_results': state.get('retained_tool_results_in_scope'),
        'input_trace_ref': inputs.get('input_trace_ref'),
    }
