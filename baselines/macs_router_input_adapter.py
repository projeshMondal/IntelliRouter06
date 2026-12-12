"""Stage 4.1 refinement: causal, time-safe MACS -> RouterDecisionContext adapter.

This is an OFFLINE reconstruction, not a live pre-dispatch hook. The adapter
reads ONLY llm_input records and pre-inference snapshots, not the selected
inference's output/model/usage/latency. All inference objectives and triggers
carry source/evidence; absent semantic objectives stay unknown.

Important distinctions:
* A LangChain HumanMessage is a message ROLE, not proof of end-user origin.
* A tool output found in context may be retained history, not a new trigger.
* Multiple new results are represented as separate trigger events; their
  simultaneous/AND-join semantics are not presumed without framework evidence.
* "In scope" means within the same outer root and optional delegation span;
  it is a practical MACS execution boundary, NOT a semantic task identity.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
import json

try:
    from .router_input_contract import make_router_context
except ImportError:
    from router_input_contract import make_router_context


def _dt(value):
    return datetime.fromisoformat(str(value).replace('Z', '+00:00'))


def _content_text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return '\n'.join(filter(None, (_content_text(x) for x in value)))
    if isinstance(value, dict):
        if 'text' in value:
            return _content_text(value['text'])
        if 'content' in value:
            return _content_text(value['content'])
    return ''


def _input_trace_index(path, needed):
    """Read only requested model requests; never load model/tool outputs."""
    if path is None:
        return {}
    records = {}
    needed = set(needed)
    with Path(path).open(encoding='utf-8') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            tid = record.get('trace_id')
            if tid in needed:
                if record.get('direction') != 'llm_input':
                    raise ValueError(f'Expected llm_input for {tid}, line {lineno}')
                if tid in records:
                    raise ValueError(f'Duplicate trace ID: {tid}')
                records[tid] = record
    return records


def _request_profile(record):
    """Compact descriptors of the model request (not a semantic task parse)."""
    empty = {
        'trace_available': False, 'message_count': None, 'role_counts': {},
        'content_characters': None, 'last_non_system_role': None,
        'last_non_system_excerpt': None, 'latest_human_role_excerpt': None,
        'latest_nonempty_ai_excerpt': None, 'tool_call_ids_in_messages': [],
    }
    if not record:
        return empty
    payload = record.get('payload') or {}
    if payload.get('batched'):
        raise ValueError('Batched LLM requests not supported by this MACS adapter')
    messages = payload.get('messages') or []
    if any(not isinstance(m, dict) for m in messages):
        raise ValueError('Malformed llm_input message')
    roles = Counter(str(m.get('type', 'unknown')).lower() for m in messages)
    non_system = [m for m in messages if str(m.get('type', '')).lower() not in ('system', 'systemmessage')]
    human = [m for m in messages if str(m.get('type', '')).lower() in ('human', 'user')]
    ai = [m for m in messages if str(m.get('type', '')).lower() in ('ai', 'assistant')]
    latest_ai = next((_content_text(m.get('content')) for m in reversed(ai)
                      if _content_text(m.get('content'))), None)
    tool_ids = list(dict.fromkeys(str(m['tool_call_id']) for m in messages
                                  if str(m.get('type', '')).lower() in ('tool','toolmessage')
                                  and m.get('tool_call_id')))
    last = non_system[-1] if non_system else None
    return {
        'trace_available': True,
        'message_count': len(messages),
        'role_counts': dict(roles),
        'content_characters': sum(len(_content_text(m.get('content'))) for m in messages),
        'last_non_system_role': str(last.get('type')).lower() if last else None,
        'last_non_system_excerpt': _content_text(last.get('content'))[:500] if last else None,
        'latest_human_role_excerpt': _content_text(human[-1].get('content'))[:500] if human else None,
        'latest_nonempty_ai_excerpt': latest_ai[:500] if latest_ai else None,
        'tool_call_ids_in_messages': tool_ids,
    }


class MACSRouterInputAdapter:
    """Reconstruct portable decision contexts from existing MACS run/trace data."""

    def __init__(self, graph, *, trace_path=None):
        self.raw = deepcopy(graph.export() if hasattr(graph, 'export') else graph)
        self.nodes = {str(n['run_id']): n for n in self.raw['nodes']}
        self.snapshots = self.raw.get('pre_inference') or {}
        if trace_path is None:
            trace_path = getattr(graph, 'trace_path', None)
        self.trace_path_provided = trace_path is not None
        ids = {n['input_trace_id'] for n in self.nodes.values()
               if n.get('kind') == 'llm_inference' and n.get('input_trace_id')}
        self.inputs = _input_trace_index(trace_path, ids)

    def _root(self, run_id):
        seen = set()
        current = str(run_id)
        while current in self.nodes and current not in seen:
            seen.add(current)
            parent = self.nodes[current].get('parent_run_id')
            if not parent:
                return current
            current = str(parent)
        return None

    def _scope(self, run_id):
        """(outer-root, innermost delegation) from structural parent links."""
        seen = set()
        rid = str(run_id)
        delegation = None
        root = None
        while rid and rid in self.nodes and rid not in seen:
            seen.add(rid)
            n = self.nodes[rid]
            if delegation is None and n.get('kind') == 'tool' and n.get('tool_type') == 'delegation':
                delegation = rid
            root = rid
            rid = str(n['parent_run_id']) if n.get('parent_run_id') else None
        return root, delegation

    def _observed_ids(self, inference_id):
        snap = self.snapshots.get(str(inference_id)) or {}
        ids = snap.get('input_tool_call_ids')
        if ids is not None:
            return list(dict.fromkeys(str(v) for v in ids))
        node = self.nodes.get(str(inference_id)) or {}
        profile = _request_profile(self.inputs.get(node.get('input_trace_id')))
        return profile['tool_call_ids_in_messages']

    def extract(self, inference_id: str) -> dict:
        rid = str(inference_id)
        snap = self.snapshots.get(rid)
        node = self.nodes.get(rid)
        if not snap or not node or node.get('kind') != 'llm_inference':
            raise KeyError(f'No recorded pre-inference state for {rid}')
        cutoff = _dt(snap['observed_at'])
        agent = snap.get('agent_id') or 'unknown'
        root_id, delegation_id = self._scope(rid)
        delegation = self.nodes.get(delegation_id) if delegation_id else None

        def began(n):
            return bool(n.get('started_at')) and _dt(n['started_at']) <= cutoff

        def ended(n):
            # End timestamps, not the graph's final status, establish visibility.
            return bool(n.get('ended_at')) and _dt(n['ended_at']) <= cutoff

        prior = [n for n in self.nodes.values() if ended(n)
                 and n.get('kind') in ('llm_inference', 'tool')]
        prev_models = [n for n in prior if n['kind'] == 'llm_inference']
        prev_tools = [n for n in prior if n['kind'] == 'tool']
        by_call_id = {str(n['tool_call_id']): n for n in prev_tools if n.get('tool_call_id')}
        requesters = {}
        for n in prev_models:
            for c in n.get('tool_calls') or []:
                if c.get('id'):
                    requesters[str(c['id'])] = n

        trace_ref = node.get('input_trace_id')
        if trace_ref and self.trace_path_provided and trace_ref not in self.inputs:
            raise KeyError(f'Input trace not found: {trace_ref}')
        profile = _request_profile(self.inputs.get(trace_ref))
        observed_input_ids = self._observed_ids(rid)
        mismatch = (set(observed_input_ids) ^ set(profile['tool_call_ids_in_messages'])
                    if profile['trace_available'] and snap.get('input_tool_call_ids') is not None
                    else set())

        # Compare against the last COMPLETED inference in the SAME local scope.
        # This identifies newly visible tool messages, avoiding cumulative-history
        # counts being mistaken for fresh work. Use only previous input snapshots.
        previous_scope = [n for n in prev_models
                          if n.get('agent_id') == agent and self._scope(n['run_id']) == (root_id, delegation_id)
                          and n.get('run_id') in self.snapshots]
        previous_scope.sort(key=lambda n: (self.snapshots[n['run_id']]['observed_at'], n['run_id']))
        prior_scope_node = previous_scope[-1] if previous_scope else None
        previous_ids = set(self._observed_ids(prior_scope_node['run_id'])) if prior_scope_node else set()
        new_ids = set(observed_input_ids) - previous_ids
        # Cross-round context is retained, not a new local trigger.
        local_new_tools = [by_call_id[c] for c in observed_input_ids
                           if c in new_ids and c in by_call_id
                           and self._root(by_call_id[c]['run_id']) == root_id]
        local_new_tools.sort(key=lambda n: (n.get('ended_at') or '', n['run_id']))

        dependencies = []
        for call_id in observed_input_ids:
            tool = by_call_id.get(call_id)
            if tool:
                if call_id in previous_ids:
                    role = 'retained_in_scope'
                elif self._root(tool['run_id']) == root_id:
                    role = 'newly_visible_in_scope'
                else:
                    role = 'inherited_from_earlier_scope'
                dependencies.append({
                    'source_ref': tool['run_id'], 'relation': 'result_in_context',
                    'evidence': 'observed_in_context', 'required': None,
                    'tool_call_id': call_id, 'name': tool.get('name'),
                    'status_at_decision': 'error' if tool.get('status') == 'error' else 'completed',
                    'output_trace_ref': tool.get('output_trace_id'),
                    'context_role': role,
                    'new_in_current_scope': call_id not in previous_ids,
                })
            else:
                dependencies.append({
                    'source_ref': f'tool-call:{call_id}',
                    'relation': 'unresolved_context_reference',
                    'evidence': 'observed_in_context', 'required': None,
                    'tool_call_id': call_id,
                    'context_role': 'unresolved',
                    'new_in_current_scope': call_id not in previous_ids,
                })

        handoff_requester = requesters.get(str(delegation.get('tool_call_id'))) if delegation else None
        is_first_scope_call = prior_scope_node is None
        # Each trigger event references an actually completed, newly visible tool.
        # Several events can occur (e.g. parallel results) without claiming an
        # AND join, which needs additional workflow metadata.
        events = [
            {'type': 'tool_result', 'source_ref': n['run_id'],
             'source_actor': n.get('name'), 'tool_call_id': str(n['tool_call_id']),
             'evidence': 'observed_in_context'}
            for n in local_new_tools
        ]
        last_role = profile['last_non_system_role']
        if events and last_role in ('tool', 'toolmessage', None):
            primary = events[-1]
            trigger_type, trigger_evidence = 'tool_result', 'observed_in_context'
            trigger_source, actor = primary['source_ref'], primary['source_actor']
        elif delegation and is_first_scope_call:
            trigger_type = 'agent_handoff'
            trigger_evidence = 'observed' if handoff_requester else 'derived'
            trigger_source = delegation['run_id']
            actor = handoff_requester.get('agent_id') if handoff_requester else None
            events = [{'type': 'agent_handoff', 'source_ref': trigger_source,
                       'source_actor': actor, 'evidence': trigger_evidence}] + events
        elif is_first_scope_call and delegation is None and last_role in ('human', 'user'):
            # A human ROLE at the start of a new outer round suggests a new
            # message. It does NOT establish who originated that message.
            trigger_type, trigger_evidence = 'message_received', 'derived'
            trigger_source, actor = trace_ref, None
            events = [{'type': 'message_received', 'source_ref': trace_ref,
                       'source_actor': None, 'evidence': 'derived'}]
        else:
            trigger_type, trigger_evidence = 'unknown', 'unknown'
            trigger_source, actor = None, None
            if events:
                # The new results are observed even if a later message is last;
                # avoid guessing which event caused the inference.
                trigger_evidence = 'derived'

        if delegation:
            objective = delegation.get('input_excerpt') or None
            objective_source = 'delegation_input_excerpt' if objective else 'unknown'
        else:
            # No verified semantic supervisor objective is stored by the MACS
            # recorder; don't substitute the latest HumanMessage as the goal.
            objective, objective_source = None, 'unknown'

        purpose_kind = {
            'tool_result': 'process_new_tool_results',
            'agent_handoff': 'begin_delegated_work',
            'message_received': 'process_received_message',
        }.get(trigger_type, 'unknown')
        inference_purpose = {
            'kind': purpose_kind, 'description': None,
            'evidence': 'derived' if purpose_kind != 'unknown' else 'unknown',
        }

        active_delegations = [n for n in self.nodes.values()
                              if n.get('kind') == 'tool' and n.get('tool_type') == 'delegation'
                              and began(n) and not ended(n)
                              and self._root(n['run_id']) == root_id]
        active_siblings = [n for n in active_delegations
                           if not delegation or n['run_id'] != delegation['run_id']]
        path = snap.get('ancestor_path') or []
        ancestor_refs = [p.get('run_id') for p in path if p.get('run_id')]
        graph_state = {
            'ancestor_refs': ancestor_refs,
            'delegation_depth': sum(n.get('kind') == 'tool' and n.get('tool_type') == 'delegation'
                                    for n in (self.nodes.get(r) for r in ancestor_refs) if n),
            'completed_inferences_global': len(prev_models),
            'completed_tools_global': len(prev_tools),
            'previous_same_agent_inferences': sum(n.get('agent_id') == agent for n in prev_models),
            'previous_same_scope_inferences': len(previous_scope),
            'active_sibling_delegations': len(active_siblings),
            'visible_tool_results': sum(d['relation'] == 'result_in_context' for d in dependencies),
            'newly_visible_tool_results_in_scope': len(local_new_tools),
            'retained_tool_results_in_scope': sum(d.get('context_role') == 'retained_in_scope' for d in dependencies),
            'inherited_tool_results_from_earlier_scope': sum(d.get('context_role') == 'inherited_from_earlier_scope' for d in dependencies),
            'unresolved_input_refs': sum(d['relation'] == 'unresolved_context_reference' for d in dependencies),
            'required_dependency_count': None,
            'pending_dependency_count': None,
            'dependency_depth': None,
        }
        direct_input = {
            'kind': ('new_tool_results' if trigger_type == 'tool_result'
                     else 'delegation_instruction' if trigger_type == 'agent_handoff'
                     else 'role_message' if trigger_type == 'message_received'
                     else 'unknown'),
            'source_refs': [e['source_ref'] for e in events if e['type'] == trigger_type],
            'latest_message_role': last_role,
            'latest_message_excerpt': profile['last_non_system_excerpt'],
        }
        inputs = {
            'input_trace_ref': trace_ref,
            'message_profile': {k: v for k, v in profile.items()
                                if k not in ('latest_human_role_excerpt', 'last_non_system_excerpt', 'latest_nonempty_ai_excerpt')},
            'direct_input': direct_input,
            'direct_instruction_excerpt': delegation.get('input_excerpt') if delegation else None,
            'latest_human_role_message_excerpt': profile['latest_human_role_excerpt'],
            'last_non_system_message_excerpt': profile['last_non_system_excerpt'],
            'prior_ai_message_excerpt': profile['latest_nonempty_ai_excerpt'],
            'prior_ai_message_provenance': 'llm_input_ai_role; actor unverified' if profile['latest_nonempty_ai_excerpt'] else None,
            'conversation_state_ref': None,
            'input_ids_disagreement': sorted(mismatch),
        }
        return make_router_context(
            workflow_id=str(self.raw.get('task_id') or snap.get('task_id') or 'unknown'),
            inference_id=rid, as_of=snap['observed_at'], agent_id=agent,
            objective=objective, objective_source=objective_source,
            work_item_id=delegation_id or root_id,
            inference_purpose=inference_purpose,
            trigger={'type': trigger_type, 'evidence': trigger_evidence,
                     'source_ref': trigger_source, 'source_actor': actor,
                     'events': events},
            inputs=inputs, dependencies=dependencies, graph_state=graph_state,
            source_mode='historical_replay',
        )

    def extract_all(self) -> list[dict]:
        ids = sorted(self.snapshots, key=lambda r: (self.snapshots[r]['observed_at'], r))
        return [self.extract(rid) for rid in ids]


def context_row(ctx):
    """Notebook summary: immediate vs historical context without model outcomes."""
    g = ctx['graph_state']; d = ctx['decision']; w = ctx['work_item']; t = ctx['trigger']
    return {
        'inference_id': d['inference_id'],
        'agent': w['agent_id'],
        'trigger': t['type'],
        'trigger_events': len(t.get('events', [])),
        'purpose': (w.get('inference_purpose') or {}).get('kind'),
        'objective_source': w['objective_source'],
        'delegation_depth': g['delegation_depth'],
        'completed_inferences': g['completed_inferences_global'],
        'visible_tool_results': g['visible_tool_results'],
        'new_tool_results': g['newly_visible_tool_results_in_scope'],
        'retained_tool_results': g['retained_tool_results_in_scope'],
        'active_siblings': g['active_sibling_delegations'],
        'trace_available': ctx['context']['message_profile']['trace_available'],
    }
