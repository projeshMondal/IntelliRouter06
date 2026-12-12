"""Per-workflow timing aggregation, independent of the agent framework."""
from threading import RLock

class TimingLedger:
    def __init__(self):
        self.rows = []
        self.lock = RLock()

    def record(self, rid, phase, ms):
        with self.lock:
            self.rows.append(dict(run_id=str(rid), phase=phase, duration_ms=ms))

    def snapshot(self):
        with self.lock:
            return [dict(r) for r in self.rows]


def join_timings(records, events):
    """Attach non-overlapping phases; None for unavailable, not invented zero.
    graph_pre_callback includes graph update/trace; snapshot_prepare is residual
    of decision-context callback after excluding context build and feature capture.
    """
    by_id = {}
    for e in events:
        row = by_id.setdefault(e['run_id'], {})
        key = e['phase']
        row[key] = row.get(key, 0.) + e['duration_ms']
    out = []
    for r0 in records:
        r = dict(r0)
        e = by_id.get(str(r['inference_id']), {})
        r.update(e)
        pre = e.get('graph_pre_callback_ms')
        ctx = e.get('decision_context_total_ms')
        build = e.get('context_build_ms')
        cap = e.get('feature_callback_total_ms')
        post = e.get('post_callback_total_ms')
        registration = e.get('response_registration_ms')
        learned = r.get('decision_status') != 'fixed'
        r['snapshot_prepare_residual_ms'] = (max(0.,ctx-build-cap)
            if all(v is not None for v in (ctx,build,cap)) else None)
        r['pre_inference_routing_ms'] = (pre+ctx+r['decision_ms']
            if learned and pre is not None and ctx is not None else None)
        r['graph_post_residual_ms'] = (max(0.,post-(registration or 0.)) if post is not None else None)
        out.append(r)
    return out


def summarize_tools(spans):
    """One count per actual LangChain tool invocation, including delegations.
    Durations are inclusive (delegated inference may be nested); never add to API wall time.
    """
    unique = {}
    for span in spans:
        if span.get('kind') != 'tool':
            continue
        rid = str(span['run_id'])
        if rid in unique:
            raise ValueError('Duplicate tool span: '+rid)
        unique[rid] = {k: v for k,v in span.items() if k not in ('_start_perf','error')}
    rows = list(unique.values())
    return rows, dict(tool_call_count=len(rows),
        tool_success_count=sum(r.get('status')=='success' for r in rows),
        tool_error_count=sum(r.get('status')=='error' for r in rows),
        tool_unfinished_count=sum(r.get('status') not in ('success','error') for r in rows),
        tool_span_duration_sum_ms=sum(r.get('duration_ms',0) for r in rows))


def summarize_timing(records, events):
    """Summed work durations, not elapsed wall time; parent/child phases overlap."""
    keys=('raw_feature_load_ms','model_score_ms','threshold_decision_ms','decision_ms',
          'snapshot_prepare_residual_ms','pre_inference_routing_ms','graph_post_residual_ms',
          'request_prepare_ms','response_conversion_ms','api_latency_ms')
    totals={}
    for k in keys:
        values=[r[k] for r in records if r.get(k) is not None]
        totals[k+'_sum']=sum(values) if values else None
    for e in events:
        k=e['phase']+'_sum'
        totals[k]=(totals.get(k) or 0.)+e['duration_ms']
    between=sum(e['duration_ms'] for e in events if e['phase'].startswith(('graph_on_chain_','graph_on_tool_')))
    totals['graph_between_inferences_ms_sum']=between
    # Disjoint callback groups plus model decision. Both baselines also have graph callbacks.
    graph_pre=sum(e['duration_ms'] for e in events if e['phase']=='graph_pre_callback_ms')
    decision_context=sum(e['duration_ms'] for e in events if e['phase']=='decision_context_total_ms')
    post=sum(e['duration_ms'] for e in events if e['phase']=='post_callback_total_ms')
    totals['graph_and_router_work_ms_sum']=graph_pre+decision_context+post+between+sum(r.get('decision_ms',0.) for r in records)
    return totals
