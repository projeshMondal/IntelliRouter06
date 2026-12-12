"""IntelliRouter: user-facing rooted conversation + agent dependency DAG.

Uses the live EvolvingExecutionGraph (or its exported JSON) AND the recorded
MASEval user conversation (report['traces']['user']['messages']). Neither the
assistant's exact response text nor the user follow-up is present in the raw
inference graph; this module adds them as explicitly sourced conversation nodes.

If graph nodes contain trace IDs and trace_path is provided (or is
available as graph.trace_path), full messages are loaded from a separate
JSONL file for the standalone HTML explorer ONLY. Graph nodes remain small.
Older exports display a not-captured notice.

The returned graph preserves exact invoke/result edges and does not edit the
underlying benchmark graph. Conversation-to-inference alignment is by ordered
rounds, not by tool-call IDs. No LLM calls or extra dependencies needed.

Usage in the existing notebook:
    from intellirouter_conversation_tree import visualize_conversation_tree
    html_file = visualize_conversation_tree(
        benchmark.evolving_graph,
        results[0]['traces']['user']['messages'],
        BASE_DIR / 'results' / 'intellirouter_conversation_tree.html',
    )
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from html import escape
from pathlib import Path
from types import SimpleNamespace
import json
import textwrap

try:
    from .intellirouter_dependency_tree import build_tree_data, _load, _round_of
    from .workflow_projection import build_workflow_graph
except ImportError:
    from intellirouter_dependency_tree import build_tree_data, _load, _round_of
    from workflow_projection import build_workflow_graph

try:
    from .intellirouter_trace_store import load_trace_index
except ImportError:
    from intellirouter_trace_store import load_trace_index

W, CX = 1460, 730


def _message_text(message):
    value = message.get('content', '')
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return '\n'.join(str(x.get('text', '')) if isinstance(x, dict) else str(x) for x in value)
    return str(value)


def _role(message):
    return str(message.get('role', '')).lower()


def build_conversation_dag(source, user_messages):
    """Return a connected, provenance-labelled DAG with conversation events.

    The task root and conversation events are added to the compact workflow DAG.
    Full recorded user/assistant messages are used. Fails on mismatch rather than
    silently manufacturing user text or assistant answers.
    """
    raw = _load(source)
    tree = build_tree_data(raw)
    obj = source if hasattr(source, "nodes") and isinstance(source.nodes, dict) else SimpleNamespace(
        nodes={n["run_id"]: n for n in raw["nodes"]}, edges=raw["edges"],
        task_id=raw.get("task_id", "task")
    )
    compact = build_workflow_graph(obj)
    rounds = tree['rounds']
    messages = [m for m in user_messages if _role(m) in ('user', 'assistant')]
    n = len(rounds)
    assistants = [m for m in messages if _role(m) == 'assistant']
    users = [m for m in messages if _role(m) == 'user']
    if len(assistants) != n or len(users) not in (n, n+1):
        raise ValueError(f'Expected {n} assistant replies and {n} or {n+1} user messages; '
                         f'got {len(assistants)} assistant and {len(users)} user.')
    if any(_role(m) != ('user' if i % 2 == 0 else 'assistant') for i,m in enumerate(messages)):
        raise ValueError('User trace must alternate user and assistant messages.')

    nodes = [dict(x) for x in compact['nodes']]
    edges = [dict(x) for x in compact['edges'] if x['relation'] != 'next_user_round']
    task_id = raw.get('task_id', 'task')
    root_id = 'conversation:task:' + task_id
    nodes.append({'run_id':root_id, 'kind':'task', 'name':'User task', 'text':task_id})
    append_edge = lambda s,t,r,source='ordered_user_trace': edges.append({
        'source':s, 'target':t, 'relation':r, 'evidence':source
    })
    first_usr = 'conversation:user:1'
    append_edge(root_id, first_usr, 'task_starts_with')
    for i,r in enumerate(rounds, 1):
        u_id = f'conversation:user:{i}'
        a_id = f'conversation:assistant:{i}'
        user_text = _message_text(users[i-1]); answer_text = _message_text(assistants[i-1])
        nodes.extend([
            {'run_id':u_id, 'kind':'user_message', 'name':f'User message R{i}', 'text':user_text,'round':i},
            {'run_id':a_id, 'kind':'assistant_response', 'name':f'Supervisor reply R{i}', 'text':answer_text,'round':i},
        ])
        append_edge(u_id, r['first'], 'triggers_supervisor')
        append_edge(r['last'], a_id, 'produces_response')
        r['user_full'] = user_text
        r['assistant_full'] = answer_text
        r['user_node'] = u_id; r['assistant_node'] = a_id
        if i < n:
            append_edge(a_id, f'conversation:user:{i+1}', 'followed_by_user')

    # A final thank-you is a user message, not a fifth supervisor turn.
    if len(users) == n+1:
        last_id = f'conversation:user:{n+1}'
        nodes.append({'run_id': last_id, 'kind':'user_message',
                      'name':'Final user acknowledgement', 'text':_message_text(users[-1]),
                      'round':n+1, 'terminal':True})
        append_edge(f'conversation:assistant:{n}',last_id,'followed_by_user')
        final_text = _message_text(users[-1])
    else:
        last_id = f'conversation:assistant:{n}'
        final_text = ''
    done_id = 'conversation:task_complete'
    nodes.append({'run_id':done_id, 'kind':'task_end', 'name':'Conversation ended'})
    append_edge(last_id,done_id,'ends_conversation')

    byid={x['run_id']:x for x in nodes}
    if len(byid) != len(nodes):
        raise ValueError('Duplicate DAG node ids')
    adj=defaultdict(list); indegree={x:0 for x in byid}
    for e in edges:
        if e['source'] not in byid or e['target'] not in byid:
            raise ValueError('Edge references unknown node: '+str(e))
        adj[e['source']].append(e['target']); indegree[e['target']]+=1
    queue=deque([x for x,k in indegree.items() if k==0]); count=0
    while queue:
        u=queue.popleft();count+=1
        for v in adj[u]:
            indegree[v]-=1
            if indegree[v]==0: queue.append(v)
    if count != len(nodes):
        raise ValueError('Cycle in augmented DAG')
    reachable={root_id}; queue=deque([root_id])
    while queue:
        for v in adj[queue.popleft()]:
            if v not in reachable: reachable.add(v);queue.append(v)
    if len(reachable) != len(nodes):
        # Some workflows can contain inference steps with no observable semantic
        # edges. Keep the nodes, but report this rather than invent causation.
        unreachable=[byid[k]['name'] for k in byid if k not in reachable]
    else: unreachable=[]
    return {'task_id':task_id,'nodes':nodes,'edges':edges,
            'rounds':rounds,'final_user_text':final_text,
            'summary': {'nodes':len(nodes),'edges':len(edges),'acyclic':True,
                        'reachable_from_task_root':len(reachable),
                        'unreachable_nodes':unreachable,
                        'edge_types':dict(Counter(e['relation'] for e in edges)),
                        'node_types':dict(Counter(x['kind'] for x in nodes))}}


def _trim(value,limit=175):
    s=' '.join(str(value or '').split())
    return s if len(s)<=limit else s[:limit-1].rstrip()+'…'


def _svg_lines(x,y,text,max_char=67,max_lines=3,fill='#516078',line_height=21,size=14):
    words=textwrap.wrap(' '.join(str(text or '').split()),width=max_char,
                        break_long_words=False,break_on_hyphens=False)
    if len(words)>max_lines:
        words=words[:max_lines]
        words[-1]=words[-1].rstrip('., ')+ '…'
    return '\n'.join(f'<text x="{x}" y="{y+i*line_height}" font-size="{size}" fill="{fill}" '
                     f'text-anchor="middle">{escape(line)}</text>' for i,line in enumerate(words))


def _rect(x,y,w,h,title,body='',role='regular',tooltip=None):
    styles={
        'task':('#223753','#223753','#fff'),
        'user':('#fff6e9','#cf9d48','#44362a'),
        'supervisor':('#e8f0fd','#4978b5','#223753'),
        'location':('#e1f6f1','#21927e','#153e36'),
        'weather':('#eaf3fe','#518cc5','#1e405d'),
        'restaurant':('#fff1e0','#ce9551','#53391d'),
        'answer':('#edf8ef','#34865b','#234c37'),
        'done':('#edf8ef','#34865b','#234c37'),
    }
    bg,stroke,ink=styles[role]
    s=f'<g class="node"><rect x="{x-w/2:.1f}" y="{y}" width="{w}" height="{h}" rx="15" fill="{bg}" stroke="{stroke}" stroke-width="2"/>'
    if tooltip:s+=f'<title>{escape(str(tooltip))}</title>'
    s+=f'<text x="{x}" y="{y+28}" text-anchor="middle" fill="{ink}" font-size="17" font-weight="700">{escape(title)}</text>'
    s+=_svg_lines(x,y+51,body,max_char=68 if w>700 else 40,
                  max_lines=2 if h<=90 else 3,
                  fill='#d7e6f6' if role=='task' else '#435166',size=13)
    return s+'</g>'


def _line(x1,y1,x2,y2,role='flow',note=''):
    """Draw a top-down connector with an arrowhead tangent to its final slope.

    SVG `orient="auto"` follows the *last tangent* of the path. Previously the
    final Bezier control point used x2, so every arrowhead was vertical even
    when the visible connector was diagonal. For diagonal branches we place
    the last control point on the source-to-target diagonal instead.
    """
    colors={'flow':'#8394a8','invocation':'#287c9d','result':'#16806d','conversation':'#926aba'}
    col=colors[role]
    dx=x2-x1
    dy=y2-y1
    if abs(dx)<1e-6:
        # True vertical edges: a vertical arrowhead is correct.
        path=f'M{x1},{y1} L{x2},{y2}'
    else:
        # Start smoothly downward, finish aligned with the slanted branch.
        lead=max(8.0,min(32.0,dy*.30))
        factor=.22
        ctrl_x=x2-factor*dx
        ctrl_y=y2-factor*dy
        path=(f'M{x1},{y1} C{x1},{y1+lead:.1f} '
              f'{ctrl_x:.1f},{ctrl_y:.1f} {x2},{y2}')
    s=f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.8" marker-end="url(#arrow-{role})"'
    if role=='conversation':s+=' stroke-dasharray="8 6"'
    s+='>'
    if note:s+=f'<title>{escape(note)}</title>'
    return s+'</path>'



# ---------------------------------------------------------------------------
# Rich, clickable conversation tree (v2)
# ---------------------------------------------------------------------------

from datetime import datetime, timezone

ROUND_H = 805
ROUND_TOP = 165


def _duration(ms):
    if not isinstance(ms, (int, float)):
        return 'n/a'
    if ms >= 1000:
        return f'{ms / 1000:.2f} s'
    return f'{ms:.0f} ms'


def _short_time(timestamp):
    if not timestamp:
        return 'n/a'
    try:
        return datetime.fromisoformat(timestamp.replace('Z', '+00:00')).astimezone(timezone.utc).strftime('%H:%M:%S UTC')
    except ValueError:
        return 'n/a'


def _token_total(inferences, key):
    vals = [n[key] for n in inferences if isinstance(n.get(key), (float, int))]
    return sum(vals) if vals else None


def _enrich(dag, source):
    """Add observed metrics to display groups; never invent time or token usage."""
    raw = _load(source)
    by, roots, round_for, delegation_for = _round_of(raw)
    by_id = {n['run_id']: n for n in raw['nodes']}
    for i, r in enumerate(dag['rounds'], 1):
        root = roots[i-1]
        events = sorted((n for n in raw['nodes'] if round_for[n['run_id']] == i
                         and n['kind'] in ('llm_inference', 'tool')),
                        key=lambda n: (n.get('started_at', ''), n['run_id']))
        inf = [n for n in events if n['kind'] == 'llm_inference']
        tools = [n for n in events if n['kind'] == 'tool']
        r['metrics'] = {
            'start': root.get('started_at'), 'end': root.get('ended_at'),
            'elapsed_ms': root.get('latency_ms'),
            'input_tokens': _token_total(inf, 'input_tokens'),
            'output_tokens': _token_total(inf, 'output_tokens'),
            'inference_count': len(inf), 'tool_count': len(tools),
            'environment_tool_count': sum(t.get('tool_type') == 'environment' for t in tools),
            'delegation_count': sum(t.get('tool_type') == 'delegation' for t in tools),
        }
        r['events'] = [n['run_id'] for n in events]
        r['supervisor_first'] = dict(by_id[r['first']])
        r['supervisor_last'] = dict(by_id[r['last']])
        for d in r['delegations']:
            delegated_events = [by_id[e['id']] for e in d['events'] if e['id'] in by_id]
            # A specialist's metrics exclude the encompassing delegation tool.
            d_inf = [n for n in delegated_events if n['kind'] == 'llm_inference']
            d_tools = [n for n in delegated_events if n['kind'] == 'tool']
            delegation = by_id[d['id']]
            d['metrics'] = {
                'start': delegation.get('started_at'), 'end': delegation.get('ended_at'),
                'elapsed_ms': delegation.get('latency_ms'),
                'input_tokens': _token_total(d_inf, 'input_tokens'),
                'output_tokens': _token_total(d_inf, 'output_tokens'),
                'inference_count': len(d_inf), 'tool_count': len(d_tools),
            }
            # Exactly the LLMs recorded inside this delegation, with per-model
            # counts. Supports future SLM/LLM routing without assuming one model.
            model_counts = Counter(n.get('model') or 'Model not recorded' for n in d_inf)
            d['models'] = [
                {'name': model, 'calls': count}
                for model, count in sorted(model_counts.items())
            ]
    return raw


def _detail_rect(x, y, w, h, title, lines, style, *, node_id=None, round_id=None, tooltip=''):
    palette = {
        'task':('#203650','#203650','#ffffff'),
        'user':('#fff7ed','#d4a250','#654522'),
        'supervisor':('#e8f0ff','#5381b5','#233d5e'),
        'location':('#e6f7f2','#219c85','#215548'),
        'weather':('#eaf3fe','#5799c9','#284b6d'),
        'restaurant':('#fff1e2','#d6a263','#644527'),
        'answer':('#ecf9f1','#3d9465','#25563a'),
        'done':('#ecf9f1','#3d9465','#25563a')
    }
    bg, stroke, ink = palette[style]
    attrs=[]
    if node_id: attrs.append(f'data-node-id="{escape(str(node_id),quote=True)}"')
    if round_id: attrs.append(f'data-round-id="{round_id}"')
    action=bool(node_id or round_id)
    if action: attrs.extend(['tabindex="0"','role="button"'])
    rect=(f'<g class="graph-node{" interactive" if action else ""}" {" ".join(attrs)}>'
          f'<rect x="{x-w/2:.1f}" y="{y}" width="{w}" height="{h}" rx="14" '
          f'fill="{bg}" stroke="{stroke}" stroke-width="1.8"/>')
    rect+=f'<title>{escape(str(tooltip) if tooltip else title+" | "+" | ".join(str(x) for x in lines))}</title>'
    rect+=f'<text x="{x}" y="{y+26}" fill="{ink}" text-anchor="middle" font-size="17" font-weight="700">{escape(title)}</text>'
    py=y+48
    max_char=72 if w>820 else 55 if w>520 else 43
    for line in lines:
        # Individual metadata lines are intentionally separate, not mixed into one wrapped paragraph.
        rect+=_svg_lines(x,py,line,max_char=max_char,max_lines=2,
                          line_height=16,fill='#425570' if style!='task' else '#dce8f4',size=13)
        py+=31
    return rect+'</g>'


def _svg(dag):
    rounds=dag['rounds']; n=len(rounds)
    width=W; total=ROUND_TOP+n*ROUND_H+280
    e=[f'<svg xmlns="http://www.w3.org/2000/svg" id="dagSvg" viewBox="0 0 {width} {total}" width="{width}" height="{total}" role="img" aria-label="IntelliRouter top-down dependency tree">', '<defs>']
    for role,col in [('flow','#8195a9'),('invocation','#287c9d'),('result','#16806d'),('conversation','#926aba')]:
        e.append(f'<marker id="arrow-{role}" markerWidth="10" markerHeight="8" refX="8" refY="4" orient="auto"><path d="M0,0 L9,4 L0,8 Z" fill="{col}"/></marker>')
    e.append('</defs>')
    lines=[]; cards=[]
    root_id='conversation:task:'+dag['task_id']
    cards.append(_detail_rect(CX,22,870,94,'ONE USER TASK',
                  [dag['task_id']+'  ·  collaborative multi-agent workflow'], 'task', node_id=root_id))
    for i,r in enumerate(rounds):
        y=ROUND_TOP+i*ROUND_H
        m=r['metrics']
        e.append(f'<rect x="45" y="{y-24}" width="1370" height="{ROUND_H-25}" rx="21" fill="{("#f8fafe" if i%2==0 else "#fdfcfa")}" stroke="#d9e4ee" stroke-width="1.6"/>')
        # Round label itself acts as a control for the persistent details panel.
        e.append(f'<g class="round-opener" tabindex="0" role="button" data-round-id="{i+1}">'
                 f'<rect x="66" y="{y-12}" width="1322" height="37" rx="8" fill="#eef3f9"/>'
                 f'<text x="80" y="{y+12}" font-weight="700" fill="#253e5c" font-size="17">ROUND {i+1}  ·  {_duration(m["elapsed_ms"])} elapsed  ·  '
                 f'{m["inference_count"]} LLM calls  ·  in {m["input_tokens"]:,} / out {m["output_tokens"]:,} tokens  ·  {m["tool_count"]} tool calls</text>'
                 f'<text x="1360" y="{y+12}" text-anchor="end" fill="#416f9b" font-size="13">View round details ▸</text></g>')
        uy=y+43; sy=y+168; by=y+327; zy=y+538; ay=y+667
        cards.append(_detail_rect(CX,uy,1010,94,f'User message · Round {i+1}',
                     [_trim(r['user_full'],135), 'Message time: not recorded'],
                     'user',node_id=r['user_node']))
        first=r['supervisor_first']; last=r['supervisor_last']
        cards.append(_detail_rect(CX,sy,600,112,'Supervisor · decision',
                   [f'{_short_time(first.get("started_at"))}  ·  {_duration(first.get("latency_ms"))}  ·  {first.get("model", "model n/a")}',
                    f'Input {first.get("input_tokens", "n/a")} / output {first.get("output_tokens", "n/a")} tokens'],
                   'supervisor',node_id=r['first']))
        lines.append(_line(CX,uy+94,CX,sy,'flow','User message entered supervisor execution'))
        branches=r['delegations']; k=len(branches)
        centers={0:[],1:[CX],2:[375,1085],3:[260,730,1200]}.get(k)
        if centers is None:raise ValueError('At most 3 delegations supported in this overview')
        for j,d in enumerate(branches):
            x=centers[j]
            style='weather' if 'weather' in d['name'].lower() else 'location' if 'location' in d['name'].lower() else 'restaurant'
            met=d['metrics']
            model_labels = ', '.join(
                m['name'] if m['calls'] == 1 else f'{m["name"]} ({m["calls"]} calls)'
                for m in d.get('models', [])
            ) or 'n/a'
            body=[f'{met["inference_count"]} LLM calls · {met["tool_count"]} env. tools · {_duration(met["elapsed_ms"])}',
                  f'Model: {model_labels}',
                  f'Input {met["input_tokens"]} / output {met["output_tokens"]} tokens']
            cards.append(_detail_rect(x,by,530 if k<=2 else 390,155,d['name'],body,style,
                         node_id=d['id'],tooltip='Click for delegation and individual inference/tool records'))
            lines.append(_line(CX,sy+112,x,by,'invocation' if d['request_is_round_first'] else 'flow',
                               'Exact request by first supervisor inference' if d['request_is_round_first'] else 'Overview grouping; exact requester in node details'))
            lines.append(_line(x,by+155,CX,zy,'result' if d['returned_to_last'] else 'flow',
                               'Verified delegation result present in final supervisor inference' if d['returned_to_last'] else
                               'Overview grouping; no verified direct result-in-context to final inference'))
        cards.append(_detail_rect(CX,zy,610,115,'Supervisor · result synthesis',
                   [f'{_short_time(last.get("started_at"))} · {_duration(last.get("latency_ms"))} · {last.get("model","model n/a")}',
                    f'Input {last.get("input_tokens","n/a")} / output {last.get("output_tokens","n/a")} tokens',
                    f'{r["last_consumes"]} tool results in model input'],
                   'supervisor',node_id=r['last']))
        if not branches:lines.append(_line(CX,sy+112,CX,zy,'flow','No specialist delegation'))
        lines.append(_line(CX,zy+115,CX,ay,'flow','Observed supervisor reply aligned with final inference of this round'))
        cards.append(_detail_rect(CX,ay,1050,111,f'Supervisor response to user · Round {i+1}',
                   [_trim(r['assistant_full'],160),'Click for complete text · exact delivery timestamp not recorded'],
                   'answer',node_id=r['assistant_node']))
        if i+1<n:
            ny=ROUND_TOP+(i+1)*ROUND_H+43
            lines.append(_line(CX,ay+111,CX,ny,'conversation',
                               f'Actual follow-up message; {rounds[i+1]["history_count"]} older tool results retained in next first model input'))
    ack_y=ROUND_TOP+n*ROUND_H+42
    ack_id='conversation:user:'+str(n+1)
    final_is_ack=any(x['run_id']==ack_id for x in dag['nodes'])
    if final_is_ack:
        cards.append(_detail_rect(CX,ack_y,1010,87,'Final user acknowledgement',
                                  [_trim(dag['final_user_text'],135)],'user',node_id=ack_id))
        end_src=ack_y+87
        last=ROUND_TOP+(n-1)*ROUND_H+667+111
        lines.append(_line(CX,last,CX,ack_y,'conversation','Final acknowledgement: no further supervisor reply'))
    else:
        end_src=ROUND_TOP+(n-1)*ROUND_H+667+111
    done=ack_y+142
    cards.append(_detail_rect(CX,done,630,76,'CONVERSATION ENDED',['No additional supervisor response recorded'],
                              'done',node_id='conversation:task_complete'))
    lines.append(_line(CX,end_src,CX,done,'flow','Conversation termination'))
    lines.append(_line(CX,116,CX,ROUND_TOP+43,'flow','Task begins'))
    e+=lines+cards+['</svg>']
    return '\n'.join(e)


def _resolve_traces_for_display(raw, trace_path):
    """Build an HTML-only view copy. Never add full messages to graph.nodes."""
    if trace_path is None:
        return raw
    ids = {
        n[key] for n in raw['nodes']
        for key in ('input_trace_id', 'output_trace_id') if n.get(key)
    }
    index = load_trace_index(trace_path, trace_ids=ids)
    missing = ids - set(index)
    if missing:
        raise ValueError(f'Missing {len(missing)} trace record(s); example: {next(iter(missing))}')
    view = dict(raw)
    view['nodes'] = []
    for source in raw['nodes']:
        n = dict(source)
        if n.get('kind') == 'llm_inference':
            request = index.get(n.get('input_trace_id'))
            if request is not None:
                n['llm_request_messages'] = request['payload'].get('messages')
            response = index.get(n.get('output_trace_id'))
            if response is not None:
                if response['direction'] == 'llm_output':
                    n['llm_response_message'] = response['payload'].get('message')
                    message = n['llm_response_message'] or {}
                    if message.get('usage_metadata'):
                        n['llm_usage_metadata'] = message['usage_metadata']
                else:
                    n['llm_response_message'] = response['payload']
        elif n.get('kind') == 'tool':
            request = index.get(n.get('input_trace_id'))
            response = index.get(n.get('output_trace_id'))
            if request is not None:
                n['tool_request_full'] = request['payload']
            if response is not None:
                n['tool_response_full'] = response['payload']
        view['nodes'].append(n)
    return view


def _html(dag, raw):
    svg=_svg(dag)
    # All original node events, their raw edges, plus joined MASEval user responses.
    # JSON is embedded locally in the HTML: no server/network requirements.
    payload = {
        'task_id':dag['task_id'], 'rounds':dag['rounds'], 'summary':dag['summary'],
        'nodes':dag['nodes'], 'edges':dag['edges'],
        'raw_nodes': raw['nodes'], 'raw_edges': raw['edges'],
        'final_user_text':dag['final_user_text'],
    }
    data=json.dumps(payload,ensure_ascii=False,default=str).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    return r'''<!doctype html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>IntelliRouter · Execution graph explorer</title>
<style>
:root{--ink:#1f3550;--muted:#64758a;--stroke:#dbe4ee;--blue:#285481;--bg:#f3f6fb}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 Segoe UI,Arial,sans-serif}
header{padding:19px 26px;background:#203650;color:white;display:flex;justify-content:space-between;gap:20px;align-items:center}
h1{font-size:22px;line-height:1.2;margin:0 0 4px}header p{margin:0;color:#c5d4e3}
main{padding:18px 20px 28px;max-width:1920px;margin:auto}.toolbar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:13px}
.kpi{padding:7px 12px;background:#fff;border:1px solid var(--stroke);border-radius:10px;white-space:nowrap}.kpi strong{font-size:18px;margin-right:4px}
button{cursor:pointer;font:inherit}.smallbtn{border:1px solid #b9ccdd;background:#fff;color:#22486e;border-radius:8px;padding:7px 11px;font-weight:600}
.workarea{display:grid;grid-template-columns:minmax(0,1fr) 410px;gap:14px;align-items:start}
.diagram-panel,.details{background:#fff;border:1px solid var(--stroke);border-radius:15px;box-shadow:0 5px 20px #29435d0a}
.diagram-head{padding:12px 15px;border-bottom:1px solid var(--stroke);display:flex;justify-content:space-between;gap:10px;align-items:center}
.diagram-head p{margin:0;color:var(--muted)}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:#5d7184;padding:10px 15px;border-bottom:1px solid var(--stroke)}
.legend i{display:inline-block;width:19px;height:0;border-top:3px solid;vertical-align:middle;margin-right:5px}
.diagram{overflow:auto;height:73vh;min-height:500px;padding:10px;background:#fff;scrollbar-color:#bac8d7 #f6f8fb}
svg{display:block;margin:0 auto;font-family:Segoe UI,Arial,sans-serif;max-width:none}
.graph-node.interactive,.round-opener{cursor:pointer;outline:none}
.graph-node.interactive:hover rect,.round-opener:hover rect{stroke-width:3;filter:drop-shadow(0px 3px 4px #95a9ba55)}
.graph-node.selected rect{stroke:#1d4e86;stroke-width:4}
.graph-node:focus-visible rect,.round-opener:focus-visible rect{stroke:#f59e0b;stroke-width:4}
.details{position:sticky;top:12px;height:calc(100vh - 170px);min-height:520px;display:flex;flex-direction:column;overflow:hidden}
.details-header{padding:15px 17px;background:#f8fafe;border-bottom:1px solid var(--stroke)}
.details-header .eyebrow{font-size:12px;text-transform:uppercase;letter-spacing:.09em;color:#667e99;font-weight:700}
.details-header h2{font-size:20px;line-height:1.25;margin:4px 0 0;overflow-wrap:anywhere}
.details-body{padding:16px 17px;overflow:auto;flex:1}
.metric-grid{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:13px 0}
.mini{padding:9px;border:1px solid #dce5ef;background:#fbfdff;border-radius:9px;min-width:0}
.mini small{display:block;font-size:11px;color:#617489}.mini strong{font-size:16px;overflow-wrap:anywhere}
.section-title{font-size:13px;font-weight:800;color:#2a4b6d;margin:18px 0 7px;text-transform:uppercase;letter-spacing:.04em}
.detail-row{display:grid;grid-template-columns:108px minmax(0,1fr);gap:9px;padding:7px 0;border-bottom:1px solid #edf1f5}
.detail-row .key{color:#6c7e91}.detail-row .value{overflow-wrap:anywhere}
pre.readout{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f8fb;padding:11px;border-radius:8px;border:1px solid #e4eaf0;max-height:260px;overflow:auto;font:12px/1.55 Consolas,monospace}
blockquote{margin:8px 0;background:#eef6f0;border-left:3px solid #40966f;padding:12px;white-space:pre-wrap;overflow-wrap:anywhere}
.events-table{width:100%;border-collapse:collapse;font-size:12px;margin:10px 0}.events-table th{text-align:left;color:#647a91;font-size:11px;border-bottom:1px solid #dae5ee;padding:7px 5px}
.events-table td{border-bottom:1px solid #e8eef4;padding:8px 5px;vertical-align:top}
.events-table button{border:0;background:none;padding:0;text-align:left;color:#285481;text-decoration:underline;max-width:160px;overflow-wrap:anywhere}
.tip{color:#5f7488;font-size:12px;margin:8px 0}.foot{color:#6a7d90;font-size:12px;margin:15px 2px}
.model-summary{margin:10px 0 12px;padding:12px 13px;background:#eaf2fe;border:1px solid #c7daf4;border-radius:11px}
.model-summary small{display:block;color:#526d91;font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase;margin-bottom:4px}
.model-summary strong{display:block;color:#173e6d;font-size:16px;line-height:1.4;overflow-wrap:anywhere}
label.zoom{display:flex;align-items:center;gap:7px;font-size:12px}label.zoom input{max-width:130px}
@media(max-width:1050px){.workarea{grid-template-columns:1fr}.details{height:auto;min-height:380px;position:static}.details-body{max-height:600px}.diagram{height:65vh}}
</style></head><body>
<header><div><h1>IntelliRouter · Execution graph explorer</h1><p>One task · top-down workflow DAG · click nodes or rounds for full measurements</p></div><div><span id="runLabel"></span></div></header>
<main>
<div class="toolbar" id="metrics"></div>
<div class="workarea">
 <section class="diagram-panel"><div class="diagram-head"><p>Click a node to inspect its inference, recorded LLM messages (when available), tool, or delegation. Click a round header for the complete round breakdown.</p><label class="zoom">Zoom <input id="zoom" type="range" min="40" max="135" value="82"/><span id="zoomVal">82%</span></label></div>
 <div class="legend"><span><i style="border-color:#287c9d"></i>Tool requested</span><span><i style="border-color:#16806d"></i>Result available in model input</span><span><i style="border-color:#926aba;border-top-style:dashed"></i>User follows up</span><span><i style="border-color:#8195a9"></i>Conversation flow</span></div>
 <div class="diagram">__SVG__</div></section>
 <aside class="details" aria-live="polite"><div class="details-header"><div class="eyebrow" id="detailKind">Select node</div><h2 id="detailTitle">Execution details</h2></div><div class="details-body" id="detailBody"><p class="tip">Click an inference, specialist branch, supervisor response, or round heading to inspect its data. Details remain here after you move the mouse.</p></div></aside>
</div>
<p class="foot">Times are in UTC. Duration is the observed execution wall-clock time. Token counts come from model usage metadata, not text tokenization in the browser. Totals sum traced agent-model inference usage (not simulated tool/user/evaluator model costs). Repeated context is billed/counts on each call. The user trace has no per-message timestamps; supervisor reply times are available only through the related inference, not as exact delivery timestamps. Tool results were generated by MACS simulators and are not necessarily factually correct. Displayed grouping arrows are not additional verified data dependencies; exact call IDs are in the details panel.</p>
</main>
<script type="application/json" id="graph-data">__DATA__</script>
<script>
const DATA=JSON.parse(document.getElementById('graph-data').textContent);
const nodes=new Map(DATA.raw_nodes.map(n=>[n.run_id,n]));
const augmented=new Map(DATA.nodes.map(n=>[n.run_id,n]));
const edges=DATA.raw_edges;
const branches=new Map(DATA.rounds.flatMap(r=>r.delegations.map(d=>[d.id,{...d,round:r.round}])));
const esc=(v)=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=(v)=>v===null||v===undefined?'n/a':Number(v).toLocaleString('en-US');
const dur=(v)=>v==null?'n/a':v>=1000?(v/1000).toFixed(2)+' s':Math.round(v)+' ms';
const time=(v)=>{if(!v)return 'n/a';const d=new Date(v);return Number.isFinite(+d)?d.toLocaleString('en-GB',{timeZone:'UTC',year:'numeric',month:'short',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',hour12:false})+' UTC':'n/a'};
const textval=(v)=>v===null||v===undefined?'n/a':String(v);
const row=(k,v)=>`<div class="detail-row"><span class="key">${esc(k)}</span><span class="value">${esc(textval(v))}</span></div>`;
const mini=(k,v)=>`<div class="mini"><small>${esc(k)}</small><strong>${esc(textval(v))}</strong></div>`;
const metrics=(m)=>`<div class="metric-grid">${mini('Input tokens',fmt(m.input_tokens))}${mini('Output tokens',fmt(m.output_tokens))}${mini('Wall-clock',dur(m.elapsed_ms??m.latency_ms))}${mini('LLM calls',fmt(m.inference_count))}</div>`;
const modelSummary=(models)=>{
 const names=(models||[]).map(m=>`${m.name} · ${m.calls} ${m.calls===1?'call':'calls'}`);
 return `<div class="model-summary"><small>LLM model${names.length===1?'':'s'} used</small><strong>${esc(names.join(' | ') || 'Not recorded')}</strong></div>`;
};
const title=(type,name)=>{document.getElementById('detailKind').textContent=type;document.getElementById('detailTitle').textContent=name};
const setbody=s=>{document.getElementById('detailBody').innerHTML=s;document.getElementById('detailBody').scrollTop=0};
const pre=v=>`<pre class="readout">${esc(textval(v))}</pre>`;
const eventTable=(ids)=>{
 const arr=ids.map(id=>nodes.get(id)).filter(Boolean).sort((a,b)=>(a.started_at||'').localeCompare(b.started_at||''));
 if(!arr.length)return '<p class="tip">No individual execution events recorded.</p>';
 return `<table class="events-table"><thead><tr><th>UTC start</th><th>Event (click)</th><th>LLM model</th><th>Duration</th><th>Tokens in/out</th></tr></thead><tbody>`+
 arr.map(n=>`<tr><td>${esc((n.started_at||'').slice(11,19))}</td><td><button type="button" data-event-id="${esc(n.run_id)}">${esc(n.name)}</button><br><small>${esc(n.kind)}</small></td><td>${n.kind==='llm_inference'?esc(n.model||'n/a'):'—'}</td><td>${esc(dur(n.latency_ms))}</td><td>${n.kind==='llm_inference'?fmt(n.input_tokens)+' / '+fmt(n.output_tokens):'—'}</td></tr>`).join('')+'</tbody></table>';
};
function detailNode(id){
 const n=nodes.get(id)||augmented.get(id);
 if(!n){title('Unresolved','Node not found');setbody(pre(id));return}
 document.querySelectorAll('.graph-node').forEach(g=>g.classList.toggle('selected',g.dataset.nodeId===id));
 let html='';
 if(branches.has(id)){
  const d=branches.get(id);title('Specialist delegation · Round '+d.round,d.name);
  // Show model identity immediately on selecting a specialist branch.
  // Multiple models are listed separately (important for SLM/LLM experiments).
  html+=modelSummary(d.models)+metrics(d.metrics)+row('Delegation call ID',d.tool_call_id)+row('Status',n.status)+row('Started',time(n.started_at))+row('Completed',time(n.ended_at));
  html+=row('Environment tools',d.tools?.join(', ')||'none');
  html+='<h3 class="section-title">Delegated query</h3>'+pre(d.input)+'<h3 class="section-title">Returned result</h3>'+pre(d.output);
  const branchLinks=edges.filter(e=>(e.source===id||e.target===id)&&['invokes_tool','result_in_context'].includes(e.relation));
  if(branchLinks.length){
   html+='<h3 class="section-title">Observed exact dependencies</h3><p class="tip">These are matched by tool-call ID, not by agent name. Repeated result_in_context links indicate earlier results still present in later model inputs.</p>';
   html+=branchLinks.map(e=>row(e.relation,(e.source===id?'to '+(nodes.get(e.target)?.name||e.target):'from '+(nodes.get(e.source)?.name||e.source))+' · '+(e.tool_call_id||''))).join('');
  }
  html+='<h3 class="section-title">Individual model / tool events</h3>'+eventTable(d.events.map(e=>e.id));
  html+='<p class="tip">Delegation wall-clock time includes nested specialist work. It must not be added to nested model and tool latencies.</p>';
 }else if(n.kind==='llm_inference'){
  title('LLM inference',n.agent_id||n.name);
  html+=`<div class="metric-grid">${mini('Input tokens',fmt(n.input_tokens))}${mini('Output tokens',fmt(n.output_tokens))}${mini('Latency',dur(n.latency_ms))}${mini('Status',n.status)}</div>`;
  html+=row('Model',n.model)+row('Started',time(n.started_at))+row('Finished',time(n.ended_at))+row('Run ID',n.run_id);
  if(n.input_trace_id)html+=row('Input trace ID',n.input_trace_id);
  if(n.output_trace_id)html+=row('Output trace ID',n.output_trace_id);
  html+=row('Tool results in context',(n.input_tool_call_ids||[]).length)+row('Requested tools',(n.tool_calls||[]).length);
  if((n.tool_calls||[]).length) html+='<h3 class="section-title">Tool requests (exact IDs)</h3>'+pre(n.tool_calls.map(c=>c.name+' · '+c.id).join('\n'));
  if((n.input_tool_call_ids||[]).length) html+='<h3 class="section-title">Results in input (tool-call IDs)</h3>'+pre(n.input_tool_call_ids.join('\n'));
  // Full message trace is opt-in and only exists when captured during execution.
  if(Array.isArray(n.llm_request_messages)){
   html+='<h3 class="section-title">Recorded LLM input messages</h3>';
   html+='<p class="tip">Complete LangChain-level messages submitted to this model invocation, with roles, content, history and tool results. This is not a token-ID dump or necessarily the final provider HTTP payload.</p>';
   html+=pre(JSON.stringify(n.llm_request_messages,null,2));
  } else {
   html+='<h3 class="section-title">LLM request</h3><p class="tip">Not captured in this execution. Token usage cannot reconstruct the request. Enable the optional I/O recorder and rerun the benchmark.</p>';
  }
  if(n.llm_response_message!==undefined){
   html+='<h3 class="section-title">Recorded LLM response</h3>'+pre(JSON.stringify(n.llm_response_message,null,2));
  } else {
   html+='<h3 class="section-title">LLM response</h3><p class="tip">Raw model-generated content was not captured in this execution. The separately recorded supervisor reply delivered to the user is available in the green response node.</p>';
  }
  if(n.llm_usage_metadata) html+='<h3 class="section-title">Provider usage metadata</h3>'+pre(JSON.stringify(n.llm_usage_metadata,null,2));
  const related=edges.filter(e=>e.source===id||e.target===id).filter(e=>['invokes_tool','result_in_context'].includes(e.relation));
  if(related.length){
    html+='<h3 class="section-title">Observed exact dependencies</h3>';
    html+='<p class="tip">Derived from exact tool-call IDs, not inferred from text. invokes_tool: inference.tool_calls[].id = tool.tool_call_id. result_in_context: tool.tool_call_id appears in inference.input_tool_call_ids. Context inclusion is not proof of semantic reliance.</p>';
    html+=related.map(e=>row(e.relation,(e.source===id?'to '+(nodes.get(e.target)?.name||e.target):'from '+(nodes.get(e.source)?.name||e.source))+' · '+(e.tool_call_id||''))).join('');
  }
 }else if(n.kind==='tool'){
  title((n.tool_type==='delegation'?'Specialist delegation':'Environment tool'),n.name);
  html+=`<div class="metric-grid">${mini('Latency',dur(n.latency_ms))}${mini('Status',n.status)}</div>`;
  html+=row('Started',time(n.started_at))+row('Completed',time(n.ended_at))+row('Call ID',n.tool_call_id)+row('Run ID',n.run_id);
  if(n.input_trace_id)html+=row('Input trace ID',n.input_trace_id);
  if(n.output_trace_id)html+=row('Output trace ID',n.output_trace_id);
  html+='<h3 class="section-title">Input (recorded excerpt)</h3>'+pre(n.input_excerpt)+'<h3 class="section-title">Output (recorded excerpt)</h3>'+pre(n.output_excerpt);
  if(n.tool_request_full!==undefined)html+='<h3 class="section-title">Recorded full tool input</h3>'+pre(JSON.stringify(n.tool_request_full,null,2));
  if(n.tool_response_full!==undefined)html+='<h3 class="section-title">Recorded full tool output</h3>'+pre(JSON.stringify(n.tool_response_full,null,2));
  const related=edges.filter(e=>(e.source===id||e.target===id)&&['invokes_tool','result_in_context'].includes(e.relation));
  if(related.length){
   html+='<h3 class="section-title">Verified tool-call-ID links</h3><p class="tip">Matched using exact call IDs, not agent names or timestamps.</p>';
   html+=related.map(e=>row(e.relation,(e.source===id?'to '+(nodes.get(e.target)?.name||e.target):'from '+(nodes.get(e.source)?.name||e.source))+' · '+(e.tool_call_id||''))).join('');
  }
 }else if(n.kind==='assistant_response'){
  title('Actual supervisor reply · Round '+n.round,n.name);
  html+='<h3 class="section-title">Delivered response</h3><blockquote>'+esc(n.text)+'</blockquote>';
  const r=DATA.rounds[n.round-1];if(r)html+=row('Associated inference',r.last)+row('Inference end (not delivery time)',time(r.supervisor_last.ended_at));
 }else if(n.kind==='user_message'){
  title('User message · Round '+n.round,n.name);
  html+='<h3 class="section-title">Recorded message</h3><blockquote>'+esc(n.text)+'</blockquote>'+row('Message timestamp','Not recorded in MASEval user trace');
 }else if(n.kind==='task'){
  title('Task entry',n.name);
  html+=row('Task ID',DATA.task_id)+row('Rounds',DATA.rounds.length)+row('Graph nodes',DATA.summary.nodes)+row('Dependency edges',DATA.summary.edges);
 }else{
  title('Conversation completion',n.name);html+='<p>Observed user conversation terminated. No fifth supervisor reply was recorded.</p>';
 }
 setbody(html);
}
function showRound(num){
 document.querySelectorAll('.graph-node').forEach(g=>g.classList.remove('selected'));
 const r=DATA.rounds[num-1];if(!r)return;
 const m=r.metrics; title('Complete round summary','Round '+num);
 const roundInf=r.events.map(id=>nodes.get(id)).filter(n=>n?.kind==='llm_inference');
 const roundModels=new Map();for(const n of roundInf){const model=n.model||'Model not recorded';roundModels.set(model,(roundModels.get(model)||0)+1)}
 let html=modelSummary([...roundModels].map(([name,calls])=>({name,calls})))+metrics(m)+row('Started',time(m.start))+row('Finished',time(m.end))+row('Specialist delegations',m.delegation_count)+row('Environment tools',m.environment_tool_count)+row('Prior results in first supervisor input',r.history_count);
 html+='<h3 class="section-title">User message</h3><blockquote>'+esc(r.user_full)+'</blockquote>';
 html+='<h3 class="section-title">Supervisor response</h3><blockquote>'+esc(r.assistant_full)+'</blockquote>';
 html+='<h3 class="section-title">Agent summary</h3>';
 const byAgent=new Map();r.events.map(id=>nodes.get(id)).filter(n=>n?.kind==='llm_inference').forEach(n=>{
 const a=n.agent_id||n.name; if(!byAgent.has(a))byAgent.set(a,{calls:0,input:0,output:0,latencies:0,models:new Set()});let x=byAgent.get(a);
 x.calls++;x.input+=n.input_tokens||0;x.output+=n.output_tokens||0;x.latencies+=n.latency_ms||0;x.models.add(n.model||'Not recorded');
 });
 html+='<table class="events-table"><thead><tr><th>Agent</th><th>LLM model(s)</th><th>Calls</th><th>In / out</th><th>Sum of call durations</th></tr></thead><tbody>'+
 [...byAgent].map(([a,x])=>`<tr><td>${esc(a)}</td><td>${esc([...x.models].join(', '))}</td><td>${x.calls}</td><td>${fmt(x.input)} / ${fmt(x.output)}</td><td>${dur(x.latencies)}</td></tr>`).join('')+'</tbody></table>';
 html+='<p class="tip">Summed inference latencies are not round elapsed time; concurrent calls overlap.</p>';
 html+='<h3 class="section-title">All model / tool executions (click a row)</h3>'+eventTable(r.events);
 if(r.history.length)html+='<h3 class="section-title">Prior tool results carried into this round</h3>'+pre(r.history.map(h=>'R'+h.round+' · '+h.name+' · '+h.tool_call_id).join('\n'));
 setbody(html);
}
window.showRound=showRound;window.detailNode=detailNode;
document.querySelectorAll('[data-node-id]').forEach(el=>{
 const go=()=>detailNode(el.dataset.nodeId);
 el.addEventListener('click',go);el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}});
});
document.querySelectorAll('[data-round-id]').forEach(el=>{
 const go=()=>showRound(Number(el.dataset.roundId));
 el.addEventListener('click',go);el.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}});
});
document.getElementById('detailBody').addEventListener('click',e=>{
 const el=e.target.closest('[data-event-id]');if(el)detailNode(el.dataset.eventId);
});
const zoom=document.getElementById('zoom');const svg=document.getElementById('dagSvg');
function setZoom(){const z=Number(zoom.value)/100;svg.style.width=(1460*z)+'px';svg.style.height=(svg.viewBox.baseVal.height*z)+'px';document.getElementById('zoomVal').textContent=zoom.value+'%'}
zoom.addEventListener('input',setZoom);setZoom();
const all=DATA.raw_nodes.filter(n=>n.kind==='llm_inference');
const ts=(k)=>all.map(n=>n[k]).filter(v=>typeof v==='number').reduce((a,b)=>a+b,0);
document.getElementById('metrics').innerHTML=`<span class="kpi"><strong>${DATA.rounds.length}</strong> rounds</span><span class="kpi"><strong>${all.length}</strong> LLM inferences</span><span class="kpi"><strong>${DATA.raw_nodes.filter(n=>n.kind==='tool').length}</strong> tool executions</span><span class="kpi"><strong>${fmt(ts('input_tokens'))} / ${fmt(ts('output_tokens'))}</strong> in / out tokens</span><button class="smallbtn" type="button" id="allRounds">View first round details</button>`;
document.getElementById('allRounds').addEventListener('click',()=>showRound(1));
document.getElementById('runLabel').textContent=DATA.task_id;
showRound(1);
</script></body></html>'''.replace('__SVG__',svg).replace('__DATA__',data)


def visualize_conversation_tree(graph, user_messages, output_html, output_svg=None,
                                 output_augmented_json=None, trace_path=None):
    """Write an interactive, standalone HTML graph explorer and optional exports.

    Compatible with existing notebook usage. Model/tool times and tokens are
    taken directly from the provided execution graph; user responses come from
    the MASEval transcript. Pass trace_path for an exported JSON graph; a live
    EvolvingGraphWithTraceRefs exposes graph.trace_path. Trace embedding is
    opt-in. The HTML embeds full messages for offline clicking; keep it private.
    Nothing is inferred from external services.
    """
    dag=build_conversation_dag(graph,user_messages)
    raw=_enrich(dag,graph)
    # Full trace embedding is explicitly opt-in: a long-running benchmark can
    # generate very large HTML reports even though its runtime graph stays small.
    view_raw = _resolve_traces_for_display(raw, trace_path)
    path=Path(output_html);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(_html(dag,view_raw),encoding='utf-8')
    if output_svg:
        p=Path(output_svg);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(_svg(dag),encoding='utf-8')
    if output_augmented_json:
        p=Path(output_augmented_json);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps({k:v for k,v in dag.items() if k not in ('rounds','final_user_text')},indent=2,ensure_ascii=False),encoding='utf-8')
    return path
