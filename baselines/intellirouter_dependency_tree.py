"""IntelliRouter top-down task dependency DAG visualizer.

Reads an EvolvingExecutionGraph instance, its export dict, or an exported JSON file.
Produces self-contained offline HTML/SVG, without external libraries or graph layout
binaries. The display is an intentionally tree-LIKE projection of a causal DAG:
branches can rejoin, and cross-round context edges are shown without duplicating
past tool results into artificial new executions.

The view is NOT a replacement for the underlying event graph. UI grouping nodes
(e.g. task, round) are explicitly marked conceptual. Exact evidence is retained.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path
import json
import textwrap

W = 1400
C = 700


def _load(source):
    if hasattr(source, 'export') and callable(source.export):
        return source.export()
    if isinstance(source, (str, Path)):
        return json.loads(Path(source).read_text(encoding='utf-8'))
    if isinstance(source, dict):
        return source
    raise TypeError('Pass raw graph instance, JSON export dict, or .json path')


def _short(v, limit=120):
    s = ' '.join(str(v or '').split())
    return s if len(s) <= limit else s[:limit-1].rstrip() + '…'


def _ts(n):
    return (n.get('started_at', ''), n.get('run_id',''))


def _pretty_agent(n):
    return n.replace('_agent','').replace('_',' ').title() if n else ''


def _svgtext(x,y,text,cls='',anchor='middle'):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{escape(str(text))}</text>'


def _round_of(raw):
    nodes = raw['nodes']; by = {n['run_id']: n for n in nodes}
    if len(nodes) != len(by):
        raise ValueError('Duplicate node run IDs')
    roots = sorted((n for n in nodes if n.get('parent_run_id') is None), key=_ts)
    root_idx = {n['run_id']:i+1 for i,n in enumerate(roots)}
    def ancestry(n):
        arr=[]; seen={n['run_id']}
        p=n.get('parent_run_id')
        while p:
            if p in seen or p not in by:
                raise ValueError('Invalid parent cycle / missing parent')
            seen.add(p); arr.append(by[p]); p=by[p].get('parent_run_id')
        return arr
    round_for = {}; delegation_for={}
    for n in nodes:
        anc=ancestry(n)
        root=anc[-1] if anc else n
        round_for[n['run_id']]=root_idx[root['run_id']]
        closest=next((a for a in anc if a.get('kind')=='tool' and a.get('tool_type')=='delegation'),None)
        delegation_for[n['run_id']]=closest['run_id'] if closest else None
    return by,roots,round_for,delegation_for


def build_tree_data(source):
    raw=_load(source)
    by,roots,round_for,delegation_for=_round_of(raw)
    edges=raw['edges']; snap=raw.get('pre_inference',{})
    invocations={e['target']:e for e in edges if e['relation']=='invokes_tool'}
    results={(e['source'],e['target']):e for e in edges if e['relation']=='result_in_context'}
    round_link={(round_for[e['source']],round_for[e['target']]) for e in edges if e['relation']=='next_user_round'}

    for e in edges:
        if e['source'] not in by or e['target'] not in by:
            raise ValueError('Edge references unknown node')

    data=[]
    for rno,root in enumerate(roots,1):
        group=[n for n in raw['nodes'] if round_for[n['run_id']]==rno]
        inf=sorted((n for n in group if n['kind']=='llm_inference'),key=_ts)
        sup=[n for n in inf if delegation_for[n['run_id']] is None]
        if not sup:raise ValueError(f'No supervisor inference for round {rno}')
        delegates=sorted((n for n in group if n['kind']=='tool' and n.get('tool_type')=='delegation'),key=_ts)
        if len(delegates)>3:
            raise ValueError('Overview currently supports at most 3 simultaneous delegations per round; use round detail instead')
        first,last=sup[0],sup[-1]
        first_snap=snap.get(first['run_id'],{})
        user=first_snap.get('latest_human_message','')
        detail=[]
        for d in delegates:
            events=sorted((n for n in group if delegation_for[n['run_id']]==d['run_id'] and n['kind'] in ('llm_inference','tool')),key=_ts)
            receiving=[n for n in sup if (d['run_id'],n['run_id']) in results]
            call=invocations.get(d['run_id'])
            requested_by=by[call['source']] if call else None
            if requested_by:
                if not any(c.get('id')==d.get('tool_call_id') for c in requested_by.get('tool_calls',[])):
                    raise ValueError('Exact invocation ID mismatch')
            detail.append({
                'id': d['run_id'], 'name': d['name'], 'input':d.get('input_excerpt'),
                'output':d.get('output_excerpt'), 'tool_call_id':d.get('tool_call_id'),
                'request_source':requested_by['run_id'] if requested_by else None,
                'request_is_round_first':requested_by is not None and requested_by['run_id']==first['run_id'],
                'returned_to_last':any(n['run_id']==last['run_id'] for n in receiving),
                'returned_to': [n['run_id'] for n in receiving],
                'start':d['started_at'],
                'inference_count':sum(n['kind']=='llm_inference' for n in events),
                'tools':[n['name'] for n in events if n['kind']=='tool'],
                'events':[{'id':n['run_id'], 'kind':n['kind'], 'name':n['name'],
                           'agent':n.get('agent_id'), 'tool_call_id':n.get('tool_call_id'),
                           'requests':[c['id'] for c in n.get('tool_calls',[])],
                           'tokens':(n.get('input_tokens'),n.get('output_tokens')),
                           'input_ids':n.get('input_tool_call_ids',[]),
                           'status':n.get('status'), 'started_at':n.get('started_at'),
                           'latency_ms':n.get('latency_ms'),
                           'in_context_from':[by[e['source']]['name'] for e in edges if e['relation']=='result_in_context' and e['target']==n['run_id'] and e['source'] in by],
                           } for n in events],
            })
        # Historical tool results present in the FIRST supervisor call of the next round.
        history=[]
        for tid in first.get('input_tool_call_ids',[]):
            matches=[n for n in raw['nodes'] if n['kind']=='tool' and n.get('tool_call_id')==tid]
            for n in matches:
                if round_for[n['run_id']] < rno and (n['run_id'],first['run_id']) in results:
                    history.append({'round':round_for[n['run_id']], 'name':n['name'], 'id':n['run_id'], 'tool_call_id':tid})
        data.append({
          'round':rno,'root_id':root['run_id'], 'first':first['run_id'],'last':last['run_id'],
          'supervisor_count':len(sup), 'user':user,
          'inferences':len(inf), 'tools':sum(n['kind']=='tool' for n in group),
          'delegations':detail,
          'history':history, 'history_count':len(history),
          'continued': (rno-1,rno) in round_link if rno>1 else False,
          'same_round_sup_ids':[n['run_id'] for n in sup],
          'last_consumes':len(last.get('input_tool_call_ids',[])),
        })
    return {'task_id':raw.get('task_id','unknown'),
            'rounds':data,
            'counts':{'nodes':len(raw['nodes']), 'inferences':sum(n['kind']=='llm_inference' for n in raw['nodes']),
                      'tools':sum(n['kind']=='tool' for n in raw['nodes']),
                      'invocations':len(invocations),'results':len(results),'roots':len(roots)},
            'round_links':sorted(round_link)}


def _card(x,y,w,h,heading,lines,variant='super',title='',onclick=None):
    colors={'super':('#e9f0ff','#5674b3'),'location':('#e5f7f3','#16a090'),
            'weather':('#e8f2ff','#4590cc'),'restaurant':('#fff5e4','#d69b3f'),
            'root':('#1e3255','#1e3255'),'done':('#e9f5ee','#419269'),
            'context':('#f3effb','#8765ac')}
    fill,stroke=colors.get(variant,colors['super']);ink='#fff' if variant=='root' else '#152744'
    cls=' clickable' if onclick else ''
    click=f' onclick="{escape(onclick,quote=True)}"' if onclick else ''
    a=[f'<g class="node{cls}"{click}>',f'<rect x="{x-w/2}" y="{y}" width="{w}" height="{h}" rx="15" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>']
    if title:a.append('<title>'+escape(title)+'</title>')
    a.append(f'<text x="{x}" y="{y+28}" text-anchor="middle" fill="{ink}" font-size="17" font-weight="700">{escape(heading)}</text>')
    for i,line in enumerate(lines):
        a.append(f'<text x="{x}" y="{y+52+i*22}" text-anchor="middle" fill="{ink if variant=="root" else "#516078"}" font-size="13">{escape(_short(line,70))}</text>')
    a.append('</g>');return '\n'.join(a)


def _edge(x1,y1,x2,y2,kind,label='',hint=''):
    dy=max(25,(y2-y1)*0.42)
    colors={'calls':('#267c9d',''), 'returns':('#16806d',''),
            'turn':('#8765ac','stroke-dasharray="8 5"'), 'struct':('#8aa0b5','stroke-dasharray="5 5"')}
    col,dash=colors.get(kind,colors['calls'])
    path=(f'M{x1},{y1} C{x1},{y1+dy} {x2},{y2-dy} {x2},{y2}')
    s=f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.4" {dash} marker-end="url(#arr-{kind})">'
    if hint: s+='<title>'+escape(hint)+'</title>'
    s+='</path>'
    if label:
        mx=(x1+x2)/2;my=(y1+y2)/2-5
        s+=_svgtext(mx,my,label,'edge-label')
    return s


def _main_svg(D):
    rounds=D['rounds']; h=160+len(rounds)*590+50
    out=[f'<svg id="treeSvg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" role="img" aria-label="Top-down rooted dependency graph">',
         '<defs>']
    for k,col in [('calls','#267c9d'),('returns','#16806d'),('turn','#8765ac'),('struct','#8aa0b5')]:
        out.append(f'<marker id="arr-{k}" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="{col}"/></marker>')
    out.append('</defs>')
    out.append(_card(C,26,440,76,'USER TASK', [D['task_id']+'  •  one continuous workflow'],variant='root'))
    for i,r in enumerate(rounds):
        base=165+i*590
        out.append(f'<rect x="50" y="{base-20}" width="1300" height="525" rx="18" fill="{("#f8faff" if i%2==0 else "#fffefd")}" stroke="#d9e2ec"/>')
        out.append(_svgtext(75,base+9,f'ROUND {i+1}', 'round-label',anchor='start'))
        out.append(_svgtext(75,base+32,'User: '+_short(r['user'],130),'round-user',anchor='start'))
        sy=base+62; sup_h=76
        firstlabel='Supervisor decision' if r['first']!=r['last'] else 'Supervisor inference'
        out.append(_card(C,sy,380,sup_h,firstlabel, [f'TravelAgent  ·  {r["supervisor_count"]} calls in round'],
                         'super',title='Inference '+r['first'],onclick=f'showRound({i})'))
        if i==0:
            out.append(_edge(C,102,C,sy,'struct','', 'Visual task entry; not an execution trace node'))
        else:
            py=165+(i-1)*590+433+78
            out.append(_edge(C,py,C,sy,'turn','', 'Observed next_user_round + previous tool result context; user follow-up at new round'))
            label=f'Conversation continues  •  {r["history_count"]} previous tool results in Round {i+1} input'
            out.append(f'<rect x="{C-260}" y="{base-47}" width="520" height="23" rx="11" fill="#fff" stroke="#dbcfeb"/>')
            out.append(_svgtext(C,base-31,label,'turn-label'))
        dests=r['delegations']
        xcenters={0:[],1:[C],2:[345,1055],3:[250,700,1150]}[len(dests)]
        for j,d in enumerate(dests):
            x=xcenters[j];bh=186;by=base+189
            v='weather' if 'weather' in d['name'].lower() else 'location' if 'location' in d['name'].lower() else 'restaurant'
            tools=d['tools']
            desc=(' → '.join(tools) if tools else 'No environment-tool call')
            lines=[f'{d["inference_count"]} LLM inferences  ·  {len(tools)} environment tools',
                   _short(desc,53), _short(d['input'],62)]
            out.append(_card(x,by,490 if len(dests)<3 else 400,bh,d['name'],lines, v,
                             title=(f'Observed tool invocation: {d["tool_call_id"]}\n'+str(d['output'])),onclick=f'showRound({i})'))
            out.append(_edge(C,sy+sup_h,x,by,'calls' if d['request_is_round_first'] else 'struct','',
                             'Exact invokes_tool call ID '+str(d['tool_call_id']) if d['request_is_round_first'] else 'Display-only; requesting supervisor inference is different from round entry'))
            if d['returned_to_last']:
                out.append(_edge(x,by+bh,C,base+433,'returns','',
                                 'Exact result_in_context: delegation output included in subsequent supervisor inference'))
            else:
                out.append(_edge(x,by+bh,C,base+433,'struct','',
                                 'Layout/round grouping only; no direct return-to-final model input verified'))
        out.append(_card(C,base+433,390,78,'Supervisor synthesizes results',
                         [f'LLM output  ·  {r["last_consumes"]} tool results in input'], 'super',
                         title='Inference '+r['last'],onclick=f'showRound({i})'))
        if not dests:out.append(_edge(C,sy+sup_h,C,base+433,'struct','', 'Same-round continuation'))
    bottom=165+(len(rounds)-1)*590+433+78
    out.append(_edge(C,bottom,C,bottom+42,'struct','', 'Display-only end node'))
    out.append(_card(C,bottom+43,380,70,'WORKFLOW COMPLETE',['Recorded execution ends'], 'done'))
    out.append('</svg>')
    return '\n'.join(out)


def _html(D):
    svg=_main_svg(D)
    jsdata=json.dumps(D,ensure_ascii=False).replace('</','<\\/')
    template=r'''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>IntelliRouter · Rooted dependency DAG</title>
<style>
:root {--ink:#1a2b46;--muted:#5d6b7e;--border:#d9e2ec;--bg:#f4f7fb}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 Inter,Segoe UI,Arial,sans-serif;color:var(--ink);background:var(--bg)}
header{background:#172b4b;color:#fff;padding:22px max(28px,calc((100vw - 1450px)/2));display:flex;justify-content:space-between;align-items:center;gap:25px}h1{margin:0;font-size:24px}header p{margin:6px 0 0;color:#b9cbe1}main{max-width:1500px;margin:auto;padding:20px 28px 50px}
.metrics{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:16px}.metric{background:white;border:1px solid var(--border);border-radius:12px;padding:12px 17px;min-width:150px}.metric b{font-size:21px;display:block}.metric small{color:var(--muted)}
.notice{background:white;border:1px solid var(--border);border-radius:10px;padding:13px 16px;margin:14px 0;color:var(--muted)}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:16px 0}.controls button{background:#fff;border:1px solid #cdd8e6;border-radius:8px;padding:9px 13px;cursor:pointer;color:var(--ink);font:inherit}.controls button.active{background:#274b78;color:white}.controls label{margin-left:auto}
.panel{background:#fff;border:1px solid #dce4ed;border-radius:14px;padding:16px;box-shadow:0 4px 16px #2038580a}.diagram{overflow:auto;max-height:calc(100vh - 140px);border:1px solid #e2e8f0;border-radius:12px;background:#fff;text-align:center}.diagram svg{display:block;margin:auto;max-width:none;font-family:inherit}
.node.clickable{cursor:pointer}.node.clickable:hover rect{stroke-width:3;filter:drop-shadow(0 2px 4px #0c20313c)}
.edge-label{fill:#516078;font-size:12px}.turn-label{fill:#765394;font-size:12px;font-weight:600}.round-label{fill:#172b4b;font-size:19px;font-weight:800}.round-user{fill:#5b6472;font-size:12px}
.legend{display:flex;gap:17px;flex-wrap:wrap;margin:10px 0;color:var(--muted);font-size:13px}.key{display:inline-block;width:26px;height:0;border-top:3px solid;vertical-align:middle;margin-right:5px}.key.dashed{border-top-style:dashed}
section.tab{display:none}section.tab.active{display:block}h2{font-size:19px;margin:0 0 10px}.small{font-size:13px;color:var(--muted)}
.round-picker{display:flex;gap:8px;margin:14px 0;flex-wrap:wrap}.round-picker button{padding:8px 13px;border:1px solid #cdd8e6;border-radius:9px;background:#fff;cursor:pointer}.round-picker button.active{background:#274b78;color:white}
.detailgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:12px}.detailcard{border:1px solid var(--border);padding:15px;border-radius:10px;min-width:0}.detailcard h3{margin:0 0 8px}.events{margin:10px 0 15px;padding:3px 8px}.event{margin:7px 0;padding:11px 12px;border:1px solid #d4dfeb;border-radius:10px;background:#f9fbfe}.event.tool{background:#eaf8f4;border-color:#b5dfd2}.event.llm_inference{background:#edf3ff;border-color:#b6c7eb}.mini-edge{text-align:center;font-size:12px;color:#315a82;font-weight:600;line-height:1.4}.mini-edge .down{display:block;font-size:19px;line-height:1.2}.mini-edge.structural{color:#8b94a2;font-weight:400}
code{background:#edf2f7;padding:1px 5px;border-radius:3px;font-size:12px;overflow-wrap:anywhere}.pill{display:inline-block;background:#f1edf9;color:#6c4996;border-radius:15px;padding:3px 8px;font-size:12px;margin:3px 0}
.context{background:#f6f0fc;border:1px solid #e1d2f3;border-radius:9px;padding:12px 15px;margin:13px 0}
summary{cursor:pointer;font-weight:600}.audit{overflow:auto;max-height:500px}table{width:100%;border-collapse:collapse}td,th{padding:8px 10px;border-bottom:1px solid #e5eaf0;text-align:left;font-size:13px}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f7f9fc;padding:12px;border-radius:7px}a{color:#2d609b}
</style></head><body>
<header><div><h1>IntelliRouter · Rooted dependency DAG</h1><p>One task → sequential rounds → concurrent specialist branches → supervisor results</p></div><div id="taskid"></div></header>
<main><div class="metrics" id="metrics"></div>
<div class="notice"><b>Reading this graph:</b> top to bottom. Each round begins with a supervisor decision, fans out to real specialist delegations, then converges when the supervisor receives the outputs. The purple cross-round arrow connects the <b>previous supervisor inference to the next one</b>, using the observed conversation-continuation relationship. Historical tool results retained in the next inference are counted on that link. The view is tree-like, but the underlying model is a DAG because branches rejoin.</div>
<div class="controls"><button class="active" data-tab="overview">Rooted DAG</button><button data-tab="detail">Detailed dependencies</button><button data-tab="audit">Evidence &amp; caveats</button><label>Zoom <input id="zoom" type="range" min="45" max="130" value="100"/> <span id="zoomv">100%</span></label></div>
<section id="overview" class="tab active"><div class="panel"><div class="legend"><span><i class="key" style="border-color:#267c9d"></i>Exact model → tool request</span><span><i class="key" style="border-color:#16806d"></i>Exact tool result in supervisor input</span><span><i class="key dashed" style="border-color:#8765ac"></i>Observed conversation continuation</span><span><i class="key dashed" style="border-color:#8aa0b5"></i>Display-only grouping</span></div><div class="diagram" id="diagram">__SVG__</div></div><p class="small">Click a branch or supervisor node to inspect its detailed sequence. Repeated calls within a delegation are aggregated into one branch node in this view; no runtime records are discarded.</p></section>
<section id="detail" class="tab"><h2>Actual model and tool events inside each branch</h2><div class="round-picker" id="picker"></div><div id="details"></div></section>
<section id="audit" class="tab"><h2>What the underlying trace proves</h2><div class="panel"><div id="evidence"></div></div></section>
</main>
<script id="d" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('d').textContent),esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const brief=(x,n=190)=>String(x??'').length>n?String(x).slice(0,n-1)+'…':String(x??'');
let roundIndex=0;
const T={overview:document.getElementById('overview'),detail:document.getElementById('detail'),audit:document.getElementById('audit')};
function tab(which){for(const [k,v] of Object.entries(T))v.classList.toggle('active',k===which);document.querySelectorAll('[data-tab]').forEach(b=>b.classList.toggle('active',b.dataset.tab===which));}
document.querySelectorAll('[data-tab]').forEach(b=>b.onclick=()=>tab(b.dataset.tab));
document.getElementById('taskid').textContent=D.task_id;
let c=D.counts;
document.getElementById('metrics').innerHTML=[['Rounds',D.rounds.length],['LLM inferences',c.inferences],['Tool/delegation calls',c.tools],['Exact invoke links',c.invocations],['Exact result-context links',c.results]].map(([k,v])=>`<div class="metric"><b>${v}</b><small>${k}</small></div>`).join('');
const svg=document.getElementById('treeSvg');
function setZoom(){let v=+document.getElementById('zoom').value;svg.style.width=(1400*v/100)+'px';svg.style.height=(svg.viewBox.baseVal.height*v/100)+'px';document.getElementById('zoomv').textContent=v+'%';}
document.getElementById('zoom').oninput=setZoom;setZoom();
const picker=document.getElementById('picker');
picker.innerHTML=D.rounds.map((r,i)=>`<button onclick="showRound(${i})">Round ${i+1}</button>`).join('');
function showRound(i){roundIndex=i;tab('detail');document.querySelectorAll('#picker button').forEach((b,k)=>b.classList.toggle('active',k===i));
 const r=D.rounds[i];let carry=r.history.length?`<div class="context"><b>Observed carry-over from earlier rounds</b><div>${r.history.map(x=>`<span class="pill">Round ${x.round}: ${esc(x.name)}</span>`).join('')}</div><small>These exact previous tool results were in the first supervisor inference's input.</small></div>`:'<div class="context"><b>No prior tool results in this first inference.</b></div>';
 let branches=r.delegations.map(d=>`<article class="detailcard"><h3>${esc(d.name)}</h3><p class="small">Requested by exact inference ID: <code>${esc(d.request_source)}</code><br>Tool-call ID: <code>${esc(d.tool_call_id)}</code><br>Returned to final supervisor: <b>${d.returned_to_last?'Yes (exact result_in_context)':'Not demonstrated'}</b></p><p><b>Delegation request:</b> ${esc(d.input)}</p><div class="events">${d.events.map((e,k)=>{let prev=d.events[k-1];let relation=''; if(prev){if(prev.kind==='llm_inference'&&e.kind==='tool'&&prev.requests.includes(e.tool_call_id))relation='invokes_tool · exact tool-call ID';else if(prev.kind==='tool'&&e.kind==='llm_inference'&&e.input_ids.includes(prev.tool_call_id))relation='result_in_context · exact tool-call ID';else relation='execution order only';}return `${prev?`<div class="mini-edge ${relation==='execution order only'?'structural':''}"><span class="down">↓</span>${esc(relation)}</div>`:''}<div class="event ${e.kind}"><b>${e.kind==='llm_inference'?'LLM inference · '+esc(e.agent):'Tool · '+esc(e.name)}</b><br><small>${e.kind==='llm_inference'?`Input / output tokens: ${e.tokens[0]??'?'} / ${e.tokens[1]??'?'}`:`Exact tool ID: ${esc(e.tool_call_id)}`} · ${esc(e.status||'')} · ${Math.round(e.latency_ms||0)}ms</small>${e.in_context_from.length?`<br><small>Contains results: ${esc(e.in_context_from.join(', '))}</small>`:''}</div>`}).join('')}</div><details><summary>Specialist returned</summary><p>${esc(d.output)}</p></details></article>`).join('');
 document.getElementById('details').innerHTML=`<div class="panel"><h2>Round ${r.round}: supervisor → specialists → supervisor</h2><p><b>User follow-up:</b> ${esc(r.user)}</p><div class="small">Supervisor first: <code>${esc(r.first)}</code><br>Supervisor last: <code>${esc(r.last)}</code></div>${carry}<div class="detailgrid">${branches}</div>${i>0?'<p class="small">Round-to-round continuity is recorded separately as <code>next_user_round</code>. A carry-over result is additionally proved by its exact tool-call ID in the next inference.</p>':''}</div>`;
}
showRound(0);tab('overview');
let hist=D.rounds.slice(1).map(r=>`<tr><td>R${r.round-1} → R${r.round}</td><td>${r.continued?'Yes':'Missing'}</td><td>${r.history_count}</td><td>${esc(r.history.map(x=>'R'+x.round+' '+x.name).join(', '))}</td></tr>`).join('');
document.getElementById('evidence').innerHTML=`<h3>Cross-round continuity, verified against your trace</h3><table><thead><tr><th>Handoff</th><th>next_user_round edge</th><th>Earlier tool results in next supervisor input</th><th>Evidence</th></tr></thead><tbody>${hist}</tbody></table><h3>Dependency evidence</h3><p><b>Blue arrows:</b> exact <code>invokes_tool</code> records. <b>Green arrows:</b> exact <code>result_in_context</code> relations from specialist delegation to the next supervisor inference. <b>Purple arrows:</b> recorded <code>next_user_round</code> continuation.</p><p>The tool-result edges mean <i>was present in the next inference's input</i>, not that the model necessarily used it. The model outputs themselves are not fully recorded in this JSON; the next-round link is supported by the recorded continuation and checkpointed conversation, but we do not claim a text-level proof of dependence on every sentence.</p><p>For clarity the main DAG suppresses repeated links from the same historical tool to every later prompt. They remain present in the raw execution graph. Non-tool prior conversation messages are not fully captured in this JSON.</p>`;
</script></body></html>'''
    return template.replace('__SVG__',svg).replace('__DATA__',jsdata)


def visualize_dependency_tree(source, output_html, output_svg=None):
    """Render top-down rooted DAG from an existing raw graph (no LLM calls)."""
    D=build_tree_data(source)
    p=Path(output_html);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(_html(D),encoding='utf-8')
    if output_svg:
        s=Path(output_svg);s.parent.mkdir(parents=True,exist_ok=True)
        s.write_text(_main_svg(D),encoding='utf-8')
    return p


if __name__=='__main__':
    import sys
    if len(sys.argv)<3:
        raise SystemExit('Usage: python intellirouter_dependency_tree.py <input.json> <output.html> [output.svg]')
    print(visualize_dependency_tree(sys.argv[1],sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None))
