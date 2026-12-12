"""Separate 2048-token sensitivity campaign; never mutate Stage 37/37A data."""
from __future__ import annotations
import csv
import math
import os
from pathlib import Path
from statistics import mean, median
from uuid import uuid4
from .stage37_protocol import (POLICIES, DOMAINS, HELDOUT_IDS, make_schedule,
                               accepted_row, read_json, digest, atomic_json)

KEYS = ('domain', 'task_id', 'policy', 'repeat')
TASKS = ('task-000009', 'task-000016')
SOURCE_ID = 'final_v1_r1'
RECOVERY_ID = 'output2048_travel_r1'
SOURCE_MANIFEST_SHA = '9a62f2c06e9dd7c1f711547f6f8af617d3a54d8fbab9b6ec3fd0459fbc3b2c42'
SOURCE_CAPS = {('travel','task-000009','C26',1), ('travel','task-000016','always_llm',1)}
METRICS = ('overall_gsr','overall_partial_gsr','completion_adjusted_overall_gsr',
           'completion_adjusted_overall_partial_gsr','workflow_execution_ms',
           'total_scenario_benchmark_ms','estimated_agent_api_cost_usd',
           'inference_count','returned_inference_count','slm_count','llm_count',
           'tool_call_count','slm_offload_ratio','graph_and_router_work_ms_sum',
           'pre_inference_routing_ms_sum')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(row):
    return tuple(row[k] if k != 'repeat' else int(row[k]) for k in KEYS)


def recovery_schedule():
    # Preserve original relative policy order for each selected task.
    return [r for r in make_schedule({d:list(HELDOUT_IDS) for d in DOMAINS},1)
            if r['domain']=='travel' and r['task_id'] in TASKS]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def equal_value(value, csv_value):
    if value is None:
        return csv_value in (None, '')
    if isinstance(value, bool):
        return str(csv_value).lower() == str(value).lower()
    if isinstance(value, (int,float)):
        try:
            return math.isclose(value, float(csv_value), rel_tol=1e-9, abs_tol=1e-10)
        except (ValueError,TypeError):
            return False
    return str(value)==str(csv_value)


def checked_rows(root, schedule):
    rows=[]
    for k in schedule:
        r=accepted_row(root,k)
        require(r is not None, f'Missing accepted result: {k}')
        rows.append(r)
    require(len({key(r) for r in rows})==len(rows), 'Duplicate accepted keys')
    return rows


def load_source(repo):
    repo=Path(repo)
    root=repo/'results'/'stage37_final_evaluation'/SOURCE_ID
    audit=repo/'results'/'stage37a_audit'/SOURCE_ID
    manifest_path=root/'experiment_manifest.json'
    sha=digest(manifest_path)
    require(sha==SOURCE_MANIFEST_SHA, 'Stage 37 source manifest differs from audited campaign')
    m=read_json(manifest_path)
    require(m['max_output_tokens']==1024 and m['repeats']==1, 'Source design changed')
    require(m['schedule']==make_schedule({d:list(HELDOUT_IDS) for d in DOMAINS},1), 'Source schedule changed')
    report=read_json(audit/'audit_report.json')
    require(report['status'] in ('PASS','PASS_WITH_REVIEW_FLAGS') and report['accepted_audited']==200
            and report['source_manifest_sha256']==sha and not report['issue_counts'].get('BLOCKER',0), 'Source audit not passed')
    rows=checked_rows(root,m['schedule'])
    require({key(r) for r in rows if r['evaluation_outcome']=='output_limit'}==SOURCE_CAPS, 'Unexpected source cap outcomes')
    audited=read_csv(audit/'audited_workflow_summary.csv')
    lookup={key(r):r for r in audited}
    require(len(audited)==len(lookup)==200 and set(lookup)=={key(r) for r in rows}, 'Audit table coverage differs')
    for r in rows:
        a=lookup[key(r)]
        for field,v in r.items():
            if field=='result_directory':
                require(str(v).replace('\\','/')==str(a.get(field)).replace('\\','/'), f'Audit path differs: {key(r)}')
            else:
                require(equal_value(v,a.get(field)), f'Audit value differs: {key(r)} {field}')
    provenance={'source_campaign':SOURCE_ID,'source_manifest_sha256':sha,
                'source_audit_report_sha256':digest(audit/'audit_report.json'),
                'source_audited_workflow_sha256':digest(audit/'audited_workflow_summary.csv')}
    return m,rows,provenance


def recovery_manifest(original, current, provenance):
    # Current contains the runtime's independently measured configuration.
    # Only the experimental factor and campaign scope may differ.
    allowed={'stage','tasks','schedule','max_output_tokens','notes'}
    require(set(current)==set(original), 'Manifest schema differs from Stage 37')
    for field in set(original)-allowed:
        require(current[field]==original[field], f'Configuration mismatch: {field}; restore original settings/environment')
    require(current['max_output_tokens']==2048, 'Recovery cap must be 2048')
    require(current['schedule']==recovery_schedule(), 'Recovery must run exactly the twenty balanced slots')
    require(current['tasks']=={'travel':list(TASKS),'mortgage':[]}, 'Recovery task scope mismatch')
    return dict(current, recovery_protocol_sha256=digest(Path(__file__)), **provenance)


def tagged(row, cap, source):
    r=dict(row, max_output_tokens=cap, source_campaign=source)
    # Paths are relative to results/, not to the mixed output directory.
    stage='stage37_final_evaluation' if cap==1024 else 'stage37b_output_recovery'
    r['source_result_directory']='/'.join((stage,source,str(row['result_directory']).replace('\\','/')))
    return r


def build_datasets(original, recovered):
    src={key(r):r for r in original}; rec={key(r):r for r in recovered}
    expected={key(r) for r in recovery_schedule()}
    all_expected={key(r) for r in make_schedule({d:list(HELDOUT_IDS) for d in DOMAINS},1)}
    require(len(original)==len(src)==200 and set(src)==all_expected,'Original cohort must contain all 200 slots')
    require(len(recovered)==len(rec)==20 and set(rec)==expected,'Recovery cohort must contain all 20 slots')
    require(all(r['evaluation_outcome'] in ('scored','output_limit') for r in original+recovered), 'Nonterminal outcome')
    mixed=[tagged(rec[key(r)],2048,RECOVERY_ID) if key(r) in expected else tagged(r,1024,SOURCE_ID) for r in original]
    pairs=[]
    for k in recovery_schedule():
        a,b=src[key(k)],rec[key(k)]
        row=dict(k, original_outcome=a['evaluation_outcome'], recovery_outcome=b['evaluation_outcome'],
                 original_attempt=a['attempt'],recovery_attempt=b['attempt'])
        for metric in METRICS:
            x,y=a.get(metric),b.get(metric)
            row[metric+'_1024']=x; row[metric+'_2048']=y
            row[metric+'_delta']=y-x if x is not None and y is not None else None
        pairs.append(row)
    return mixed,pairs


def policy_summary(rows, dataset):
    out=[]
    for domain in ('travel','mortgage','combined'):
        for policy in POLICIES:
            group=[r for r in rows if r['policy']==policy and (domain=='combined' or r['domain']==domain)]
            if not group: continue
            row=dict(dataset=dataset,domain=domain,policy=policy,n=len(group),
                     scored=sum(r['evaluation_outcome']=='scored' for r in group),
                     output_limit=sum(r['evaluation_outcome']=='output_limit' for r in group))
            for metric in METRICS:
                values=[r[metric] for r in group if r.get(metric) is not None]
                row[metric+'_n']=len(values); row[metric+'_mean']=mean(values) if values else None
            row['workflow_execution_ms_median']=median(r['workflow_execution_ms'] for r in group)
            n=sum(r['returned_inference_count'] for r in group)
            row['slm_offload_micro']=sum(r['slm_count'] for r in group)/n if n else None
            out.append(row)
    return out


def write_csv(path, rows):
    path=Path(path); tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    fields=list(dict.fromkeys(k for r in rows for k in r))
    try:
        with tmp.open('x',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def publish_comparison(root, original, recovered, provenance):
    mixed,pairs=build_datasets(original,recovered)
    root=Path(root); out=root/'comparison'; out.mkdir(exist_ok=True)
    (out/'comparison_manifest.json').unlink(missing_ok=True)
    recovery=[tagged(r,2048,RECOVERY_ID) for r in recovered]
    original_subset=[tagged(r,1024,SOURCE_ID) for r in original if key(r) in {key(k) for k in recovery_schedule()}]
    outputs={'paired_scenario_comparison.csv':pairs,'recovery_workflow_summary.csv':recovery,
             'mixed_sensitivity_workflow_summary.csv':mixed,
             'sensitivity_policy_summary.csv':policy_summary(original_subset,'matched_1024')+policy_summary(recovery,'matched_2048')+
                policy_summary(original,'primary_1024')+policy_summary(mixed,'mixed_sensitivity')}
    for name,rows in outputs.items(): write_csv(out/name,rows)
    atomic_json(out/'comparison_manifest.json',dict(**provenance,recovery_manifest_sha256=digest(root/'experiment_manifest.json'),
        original_rows=200,recovery_rows=20,mixed_rows=200,replaced_rows=20,
        original_cap_failures=2,recovery_cap_failures=sum(r['evaluation_outcome']=='output_limit' for r in recovered),
        note='Post-hoc targeted sensitivity study; original 1024 campaign remains primary. Mixed cap dataset is not a uniform 2048 experiment. One run per slot, stochastic simulations; differences are not causal estimates.',
        files={name:digest(out/name) for name in outputs}))
    return pairs,mixed,outputs['sensitivity_policy_summary.csv']
