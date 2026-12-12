"""Targeted 4096-token diagnostics for the three Stage37E cap failures.
Never replace an accepted result or use targeted reruns as unbiased performance data.
"""
from pathlib import Path
from .stage37_protocol import digest, read_json, atomic_json, slot_path
from .stage37b_recovery import key, require, METRICS, write_csv, read_csv, equal_value
from .stage37d_thresholds import BALANCED, LEARNED, checked_accepted
from . import stage37e_balanced_recovery as e

STAGE='stage37f_targeted_output_recovery'
CAMPAIGN='balanced_output4096_failed_r1'
TASKS=e.TASKS
TARGETS={('travel','task-000010','F19',1),('travel','task-000016','C19',1),('travel','task-000016','C21',1)}
POLICIES=tuple(p for p in LEARNED if p in {k[2] for k in TARGETS})


def schedule():
    return [r for r in e.schedule() if key(r) in TARGETS]


def load_recovery_source(repo):
    root=Path(repo)/'results'/e.STAGE/e.CAMPAIGN
    mp=root/'experiment_manifest.json'; m=read_json(mp)
    require(m['stage']=='37e_balanced_output2048_recovery_v1' and m['threshold_profile']=='balanced'
            and m['thresholds']==BALANCED and m['max_output_tokens']==2048 and m['schedule']==e.schedule(), 'Wrong Stage37E source')
    rows=[checked_accepted(root,k) for k in e.schedule()]
    require(all(r is not None for r in rows),'Stage37E source incomplete')
    require({key(r) for r in rows if r['evaluation_outcome']=='output_limit'}==TARGETS,'Stage37E failure set changed')
    summary=root/'workflow_summary.csv'; table=read_csv(summary); lookup={key(r):r for r in table}
    require(len(table)==len(lookup)==16 and set(lookup)=={key(r) for r in rows},'Stage37E summary coverage mismatch')
    for r in rows:
        for field,v in r.items():
            a=lookup[key(r)].get(field)
            ok=(str(v).replace('\\','/')==str(a).replace('\\','/')) if field=='result_directory' else equal_value(v,a)
            require(ok,f'Stage37E summary mismatch: {key(r)} {field}')
    provenance=dict(targeted_source_campaign=e.CAMPAIGN,targeted_source_manifest_sha256=digest(mp),
                    targeted_source_workflow_sha256=digest(summary),
                    targeted_source_accepted_markers={'/'.join(map(str,key(k))):digest(slot_path(root,k)/'accepted.json') for k in e.schedule()})
    return m,rows,provenance


def recovery_manifest(original,current,balanced_manifest,balanced_provenance,primary_provenance,calibration,source,provenance):
    require(current['stage']=='37f_targeted_output4096_recovery_v1' and current['max_output_tokens']==4096
            and current['schedule']==schedule() and current['tasks']=={'travel':list(TASKS),'mortgage':[]}
            and current['policies']==list(POLICIES),'Wrong targeted scope or cap')
    probe=dict(current,stage='37e_balanced_output2048_recovery_v1',max_output_tokens=2048,
               schedule=e.schedule(),policies=list(LEARNED),notes=source['notes'])
    verified=e.recovery_manifest(original,probe,balanced_manifest,balanced_provenance,primary_provenance,calibration)
    require(verified==source,'Stage37E source configuration mismatch; restore original environment/settings')
    return dict(verified,stage=current['stage'],max_output_tokens=4096,schedule=current['schedule'],
                policies=current['policies'],notes=current['notes'],targeted_protocol_sha256=digest(Path(__file__)),**provenance)


def build_comparison(source,recovered):
    src={key(r):r for r in source}; rec={key(r):r for r in recovered}
    require(len(source)==len(src)==16 and set(src)=={key(k) for k in e.schedule()},'Incomplete Stage37E source')
    require({key(r) for r in source if r['evaluation_outcome']=='output_limit'}==TARGETS,'Wrong source failure set')
    require(len(recovered)==len(rec)==3 and set(rec)==TARGETS,'Incomplete or duplicate targeted recovery')
    for r in source+recovered:
        require(r['evaluation_outcome'] in ('scored','output_limit') and r['threshold_profile']=='balanced'
                and r['routing_threshold']==BALANCED[r['policy']] and r['threshold_integrity_pass'] is True,'Invalid outcome/threshold')
    pairs=[]
    for k in schedule():
        a,b=src[key(k)],rec[key(k)]
        row=dict(k,source_outcome=a['evaluation_outcome'],recovery_outcome=b['evaluation_outcome'],
                 source_attempt=a['attempt'],recovery_attempt=b['attempt'],source_max_output_tokens=2048,recovery_max_output_tokens=4096,
                 source_result_directory='/'.join((e.STAGE,e.CAMPAIGN,str(a['result_directory']).replace('\\','/'))),
                 recovery_result_directory='/'.join((STAGE,CAMPAIGN,str(b['result_directory']).replace('\\','/'))))
        for m in METRICS:
            x,y=a.get(m),b.get(m); row[m+'_2048']=x; row[m+'_4096']=y; row[m+'_delta']=y-x if x is not None and y is not None else None
        pairs.append(row)
    return pairs


def publish(root,source,recovered,provenance):
    root=Path(root); pairs=build_comparison(source,recovered)
    out=root/'comparison'; out.mkdir(exist_ok=True); (out/'comparison_manifest.json').unlink(missing_ok=True)
    files={'targeted_recovery_comparison.csv':pairs,'targeted_recovery_workflow_summary.csv':[dict(r,max_output_tokens=4096,source_campaign=CAMPAIGN) for r in recovered]}
    for name,rows in files.items(): write_csv(out/name,rows)
    atomic_json(out/'comparison_manifest.json',dict(**provenance,recovery_manifest_sha256=digest(root/'experiment_manifest.json'),
        targeted_rows=3,recovered_count=sum(r['evaluation_outcome']=='scored' for r in recovered),
        remaining_cap_failures=sum(r['evaluation_outcome']=='output_limit' for r in recovered),
        note='Failure-selected diagnostic reruns only. No replacement of original 1024 or 2048 cohorts, no aggregate model ranking. Scored GSR=0 is a completed outcome. Stochasticity prevents causal attribution.',
        files={name:digest(out/name) for name in files}))
    return pairs
