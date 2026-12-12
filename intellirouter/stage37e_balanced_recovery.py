"""Targeted 2048-token sensitivity for Stage37D balanced routers. Source is read-only."""
from pathlib import Path
import json
from .stage37_protocol import digest, read_json, atomic_json, slot_path
from .stage37b_recovery import key, require, METRICS, policy_summary, write_csv, read_csv, equal_value
from .stage37d_thresholds import (STAGE as SOURCE_STAGE, CAMPAIGN as SOURCE_ID, BALANCED,
    LEARNED, schedule as source_schedule, checked_accepted, campaign_manifest)

STAGE = 'stage37e_balanced_output_recovery'
CAMPAIGN = 'balanced_output2048_travel_r1'
TASKS = ('task-000010', 'task-000016')
SOURCE_CAPS = {('travel','task-000010','C16',1), ('travel','task-000010','F19',1),
               ('travel','task-000016','C16',1), ('travel','task-000016','C22',1)}


def schedule():
    return [r for r in source_schedule() if r['domain']=='travel' and r['task_id'] in TASKS]


def load_balanced_source(repo):
    root=Path(repo)/'results'/SOURCE_STAGE/SOURCE_ID
    mp=root/'experiment_manifest.json'; m=read_json(mp)
    require(m['stage']=='37d_balanced_threshold_sensitivity_v1' and m['threshold_profile']=='balanced'
            and m['thresholds']==BALANCED and m['max_output_tokens']==1024 and m['schedule']==source_schedule(), 'Wrong Stage37D source')
    require(m['calibration']['status']=='PASS' and m['calibration']['balanced_thresholds']==BALANCED, 'Unverified source calibration')
    rows=[checked_accepted(root,k) for k in source_schedule()]
    require(all(r is not None for r in rows), 'Source cohort incomplete')
    require({key(r) for r in rows if r['evaluation_outcome']=='output_limit'}==SOURCE_CAPS,'Unexpected source output-limit cases')
    summary=root/'workflow_summary.csv'; table=read_csv(summary); index={key(r):r for r in table}
    require(len(table)==len(index)==160 and set(index)=={key(r) for r in rows},'Source summary coverage mismatch')
    for r in rows:
        for field,v in r.items():
            a=index[key(r)].get(field)
            ok=(str(v).replace('\\','/')==str(a).replace('\\','/')) if field=='result_directory' else equal_value(v,a)
            require(ok,f'Source summary mismatch: {key(r)} {field}')
    provenance=dict(balanced_source_campaign=SOURCE_ID,balanced_source_manifest_sha256=digest(mp),
                    balanced_source_workflow_sha256=digest(summary),
                    balanced_source_accepted_markers={ '/'.join(map(str,key(k))):digest(slot_path(root,k)/'accepted.json') for k in source_schedule()})
    return m,rows,provenance


def recovery_manifest(original,current,source_manifest,source_provenance,primary_provenance,calibration):
    # Reconstruct the independently measured Stage37D manifest first. Only the cap/scope changes.
    require(current['max_output_tokens']==2048 and current['schedule']==schedule() and current['tasks']=={'travel':list(TASKS),'mortgage':[]},'Wrong recovery scope or cap')
    probe=dict(current,stage='37d_balanced_threshold_sensitivity_v1',tasks=original['tasks'],schedule=source_schedule(),max_output_tokens=1024,notes=source_manifest['notes'])
    verified=campaign_manifest(original,probe,primary_provenance,calibration)
    require(verified==source_manifest,'Stage37D source configuration mismatch; restore original settings/environment')
    require(current['stage']=='37e_balanced_output2048_recovery_v1','Wrong recovery stage')
    return dict(verified,stage=current['stage'],tasks=current['tasks'],schedule=current['schedule'],max_output_tokens=2048,notes=current['notes'],
                recovery_protocol_sha256=digest(Path(__file__)),**source_provenance)


def tagged(row,cap):
    stage,campaign=(SOURCE_STAGE,SOURCE_ID) if cap==1024 else (STAGE,CAMPAIGN)
    return dict(row,max_output_tokens=cap,source_campaign=campaign,
                source_result_directory='/'.join((stage,campaign,str(row['result_directory']).replace('\\','/'))))


def build_datasets(original,recovered):
    src={key(r):r for r in original}; rec={key(r):r for r in recovered}; expected={key(k) for k in schedule()}
    require(len(original)==len(src)==160 and set(src)=={key(k) for k in source_schedule()},'Incomplete original cohort')
    require(len(recovered)==len(rec)==16 and set(rec)==expected,'Incomplete recovery cohort')
    for r in original+recovered:
        require(r['evaluation_outcome'] in ('scored','output_limit') and r['threshold_profile']=='balanced'
                and r['routing_threshold']==BALANCED[r['policy']] and r['threshold_integrity_pass'] is True,'Invalid threshold/outcome')
    require({key(r) for r in original if r['evaluation_outcome']=='output_limit'}==SOURCE_CAPS,'Original cap set changed')
    pairs=[]
    for k in schedule():
        a,b=src[key(k)],rec[key(k)]
        row=dict(k,original_outcome=a['evaluation_outcome'],recovery_outcome=b['evaluation_outcome'],original_attempt=a['attempt'],recovery_attempt=b['attempt'])
        for m in METRICS:
            x,y=a.get(m),b.get(m); row[m+'_1024']=x; row[m+'_2048']=y; row[m+'_delta']=y-x if x is not None and y is not None else None
        pairs.append(row)
    mixed=[tagged(rec[key(r)],2048) if key(r) in expected else tagged(r,1024) for r in original]
    return pairs,mixed


def publish(root,original,recovered,provenance,historical):
    root=Path(root); pairs,mixed=build_datasets(original,recovered)
    selected={key(k) for k in schedule()}
    rec=[tagged(r,2048) for r in recovered]; matched=[tagged(r,1024) for r in original if key(r) in selected]
    summary=(policy_summary(matched,'matched_balanced_1024')+policy_summary(rec,'matched_balanced_2048')+
             policy_summary(original,'balanced_1024')+policy_summary(mixed,'balanced_mixed_sensitivity')+
             policy_summary([r for r in historical if r['policy'].startswith('always_')],'historical_fixed_1024'))
    out=root/'comparison'; out.mkdir(exist_ok=True); (out/'comparison_manifest.json').unlink(missing_ok=True)
    files={'paired_scenario_comparison.csv':pairs,'recovery_workflow_summary.csv':rec,
           'mixed_sensitivity_workflow_summary.csv':mixed,'sensitivity_policy_summary.csv':summary}
    for name,rows in files.items(): write_csv(out/name,rows)
    atomic_json(out/'comparison_manifest.json',dict(**provenance,recovery_manifest_sha256=digest(root/'experiment_manifest.json'),
        original_rows=160,recovery_rows=16,mixed_rows=160,replaced_rows=16,
        original_cap_failures=4,recovery_cap_failures=sum(r['evaluation_outcome']=='output_limit' for r in recovered),
        note='Targeted post-hoc sensitivity only; 144 original 1024 rows and 16 new 2048 rows, not a uniform 2048 cohort. Original results unchanged. Fixed baselines historical. Stochasticity prevents causal attribution.',
        files={name:digest(out/name) for name in files}))
    return pairs,mixed,summary
