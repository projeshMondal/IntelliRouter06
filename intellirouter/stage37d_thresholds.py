"""Stage 37D: development-only recalibration and separate balanced live campaign."""
from dataclasses import dataclass
from pathlib import Path
import math
import json
from .stage37_protocol import POLICIES, DOMAINS, HELDOUT_IDS, make_schedule, digest, atomic_json, read_json, accepted_row, slot_path
from .stage37b_recovery import key, require, METRICS, policy_summary, write_csv

STAGE='stage37d_threshold_sensitivity'
CAMPAIGN='balanced_v1_r1'
LEARNED=tuple(p for p in POLICIES if not p.startswith('always_'))
FREEZE=Path('results/training/stage34_final_freeze_regret_repeat3_v2')
PREP=Path('training_data/macs/combined/prepared_v3_2_travel_mortgage_repeat3')
PROFILES={
 'original':dict(max_offload=.20,max_quality_drop=0.,max_cer_increase=.01),
 'strict':dict(max_offload=1.,max_quality_drop=0.,max_cer_increase=.01),
 'balanced':dict(max_offload=1.,max_quality_drop=.01,max_cer_increase=.02),
 'relaxed':dict(max_offload=1.,max_quality_drop=.02,max_cer_increase=.03),
}
BALANCED={'C19':.3255448341369629,'C20':.31415343284606934,'C21':.32568490505218506,
          'C16':.3234841823577881,'C22':.3941885232925415,'C26':.6527198255062103,
          'F19':.041060786694288254,'F14':.0072614094242453575}


def schedule():
    return [r for r in make_schedule({d:list(HELDOUT_IDS) for d in DOMAINS},1) if r['policy'] in LEARNED]


@dataclass(frozen=True)
class ThresholdView:
    """Read-only threshold overlay. FrozenRuntimePolicy calls spec, score, threshold."""
    base: object
    threshold: float

    def __post_init__(self):
        require(self.base.spec['model'] in LEARNED, 'Unknown learned model')
        lo=-1 if self.base.spec['kind']=='regression' else 0
        require(math.isfinite(self.threshold) and lo<=self.threshold<=1, 'Invalid threshold')

    @property
    def spec(self):
        return self.base.spec

    def score(self, features, *, graph_columns):
        return self.base.score(features,graph_columns=graph_columns)

    def decide(self, features, *, graph_columns):
        s=self.score(features,graph_columns=graph_columns)
        require(math.isfinite(s),'Nonfinite score')
        return dict(score=s,threshold=self.threshold,backend='slm' if s<=self.threshold else 'llm')


def recalibrate(repo, output, expected_manifests):
    """Reproduce the original masks and all profile optima using verified OOF artifacts."""
    import numpy as np
    import pandas as pd
    from .training.final_freeze_regret_repeat3 import calibrate_scores
    repo=Path(repo); output=Path(output)
    prep=repo/PREP; pm=read_json(prep/'preparation_manifest.json')
    meta_path=prep/'sample_metadata.csv'
    require(digest(meta_path)==pm['artifact_sha256']['sample_metadata.csv'],'Development metadata hash mismatch')
    meta=pd.read_csv(meta_path,float_precision='round_trip')
    require(len(meta)==4171 and meta.scenario_id.nunique()==40 and meta['split'].eq('train').all(),'Expected original development-only rows')
    require(meta.sample_index.tolist()==list(range(len(meta))) and meta.inference_id.is_unique,'Development row identity mismatch')
    require(set(expected_manifests)==set(LEARNED),'Expected eight frozen models')
    keys=['sample_index','domain','task_id','scenario_id','leakage_group','trial_id','inference_id','validation_fold']
    rows=[]; sweeps=[]; original={}; provenance={}
    for name in LEARNED:
        root=repo/FREEZE/name; mp=root/'experiment_manifest.json'; manifest=read_json(mp)
        require(digest(mp)==expected_manifests[name],'Frozen manifest mismatch '+name)
        require(manifest['freeze_signature']['prepared_manifest_sha256']==digest(prep/'preparation_manifest.json'),'Preparation manifest mismatch '+name)
        require(manifest['freeze_signature']['policy']==PROFILES['original'],'Original calibration policy changed '+name)
        op=root/'calibration_oof.csv'; require(digest(op)==manifest['artifact_sha256']['calibration_oof.csv'],'OOF hash mismatch '+name)
        oof=pd.read_csv(op,float_precision='round_trip')
        require(oof[keys].equals(meta[keys]) and np.allclose(oof.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'OOF row alignment '+name)
        scores=oof.score.to_numpy(float)
        for profile,policy in PROFILES.items():
            chosen,sweep,mask=calibrate_scores(meta,scores,policy)
            if profile=='original':
                original[name]=manifest['score_threshold']
                require(math.isclose(chosen['score_threshold'],original[name],rel_tol=0,abs_tol=1e-12) and np.array_equal(mask,oof.route_slm.to_numpy(bool)),'Frozen calibration reproduction failed '+name)
                for field in ('offload_ratio','selected_quality','selected_critical_error_rate','api_cost_reduction'):
                    require(math.isclose(chosen[field],manifest['calibration_selected'][field],rel_tol=0,abs_tol=1e-10),'Original metric mismatch '+name+' '+field)
            if profile=='balanced':
                require(math.isclose(chosen['score_threshold'],BALANCED[name],rel_tol=0,abs_tol=1e-12) and np.array_equal(mask,scores<=BALANCED[name]),'Balanced threshold verification failed '+name)
            rows.append(dict(model=name,profile=profile,**policy,**chosen))
            if profile=='strict': sweeps.append(sweep.assign(model=name))
        provenance[name]=dict(manifest_sha256=digest(mp),oof_sha256=digest(op))
    output.mkdir(parents=True,exist_ok=True)
    # Separate development artifacts, never update Stage34 files.
    table=pd.DataFrame(rows); table.to_csv(output/'selected_thresholds.csv',index=False)
    pd.concat(sweeps,ignore_index=True).to_csv(output/'full_threshold_sweeps.csv',index=False)
    doc=dict(status='PASS',development_rows=len(meta),development_scenarios=40,profiles=PROFILES,
             original_thresholds=original,balanced_thresholds=BALANCED,model_sources=provenance,
             preparation_manifest_sha256=digest(prep/'preparation_manifest.json'),metadata_sha256=digest(meta_path),
             files={f:digest(output/f) for f in ('selected_thresholds.csv','full_threshold_sweeps.csv')})
    atomic_json(output/'calibration_manifest.json',doc)
    return table,doc


def campaign_manifest(original,current,provenance,calibration):
    require(set(original)==set(current),'Stage37 manifest schema differs')
    for k in set(original)-{'stage','policies','schedule','notes'}:
        require(original[k]==current[k],'Configuration drift: '+k)
    require(current['stage']=='37d_balanced_threshold_sensitivity_v1' and current['policies']==list(LEARNED) and current['schedule']==schedule(),'Unexpected campaign design')
    require(current['max_output_tokens']==1024 and current['aws_hourly_usd'] is None,'Keep original generation cap and exclude AWS costs')
    require(calibration['status']=='PASS' and calibration['balanced_thresholds']==BALANCED,'Calibration not verified')
    return dict(current,threshold_profile='balanced',thresholds=BALANCED,original_thresholds=calibration['original_thresholds'],
                calibration=calibration,threshold_protocol_sha256=digest(Path(__file__)),
                source_validation_protocol_sha256=digest(Path(__file__).with_name('stage37b_recovery.py')),**provenance)


def decisions_match(records, name):
    """Explicit threshold and dispatch check, independent of the runtime's own check."""
    return bool(records) and all(r.get('policy')==name and r.get('threshold')==BALANCED[name]
        and r.get('decision_status')=='frozen' and isinstance(r.get('score'),(int,float)) and math.isfinite(r['score'])
        and r.get('backend')==('slm' if r['score']<=BALANCED[name] else 'llm')
        and r.get('actual_backend')==r['backend'] for r in records)


def validate_attempt(path,name):
    path=Path(path); row=read_json(path/'workflow_summary.json')
    records=[json.loads(line) for line in (path/'routing_decisions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    require(row.get('threshold_profile')=='balanced' and row.get('routing_threshold')==BALANCED[name]
            and row.get('threshold_integrity_pass') is True and decisions_match(records,name)
            and len(records)==row['inference_count'],'Threshold/dispatch audit failed: '+str(path))


def checked_accepted(root,k):
    row=accepted_row(root,k)
    if row is not None: validate_attempt(slot_path(root,k)/row['attempt'],k['policy'])
    return row


def build_comparison(original,balanced):
    src={key(r):r for r in original}; new={key(r):r for r in balanced}; expected={key(r) for r in schedule()}
    require(len(original)==len(src)==200 and set(src)=={key(r) for r in make_schedule({d:list(HELDOUT_IDS) for d in DOMAINS},1)},'Original coverage mismatch')
    require(len(balanced)==len(new)==160 and set(new)==expected,'Balanced cohort incomplete or duplicate')
    pairs=[]
    for k in schedule():
        a,b=src[key(k)],new[key(k)]
        require(b['threshold_profile']=='balanced' and b['routing_threshold']==BALANCED[k['policy']] and b['threshold_integrity_pass'] is True,'Threshold provenance mismatch')
        require(a['evaluation_outcome'] in ('scored','output_limit') and b['evaluation_outcome'] in ('scored','output_limit'),'Nonterminal outcome')
        row=dict(k,original_outcome=a['evaluation_outcome'],balanced_outcome=b['evaluation_outcome'],original_attempt=a['attempt'],balanced_attempt=b['attempt'],balanced_threshold=BALANCED[k['policy']])
        for m in METRICS:
            x,y=a.get(m),b.get(m); row[m+'_original']=x; row[m+'_balanced']=y; row[m+'_delta']=y-x if x is not None and y is not None else None
        pairs.append(row)
    return pairs,policy_summary(original,'original_historical')+policy_summary(balanced,'balanced')


def publish(root,original,balanced,provenance):
    pairs,summary=build_comparison(original,balanced)
    out=Path(root)/'comparison'; out.mkdir(exist_ok=True)
    (out/'comparison_manifest.json').unlink(missing_ok=True)
    outputs={'paired_threshold_comparison.csv':pairs,'threshold_policy_summary.csv':summary,'balanced_workflow_summary.csv':balanced}
    for name,rows in outputs.items(): write_csv(out/name,rows)
    atomic_json(out/'comparison_manifest.json',dict(**provenance, campaign_manifest_sha256=digest(Path(root)/'experiment_manifest.json'),
        balanced_rows=160,paired_rows=160,historical_rows=200,files={f:digest(out/f) for f in outputs},
        note='Exploratory, post-hoc threshold sensitivity; historical fixed baselines, not contemporaneous. No primary dataset replacement or retraining. 1024 cap. LLM API cost only.'))
    return out
