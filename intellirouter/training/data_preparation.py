"""Prepare immutable, grouped-CV IntelliRouter V3.2 quality-gap data.
Run at the IntelliRouter05 root. Reads audited sources; never modifies them.
No model calls, embedding regeneration, scaling, or model fitting.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

GRAPH_COLUMNS = [
    'history_event_count', 'previous_same_scope_inferences', 'delegation_depth',
    'active_sibling_delegations', 'newly_visible_tool_results_in_scope',
    'distinct_new_producer_branches', 'distinct_visible_producer_branches',
    'recent_execution_errors_last_5', 'failed_visible_dependency_results',
    'equivalent_repeat_count_in_scope',
]
ID_COLUMNS = ['dataset','domain','split','task_id','trial_id','inference_id',
              'capture_order','primary_backend','agent_id','task_type']
MODEL_COLUMNS = [f'{b}_{c}' for c in ['judge_quality_score','judge_status',
    'geometric_mean_token_probability','confidence_status','latency_ms','cost_usd']
    for b in ['llm','slm']]
META_COLUMNS = ['history_complete','missing_history_messages','ambiguous_history_messages',
    'input_sha256','llm_model','slm_model','judge_model','judge_prompt_version','embedding_model']
SOURCE_COLUMNS = ID_COLUMNS + ['trigger_embedding','history_embedding','vectors_file'] + GRAPH_COLUMNS + MODEL_COLUMNS + META_COLUMNS
CONFIG_SHA = 'ae6cc3469ecf912957a3ca7b0496e2534ae9b80cc511a015cbce42a9ca70df98'


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, keep_default_na=False, dtype={'task_id':str,'trial_id':str,'inference_id':str})


def numeric(series, name, *, optional=False):
    x = pd.to_numeric(series.replace('', np.nan), errors='raise').to_numpy(dtype=np.float64)
    require(np.isfinite(x[~np.isnan(x)]).all(), f'{name}: nonfinite value')
    if not optional:
        require(np.isfinite(x).all(), f'{name}: missing/nonfinite value')
    return x


def prepare(repo='.', expected_rows=731, repeats=1, n_splits=5):
    root = Path(repo).resolve()
    domain = root/'training_data/macs/travel'
    source = domain/'joint_v3_2'
    audit = root/'results/training_data_audit_v3_2'
    out = domain/f'prepared_v3_2_r{repeats}'
    require(not out.exists(), f'Output already exists: {out}. Move it aside before regenerating; no automatic overwrite.')
    require(repeats >= 1 and 2 <= n_splits <= 20 and expected_rows > 0, 'Invalid expected_rows/repeats/n_splits')
    paths = {'master_csv':source/'inference_dataset.csv','run_summary':source/'run_summary.csv',
             'split':domain/'dataset_split.csv','audit_summary':audit/'audit_summary.json',
             'audit_violations':audit/'integrity_violations.csv','audit_telemetry':audit/'telemetry_audit.csv'}
    hashes = {k:sha(p) for k,p in paths.items()}
    df, summary, split = (read(paths[k]) for k in ('master_csv','run_summary','split'))
    report = json.loads(paths['audit_summary'].read_text(encoding='utf-8'))
    require(report['status']=='PASS' and report['errors']==0 and read(paths['audit_violations']).empty, 'Audit must pass before preparation')
    require(len(df)==expected_rows==report['master_rows']==report['checked_rows'] and len(summary)==report['trial_count'], 'Audit/source row or trial count mismatch; rerun audit')
    require(list(df.columns)==SOURCE_COLUMNS, 'Unexpected master schema')
    require(list(split.columns)==['task_id','split'] and split.task_id.is_unique and split.split.value_counts().to_dict()=={'train':20,'test':10}, 'Invalid split manifest')
    train = set(split.loc[split.split.eq('train'),'task_id'])
    slots = {(t,b,r) for t in train for b in ('llm','slm') for r in range(1,repeats+1)}
    actual = list(zip(summary.task_id,summary.primary_backend,summary.repeat_index))
    require(len(actual)==len(slots) and set(actual)==slots and summary.trial_id.is_unique, 'Incomplete/duplicate trial slots')
    require(summary.run_status.isin(['completed','primary_output_limit']).all() and summary.config_sha256.eq(CONFIG_SHA).all(), 'Failed trial or mixed/changed configuration')
    require(df.split.eq('train').all() and set(df.task_id)==train and df.inference_id.is_unique and df.inference_id.ne('').all(), 'Invalid training partition or inference identity')
    require(set(df.trial_id)==set(summary.trial_id), 'Master trial set mismatch')
    require(df.dataset.eq('macs').all() and df.domain.eq('travel').all(), 'Wrong dataset/domain')
    require(df.history_complete.astype(str).str.lower().eq('true').all() and df.missing_history_messages.eq(0).all() and df.ambiguous_history_messages.eq(0).all(), 'Incomplete history')
    require(df.input_sha256.str.fullmatch('[0-9a-f]{64}').all(), 'Invalid input hash')
    require(df.groupby('input_sha256').task_id.nunique().max()==1, 'Exact input shared across scenarios: review grouping before training')
    require(df.judge_prompt_version.eq('step_quality_v3.2_joint').all() and df.embedding_model.eq('sentence-transformers/all-MiniLM-L6-v2').all(), 'Unexpected judge/embedding version')
    for c in ('llm_model','slm_model','judge_model'):
        require(df[c].nunique()==1 and df[c].ne('').all(), f'Mixed/missing {c}')
    for tr, g in df.groupby('trial_id',sort=False):
        s=summary.loc[summary.trial_id.eq(tr)].iloc[0]
        require(len(g)==s.total_inferences==s.total_scored_pairs==s.history_complete_rows, f'{tr}: count mismatch')
        require(g.task_id.eq(s.task_id).all() and g.primary_backend.eq(s.primary_backend).all() and g.capture_order.is_unique, f'{tr}: identity mismatch')
    # Stable row order independent of CSV concatenation order.
    df=df.sort_values(['task_id','trial_id','capture_order','inference_id']).reset_index(drop=True)
    graph=np.column_stack([numeric(df[k],k) for k in GRAPH_COLUMNS])
    require((graph>=0).all() and (graph==np.floor(graph)).all(), 'Invalid graph values')
    require((graph[:,7]<=5).all() and (graph[:,5]<=graph[:,4]).all() and (graph[:,5]<=graph[:,6]).all(), 'Invalid graph relationship')
    # Numeric predictors come only from explicit allowlisted columns.
    trigger=np.empty((len(df),384),dtype=np.float32)
    history=np.empty_like(trigger)
    for i,r in enumerate(df.to_dict('records')):
        vp=source/'vectors'/r['trial_id']/(r['inference_id']+'.npz')
        require(Path(r['vectors_file']).as_posix()==vp.relative_to(source).as_posix(), f'Row {i}: incorrect vector path')
        with np.load(vp,allow_pickle=False) as z:
            for branch, dest in [('trigger',trigger),('history',history)]:
                x=np.asarray(z[branch]); y=np.asarray(json.loads(r[branch+'_embedding']),dtype=np.float64)
                require(x.shape==y.shape==(384,) and np.isfinite(x).all() and np.isfinite(y).all(), f'Row {i}: invalid {branch} vector')
                require(np.allclose(x,y,rtol=1e-7,atol=1e-8), f'Row {i}: CSV/NPZ vector mismatch')
                norm=float(np.linalg.norm(x.astype(np.float64)))
                empty=branch=='history' and r['history_event_count']==0
                require((norm<1e-8 if empty else abs(norm-1)<1e-4), f'Row {i}: invalid {branch} norm')
                dest[i]=x.astype(np.float32)
    for b in ('llm','slm'):
        require(df[f'{b}_judge_status'].eq('scored').all(), f'{b}: unscored pair')
        q=numeric(df[f'{b}_judge_quality_score'],b+' quality')
        require(((q>=0)&(q<=1)).all(), f'{b}: invalid score')
        require((numeric(df[f'{b}_latency_ms'],b+' latency')>0).all(), f'{b}: invalid latency')
        require((numeric(df[f'{b}_cost_usd'],b+' cost')>=0).all(), f'{b}: invalid cost')
        conf=numeric(df[f'{b}_geometric_mean_token_probability'],b+' confidence',optional=True)
        require(((conf[~np.isnan(conf)]>=0)&(conf[~np.isnan(conf)]<=1)).all(), f'{b}: invalid confidence')
    gap=(df.llm_judge_quality_score.astype(float)-df.slm_judge_quality_score.astype(float)).to_numpy()
    target=gap.astype(np.float32).reshape(-1,1)
    require(np.isfinite(target).all() and (np.abs(target)<=1).all(), 'Invalid target')
    # Keep auxiliary outcome/critical-error data outside predictor arrays.
    meta=df[ID_COLUMNS+['input_sha256','vectors_file']+MODEL_COLUMNS+META_COLUMNS[:3]+META_COLUMNS[4:]].copy()
    meta.insert(0,'sample_index',np.arange(len(df)))
    meta['quality_gap']=gap
    tele=read(paths['audit_telemetry'])
    require(len(tele)==2*len(df) and not tele.duplicated(['trial_id','inference_id','backend']).any(), 'Audit telemetry size/identity mismatch')
    tele['full_id']=[str(t).split('_',1)[0]+'_'+str(i) for t,i in zip(tele.trial_id,tele.inference_id)]
    for b in ('llm','slm'):
        tb=tele.loc[tele.backend.eq(b)].set_index(['trial_id','full_id'])
        keys=pd.MultiIndex.from_frame(df[['trial_id','inference_id']].rename(columns={'inference_id':'full_id'}))
        require(len(tb)==len(df) and set(tb.index)==set(keys), f'{b}: audit telemetry key mismatch')
        tb=tb.reindex(keys)
        for ac, mc in [('quality','judge_quality_score'),('latency_ms','latency_ms'),('cost_usd','cost_usd'),('confidence','geometric_mean_token_probability')]:
            require(np.allclose(numeric(tb[ac],ac,optional=ac=='confidence'),numeric(df[f'{b}_{mc}'],mc,optional=ac=='confidence'),rtol=1e-9,atol=1e-10,equal_nan=ac=='confidence'),f'{b}: stale audit telemetry ({ac})')
        flag=tb.critical_error.astype(str).str.lower()
        require(flag.isin(['true','false']).all(), f'{b}: invalid critical-error flag')
        meta[f'{b}_critical_error']=flag.eq('true').to_numpy()
        meta[f'{b}_finish_reason']=tb.finish_reason.to_numpy()
    # Fold assignment by scenario; same folds reused for every ablation.
    groups=df.task_id.to_numpy()
    fold=np.full(len(df),-1,dtype=np.int64)
    fold_rows=[]
    if repeats > 1:
        r1=domain/'prepared_v3_2_r1'
        ref_manifest=json.loads((r1/'preparation_manifest.json').read_text(encoding='utf-8'))
        require(ref_manifest['status']=='PASS' and sha(r1/'sample_metadata.csv')==ref_manifest['artifact_sha256']['sample_metadata.csv'], 'R1 fold reference checksum mismatch')
        ref=read(r1/'sample_metadata.csv')
        require(set(ref.task_id)==set(groups) and ref.groupby('task_id').validation_fold.nunique().eq(1).all() and set(ref.validation_fold)==set(range(n_splits)), 'Invalid R1 fold reference')
        refmap=ref.groupby('task_id').validation_fold.first().to_dict()
        oldfold=np.array([refmap[t] for t in groups])
        splits=[(np.flatnonzero(oldfold!=k),np.flatnonzero(oldfold==k)) for k in range(n_splits)]
    else:
        splits=GroupKFold(n_splits=n_splits).split(graph,target,groups=groups)
    for k,(tr,va) in enumerate(splits):
        require(not set(groups[tr])&set(groups[va]),'Scenario leakage')
        require((fold[va]==-1).all(),'Overlapping validation folds')
        fold[va]=k
        fold_rows.append(dict(fold=k,train_samples=len(tr),validation_samples=len(va),
            train_scenarios=len(set(groups[tr])),validation_scenarios=len(set(groups[va])),
            validation_task_ids=';'.join(sorted(set(groups[va]))),
            validation_gap_mean=float(gap[va].mean()),
            constant_training_features=';'.join(np.array(GRAPH_COLUMNS)[np.ptp(graph[tr],axis=0)==0])))
    require((fold>=0).all(),'Unassigned validation samples')
    meta['validation_fold']=fold
    require(meta.groupby('task_id').validation_fold.nunique().eq(1).all(),'Scenario split across folds')
    stats=pd.DataFrame(graph,columns=GRAPH_COLUMNS).describe().T
    stats['zero_count']=(graph==0).sum(axis=0)
    stats['unique_count']=[len(np.unique(graph[:,i])) for i in range(graph.shape[1])]
    stats.index.name='feature'
    # Atomic directory publication; no source rewrite, no partial prepared set.
    require(hashes=={k:sha(p) for k,p in paths.items()}, 'Source changed while preparing; rerun with capture stopped')
    tmp=Path(tempfile.mkdtemp(prefix='.prepare_v32_',dir=domain))
    try:
        np.savez_compressed(tmp/'model_arrays.npz', X_trigger=trigger,X_history=history,
            X_graph=graph.astype(np.float32),y_quality_gap=target)
        meta.to_csv(tmp/'sample_metadata.csv',index=False)
        pd.DataFrame(fold_rows).to_csv(tmp/'fold_summary.csv',index=False)
        stats.to_csv(tmp/'graph_feature_statistics.csv')
        result=dict(status='PASS',rows=len(df),trials=len(summary),scenarios=len(train),repeats=repeats,
            dropped_rows=0,input_hashes_unique=int(df.input_sha256.nunique()),empty_histories=int((graph[:,0]==0).sum()),
            feature_columns=GRAPH_COLUMNS,arrays={'X_trigger':list(trigger.shape),'X_history':list(history.shape),
            'X_graph':list(graph.shape),'y_quality_gap':list(target.shape)},dtype='float32',
            target='llm_judge_quality_score - slm_judge_quality_score',
            target_statistics={'mean':float(gap.mean()),'std':float(gap.std(ddof=1)),'min':float(gap.min()),
                'median':float(np.median(gap)),'max':float(gap.max()),'positive':int((gap>0).sum()),
                'zero':int((gap==0).sum()),'negative':int((gap<0).sum())},
            graph_scaling='not fitted; fit on training fold only',fold_count=n_splits,group_by='task_id',fold_numbering='0-based',
            folds=fold_rows,config_sha256=CONFIG_SHA,source_sha256=hashes,
            artifact_sha256={p.name:sha(p) for p in tmp.iterdir()},
            limitations=['Existing audit report does not bind the full raw capture by source hash; preparation checks source counts, vectors and audit telemetry and records current source hashes.',
                'No embedding regeneration, independent graph feature recomputation, model training or test-partition evaluation.'])
        (tmp/'preparation_manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        tmp.rename(out)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    print(json.dumps(result,indent=2))
    print('Prepared dataset:',out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',default='.')
    p.add_argument('--expected-rows',type=int,default=731)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--folds',type=int,default=5)
    a=p.parse_args();prepare(a.repo,a.expected_rows,a.repeats,a.folds)

if __name__=='__main__': main()
