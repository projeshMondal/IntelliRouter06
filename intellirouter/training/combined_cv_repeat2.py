"""Notebook 20: combined Travel/Mortgage development CV.

Install in intellirouter/training/. Existing Stage 16 modules are untouched.
Only frozen prepared inputs are read. No inference APIs or held-out tasks.
Graph selection is configurable; all preprocessing is fitted inside the split.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import sklearn
import joblib
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .data_preparation import GRAPH_COLUMNS, sha
from .evaluation import regression_metrics, routing_metrics

CAPACITIES = {
    'small': dict(embedding_units=(16,8), graph_units=(8,8), shared_units=(16,8)),
    'medium': dict(embedding_units=(32,16), graph_units=(16,16), shared_units=(32,16)),
    'large': dict(embedding_units=(64,32), graph_units=(16,16), shared_units=(64,32)),
}
EXPERIMENTS = {'E2': (9,'unweighted'), 'E3': (10,'unweighted'),
               'E4': (9,'scenario_balanced'), 'E5': (10,'scenario_balanced')}
ABLATIONS = {'M1_trigger': ('trigger',), 'M2_trigger_history': ('trigger','history'),
             'M3_trigger_graph': ('trigger','graph'), 'M4_full': ('trigger','history','graph')}
ARTIFACTS = {'model_arrays.npz','sample_metadata.csv','fold_summary.csv','graph_feature_statistics.csv'}
DIMS = {'X_trigger':384,'X_history':384,'X_graph':10,'y_quality_gap':1}


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def load_combined(path, expected_rows=3028):
    path = Path(path)
    m = read_json(path/'preparation_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='combined_v3_2_repeat2_v1' and
            m['rows']==expected_rows and m['scenarios']==40 and m['trials']==160 and
            m['fold_count']==5 and m['feature_columns']==GRAPH_COLUMNS and
            m['group_by']=='leakage_group', 'Unexpected combined manifest')
    require(set(m['artifact_sha256'])==ARTIFACTS and
            all(sha(path/k)==v for k,v in m['artifact_sha256'].items()),
            'Prepared artifact checksum mismatch; rerun preparation verification')
    with np.load(path/'model_arrays.npz',allow_pickle=False) as z:
        require(set(z.files)==set(DIMS),'Unexpected arrays')
        a={k:z[k] for k in DIMS}
    for k,d in DIMS.items():
        require(a[k].shape==(expected_rows,d) and a[k].dtype==np.float32 and
                np.isfinite(a[k]).all(), 'Invalid array '+k)
    meta=pd.read_csv(path/'sample_metadata.csv')
    require(len(meta)==expected_rows and np.array_equal(meta.sample_index,np.arange(expected_rows))
            and meta.inference_id.is_unique and meta.trial_id.nunique()==160,
            'Metadata identity mismatch')
    require(meta.split.eq('train').all() and meta.dataset.eq('macs').all() and
            meta.domain.value_counts().to_dict()=={'travel':1633,'mortgage':1395} and
            meta.scenario_id.eq(meta.domain+'::'+meta.task_id).all() and
            meta.scenario_id.nunique()==40 and meta.run_status.isin(['completed','primary_output_limit']).all(),
            'Invalid development partition')
    for domain, spec in m['domains'].items():
        sub=meta[meta.domain.eq(domain)]
        require(set(sub.task_id)==set(spec['train_scenarios']) and
                not set(sub.task_id)&set(spec['heldout_scenarios']), 'Held-out scenario leakage')
    require(set(meta.validation_fold)==set(range(5)), 'Fold IDs')
    for k in ('scenario_id','input_sha256','trial_id','leakage_group'):
        require(meta[k].notna().all() and meta.groupby(k).validation_fold.nunique().eq(1).all(), 'Outer leakage: '+k)
    for k in ('scenario_id','input_sha256','trial_id'):
        require(meta.groupby(k).leakage_group.nunique().eq(1).all(), 'Inner leakage group mismatch: '+k)
    require(meta.history_complete.astype(str).str.lower().eq('true').all() and
            meta.missing_history_messages.eq(0).all() and meta.ambiguous_history_messages.eq(0).all(), 'Incomplete history')
    for b in ('llm','slm'):
        q=meta[f'{b}_judge_quality_score'].to_numpy(float)
        flag=meta[f'{b}_critical_error'].astype(str).str.lower()
        require(meta[f'{b}_judge_status'].eq('scored').all() and np.isfinite(q).all()
                and ((q>=0)&(q<=1)).all() and flag.isin(['true','false']).all(), 'Invalid label: '+b)
        meta[f'{b}_critical_error']=flag.eq('true')
        for suffix,lower in [('latency_ms',0),('cost_usd',0)]:
            x=meta[f'{b}_{suffix}'].to_numpy(float)
            require(np.isfinite(x).all() and ((x>lower) if suffix=='latency_ms' else (x>=lower)).all(), 'Invalid telemetry: '+b+suffix)
    gap=meta.llm_judge_quality_score-meta.slm_judge_quality_score
    require(np.allclose(gap,meta.quality_gap,rtol=0,atol=1e-10) and
            np.allclose(gap,a['y_quality_gap'][:,0],rtol=0,atol=1e-7),'Target mismatch')
    validate_graph(a['X_graph'])
    counts=meta.groupby('scenario_id').scenario_id.transform('size')
    w=meta.sample_weight_scenario_balanced.to_numpy(float)
    require(meta.sample_weight_unweighted.eq(1).all() and np.isfinite(w).all() and
            np.allclose(w,expected_rows/(40*counts),rtol=1e-10,atol=1e-10),'Weight mismatch')
    return a,meta,m


def validate_graph(x):
    x=np.asarray(x)
    require(x.ndim==2 and x.shape[1]==10 and np.isfinite(x).all() and
            (x>=0).all() and (x==np.floor(x)).all(), 'Invalid raw graph array')
    return x


def graph_features(graph_dim):
    require(graph_dim in (9,10),'graph_dim must be 9 or 10')
    return tuple(k for k in GRAPH_COLUMNS if graph_dim==10 or k!='recent_execution_errors_last_5')


class CombinedGraphPreprocessor:
    """Serializable train-only scaler. Constant columns masked per fit."""
    def __init__(self,graph_dim=9):
        self.graph_dim=graph_dim
        self.feature_names=graph_features(graph_dim)

    def select(self,x,*,feature_columns):
        require(tuple(feature_columns)==tuple(GRAPH_COLUMNS),'Raw feature order changed')
        return validate_graph(x)[:,[GRAPH_COLUMNS.index(k) for k in self.feature_names]].astype(np.float32)

    def fit(self,x,*,feature_columns):
        self.scaler_=StandardScaler().fit(self.select(x,feature_columns=feature_columns))
        self.constant_mask_=self.scaler_.var_==0
        return self

    def transform(self,x,*,feature_columns):
        z=self.scaler_.transform(self.select(x,feature_columns=feature_columns))
        z[:,self.constant_mask_]=0
        require(np.isfinite(z).all(),'Nonfinite transformed graph')
        return z.astype(np.float32,copy=False)


def make_inputs(arrays,branches,fit_idx,apply_idx,feature_columns,graph_dim):
    pre=None
    if 'graph' in branches:
        pre=CombinedGraphPreprocessor(graph_dim).fit(arrays['X_graph'][fit_idx],feature_columns=feature_columns)
    def transform(idx):
        out={b:arrays['X_'+b][idx] for b in branches if b!='graph'}
        if pre is not None:
            out['graph']=pre.transform(arrays['X_graph'][idx],feature_columns=feature_columns)
        return out
    return transform(fit_idx),transform(apply_idx),pre


def subset_weights(meta,idx,mode):
    """Normalize within the actual subset; whole leakage groups stay together."""
    require(mode in ('unweighted','scenario_balanced'),'Unknown weighting')
    sub=meta.iloc[np.asarray(idx)]
    require(len(sub)>0,'Empty weight subset')
    if mode=='unweighted':
        return None  # exactly the historical unweighted Keras/Ridge path
    raw=sub.sample_weight_scenario_balanced.to_numpy(float)
    require(np.isfinite(raw).all() and (raw>0).all(),'Invalid weights')
    w=(raw/raw.mean()).astype(np.float32)
    total=pd.Series(w,index=sub.index).groupby(sub.scenario_id).sum().to_numpy()
    require(np.allclose(total,len(sub)/sub.scenario_id.nunique(),rtol=1e-6,atol=1e-6),
            'Partial scenario subset or invalid weights')
    return w


def inner_indices(meta,train_idx,val_idx,cfg):
    groups=meta.leakage_group.to_numpy()
    tr,va=np.asarray(train_idx),np.asarray(val_idx)
    require(not set(tr)&set(va) and not set(groups[tr])&set(groups[va]),'Outer leakage')
    split=GroupShuffleSplit(n_splits=1,test_size=cfg.inner_fraction,random_state=cfg.seed)
    it,iv=next(split.split(tr,groups=groups[tr]))
    a,b=tr[it],tr[iv]
    for k in ('scenario_id','trial_id','input_sha256','leakage_group'):
        require(not set(meta.iloc[a][k])&set(meta.iloc[b][k]) and
                not set(meta.iloc[tr][k])&set(meta.iloc[va][k]),'Nested leakage: '+k)
    require(set(a)|set(b)==set(tr),'Inner partition incomplete')
    return a,b


def build_model(branches,config,graph_dim):
    """Same named layers, activations and optimizer as Stage 16, variable graph width."""
    import keras
    from keras import layers
    branches=tuple(branches)
    require(branches in ABLATIONS.values(),'Unknown ablation')
    graph_features(graph_dim)
    inputs,outputs={},[]
    for b in branches:
        inputs[b]=keras.Input(shape=(graph_dim if b=='graph' else 384,),name=b)
        x=inputs[b]
        for i,n in enumerate(config.graph_units if b=='graph' else config.embedding_units):
            x=layers.Dense(n,activation='relu',name=f'{b}_dense_{i}')(x)
        outputs.append(x)
    x=outputs[0] if len(outputs)==1 else layers.Concatenate(name='fusion')(outputs)
    for i,n in enumerate(config.shared_units):
        x=layers.Dense(n,activation='relu',name=f'shared_dense_{i}')(x)
        if i==0 and config.dropout:
            x=layers.Dropout(config.dropout,name='shared_dropout')(x)
    y=layers.Dense(1,activation='tanh',name='quality_gap')(x)
    model=keras.Model(inputs=inputs,outputs=y,name='IntelliRouterMLP')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=config.learning_rate,weight_decay=config.weight_decay),
                  loss=config.loss,metrics=[keras.metrics.MeanAbsoluteError(name='mae'),keras.metrics.RootMeanSquaredError(name='rmse')])
    return model


def train_fold(arrays,meta,train_idx,val_idx,branches,columns,graph_dim,weighting,model_config,cfg):
    import keras
    it,iv=inner_indices(meta,train_idx,val_idx,cfg)
    w,vw=subset_weights(meta,it,weighting),subset_weights(meta,iv,weighting)
    y=arrays['y_quality_gap']
    a,b,_=make_inputs(arrays,branches,it,iv,columns,graph_dim)
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(branches,model_config,graph_dim)
    val_data=(b,y[iv]) if vw is None else (b,y[iv],vw)
    history=model.fit(a,y[it],sample_weight=w,validation_data=val_data,
                      epochs=cfg.max_epochs,batch_size=cfg.batch_size,
                      callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,restore_best_weights=False),keras.callbacks.TerminateOnNaN()],verbose=cfg.verbose)
    losses=np.asarray(history.history['val_loss'])
    require(len(losses)>0 and np.isfinite(losses).all() and np.isfinite(history.history['loss']).all(),'Invalid inner training/validation loss')
    best=int(np.argmin(losses))+1
    del model
    # Refit from the same seed on ALL outer-training rows. Never see outer validation targets.
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(branches,model_config,graph_dim)
    a,b,pre=make_inputs(arrays,branches,train_idx,val_idx,columns,graph_dim)
    wt=subset_weights(meta,train_idx,weighting)
    refit=model.fit(a,y[train_idx],sample_weight=wt,epochs=best,batch_size=cfg.batch_size,
                    callbacks=[keras.callbacks.TerminateOnNaN()],verbose=cfg.verbose)
    require(len(refit.history['loss'])==best and np.isfinite(refit.history['loss']).all(),'Refit failed')
    pred=model.predict(b,verbose=0).reshape(-1)
    require(len(pred)==len(val_idx) and np.isfinite(pred).all(),'Invalid predictions')
    def group_ids(idx,k): return sorted(set(meta.iloc[idx][k]))
    info=dict(best_epochs=best,inner_train_rows=len(it),inner_val_rows=len(iv),
              inner_train_tasks=group_ids(it,'scenario_id'),inner_val_tasks=group_ids(iv,'scenario_id'),
              inner_train_groups=group_ids(it,'leakage_group'),inner_val_groups=group_ids(iv,'leakage_group'),
              outer_train_tasks=group_ids(train_idx,'scenario_id'),outer_val_tasks=group_ids(val_idx,'scenario_id'),
              inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=np.asarray(train_idx).tolist(),outer_val_indices=np.asarray(val_idx).tolist(),
              graph_features=list(pre.feature_names) if pre is not None else [],
              graph_constant_mask=pre.constant_mask_.tolist() if pre is not None else [],
              weighting=weighting,inner_history={k:list(map(float,v)) for k,v in history.history.items()},
              refit_history={k:list(map(float,v)) for k,v in refit.history.items()},parameters=int(model.count_params()))
    return pred,model,pre,info


def _subsets(meta):
    yield 'combined',np.arange(len(meta))
    for d in ('travel','mortgage'):
        yield d,np.flatnonzero(meta.domain.to_numpy()==d)


def route_stats(meta,pred,tolerance):
    r=routing_metrics(meta,pred,tolerance)
    off=np.asarray(pred).reshape(-1)<=tolerance
    # Recorded per-step counterfactual telemetry only; no live workflow totals.
    for c in ('latency_ms','cost_usd'):
        vals=np.where(off,meta['slm_'+c].to_numpy(float),meta['llm_'+c].to_numpy(float))
        r['mean_selected_'+c]=float(vals.mean())
        r['sum_selected_'+c]=float(vals.sum())
    return r


def summarize(meta,y,predictions,tolerances):
    domain_rows=[]; scenarios=[]; domain_routes=[]; scenario_routes=[]
    for name,pred in predictions.items():
        for domain,idx in _subsets(meta):
            sub=meta.iloc[idx]
            domain_rows.append(dict(model=name,domain=domain,rows=len(idx),**regression_metrics(y[idx],pred[idx])))
            for t in tolerances:
                domain_routes.append(dict(model=name,domain=domain,rows=len(idx),**route_stats(sub,pred[idx],t)))
        for sid,sub in meta.groupby('scenario_id',sort=True):
            idx=sub.index.to_numpy()
            scenarios.append(dict(model=name,task_id=sid,scenario_id=sid,domain=sub.domain.iloc[0],rows=len(idx),**regression_metrics(y[idx],pred[idx])))
            for t in tolerances:
                scenario_routes.append(dict(model=name,scenario_id=sid,domain=sub.domain.iloc[0],rows=len(idx),**route_stats(sub,pred[idx],t)))
    # Actual routing baselines, no fake regression metrics for constant decisions.
    for name,pred in {'always_llm':np.full(len(y),2.),'always_slm':np.full(len(y),-2.),'oracle_tolerance':meta.quality_gap.to_numpy(float)}.items():
        for domain,idx in _subsets(meta):
            for t in tolerances:
                domain_routes.append(dict(model=name,domain=domain,rows=len(idx),**route_stats(meta.iloc[idx],pred[idx],t)))
        for sid,sub in meta.groupby('scenario_id',sort=True):
            idx=sub.index.to_numpy()
            for t in tolerances:
                scenario_routes.append(dict(model=name,scenario_id=sid,domain=sub.domain.iloc[0],rows=len(idx),**route_stats(sub,pred[idx],t)))
    sr=pd.DataFrame(scenarios); dm=pd.DataFrame(domain_rows); dr=pd.DataFrame(domain_routes); rr=pd.DataFrame(scenario_routes)
    macro_cols=['mae','rmse','bias']
    for i,r in dm.iterrows():
        s=sr[sr.model.eq(r.model)]; s=s if r.domain=='combined' else s[s.domain.eq(r.domain)]
        for k in macro_cols: dm.loc[i,'scenario_macro_'+k]=s[k].mean()
    for i,r in dr.iterrows():
        s=rr[rr.model.eq(r.model)&rr.tolerance.eq(r.tolerance)]; s=s if r.domain=='combined' else s[s.domain.eq(r.domain)]
        for k in ('offload_ratio','selected_quality','regret_vs_best','selected_critical_error_rate'):
            dr.loc[i,'scenario_macro_'+k]=s[k].mean()
    return dm,sr,dr,rr


def file_hashes(path):
    return {p.relative_to(path).as_posix():sha(p) for p in sorted(path.rglob('*')) if p.is_file() and p.name!='experiment_manifest.json'}


def publish(stage,target):
    """Retry Windows locks; verified copy fallback; never replace a run."""
    require(not target.exists(),'Experiment output already exists')
    for i in range(8):
        try:
            os.rename(stage,target); return
        except PermissionError:
            if target.exists(): raise
            time.sleep(min(.25*2**i,2))
    target.mkdir(exist_ok=False)
    try:
        for p in stage.rglob('*'):
            if p.is_file() and p.name!='experiment_manifest.json':
                q=target/p.relative_to(stage); q.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,q)
        require(file_hashes(stage)==file_hashes(target),'Copy fingerprint mismatch')
        shutil.copy2(stage/'experiment_manifest.json',target/'experiment_manifest.json')
    except BaseException:
        shutil.rmtree(target,ignore_errors=True); raise


def run_combined_cv(prepared,output,*,model_config,train_config,graph_dim=9,weighting='unweighted',
                    variants=('M4_full',),ridge_alpha=1.0,tolerances=(0.,.05),expected_rows=3028):
    import keras
    prepared,output=Path(prepared),Path(output)
    arrays,meta,m=load_combined(prepared,expected_rows)
    require(weighting in ('unweighted','scenario_balanced') and graph_dim in (9,10),'Bad experiment configuration')
    require(variants and len(set(variants))==len(variants) and set(variants)<=set(ABLATIONS),'Bad variants')
    require(ridge_alpha>0 and tolerances and len(set(tolerances))==len(tolerances) and all(0<=t<1 for t in tolerances),'Bad ridge/tolerances')
    signature=dict(prepared_manifest_sha256=sha(prepared/'preparation_manifest.json'),
                   model_config=asdict(model_config),train_config=asdict(train_config),
                   variants=list(variants),graph_dim=graph_dim,graph_features=list(graph_features(graph_dim)),
                   weighting=weighting,ridge_alpha=ridge_alpha,tolerances=list(tolerances),
                   implementation_sha256=sha(Path(__file__)),keras_version=keras.__version__,backend=keras.backend.backend(),
                   numpy_version=np.__version__,sklearn_version=sklearn.__version__)
    # JSON normalization makes tuple/list comparison reliable when resuming.
    signature=json.loads(json.dumps(signature))
    if output.exists():
        old=verify_experiment(output,meta)
        require(all(old.get(k)==v for k,v in signature.items()),'Existing experiment settings differ; choose a new output path')
        print('Verified existing experiment:',output,flush=True); return output
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.ccv_',dir=output.parent))
    y=arrays['y_quality_gap'][:,0]; folds=meta.validation_fold.to_numpy(); columns=m['feature_columns']
    names=['mean']+[f'{kind}_{v}' for v in variants for kind in ('ridge','mlp')]
    oof={name:np.full(len(meta),np.nan) for name in names}; fold_rows=[]; fold_routes=[]
    def record(name,fold,idx,pred):
        require(not np.isfinite(oof[name][idx]).any() and np.isfinite(pred).all(),'Duplicate/invalid OOF')
        oof[name][idx]=pred
        for domain in ('combined','travel','mortgage'):
            mask=np.ones(len(idx),bool) if domain=='combined' else meta.iloc[idx].domain.eq(domain).to_numpy()
            ix=idx[mask]; p=pred[mask]
            if len(ix):
                fold_rows.append(dict(model=name,fold=int(fold),domain=domain,rows=len(ix),**regression_metrics(y[ix],p)))
                fold_routes.extend(dict(model=name,fold=int(fold),domain=domain,rows=len(ix),**route_stats(meta.iloc[ix],p,t)) for t in tolerances)
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
            inner_indices(meta,tr,va,train_config)
            w=subset_weights(meta,tr,weighting)
            record('mean',fold,va,np.full(len(va),np.average(y[tr],weights=w)))
            for variant in variants:
                branches=ABLATIONS[variant]
                print(f'Fold {fold} | {variant} | graph={graph_dim} | {weighting} | train={len(tr)} val={len(va)}',flush=True)
                a,b,pre=make_inputs(arrays,branches,tr,va,columns,graph_dim)
                xa=np.concatenate([a[k] for k in branches],axis=1); xb=np.concatenate([b[k] for k in branches],axis=1)
                ridge=Ridge(alpha=ridge_alpha).fit(xa,y[tr],sample_weight=w)
                record('ridge_'+variant,fold,va,np.clip(ridge.predict(xb),-1,1))
                p=tmp/variant/f'fold_{fold}'; p.mkdir(parents=True)
                joblib.dump(ridge,p/'ridge.joblib')
                pred,model,pre,info=train_fold(arrays,meta,tr,va,branches,columns,graph_dim,weighting,model_config,train_config)
                record('mlp_'+variant,fold,va,pred)
                model.save(p/'model.keras')
                if pre is not None: joblib.dump(pre,p/'graph_preprocessor.joblib')
                write_json(p/'training_history.json',info)
                print(f'  Selected epochs={info["best_epochs"]}; outer MAE={np.mean(np.abs(y[va]-pred)):.4f}',flush=True)
                del model
        require(all(np.isfinite(x).all() for x in oof.values()),'Incomplete OOF predictions')
        dm,sr,dr,rr=summarize(meta,y,oof,tolerances)
        pred_df=meta[['sample_index','domain','task_id','scenario_id','leakage_group','trial_id','inference_id','validation_fold','quality_gap']].copy()
        for name,p in oof.items(): pred_df[name]=p
        tables={'oof_predictions':pred_df,'domain_metrics':dm,'scenario_metrics':sr,
                'model_summary':dm[dm.domain.eq('combined')].drop(columns='domain'),
                'fold_metrics':pd.DataFrame(fold_rows),'domain_routing_metrics':dr,'scenario_routing_metrics':rr,
                'routing_summary':dr[dr.domain.eq('combined')].drop(columns='domain'),
                'fold_routing_metrics':pd.DataFrame(fold_routes)}
        for name,table in tables.items(): table.to_csv(tmp/(name+'.csv'),index=False)
        write_json(tmp/'experiment_manifest.json',dict(status='PASS',schema_version='combined_cv_v1',**signature,
                   rows=len(meta),scenarios=meta.scenario_id.nunique(),fold_count=m['fold_count'],
                   artifact_sha256=file_hashes(tmp),
                   limitations=['Development OOF only; no held-out testing or final full-data model.',
                                'Scaler is unweighted and train-only in both modes; MSE training and inner validation use normalized sample weights in balanced mode. Keras MAE/RMSE history metrics remain unweighted.',
                                'Regression reports are sample-micro and equal-scenario macro; macro RMSE is mean per-scenario RMSE.',
                                'Offline paired quality/cost/latency are retrospective step metrics, not live workflow performance. One seed; no threshold calibration on outer validation.']))
        verify_experiment(tmp,meta)
        publish(tmp,output)
    finally:
        shutil.rmtree(tmp,ignore_errors=True)
    return output


def verify_experiment(path,meta=None):
    path=Path(path); m=read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='combined_cv_v1','Incomplete experiment')
    require(file_hashes(path)==m['artifact_sha256'],'Experiment artifact fingerprint mismatch')
    p=pd.read_csv(path/'oof_predictions.csv'); names=['mean']+[f'{kind}_{v}' for v in m['variants'] for kind in ('ridge','mlp')]
    require(len(p)==m['rows'] and p.inference_id.is_unique and np.array_equal(p.sample_index,np.arange(len(p))) and
            np.isfinite(p[names].to_numpy(float)).all(),'OOF coverage/identity')
    if meta is not None:
        keys=['sample_index','domain','task_id','scenario_id','leakage_group','trial_id','inference_id','validation_fold']
        require(p[keys].equals(meta[keys]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'OOF/prepared identity mismatch')
    return m


def compare_travel_reference(prepared,reference,combined_runs):
    """Compare only identical Travel OOF records, not mismatched domain aggregates."""
    _,meta,m=load_combined(prepared)
    reference=Path(reference); old=read_json(reference/'experiment_manifest.json')
    require(old['status']=='PASS' and old['prepared_manifest_sha256']==m['source_sha256']['training_data/macs/travel/prepared_v3_2_r2/preparation_manifest.json'],'Wrong Travel R2 reference')
    t=meta[meta.domain.eq('travel')].reset_index(drop=True)
    prev=pd.read_csv(reference/'oof_predictions.csv'); require(len(prev)==len(t) and prev.inference_id.is_unique,'Wrong reference row count')
    keys=['task_id','trial_id','inference_id','validation_fold']
    aligned=t[keys+['quality_gap']].merge(prev[keys+['quality_gap','mlp_M4_full']],on=keys,how='left',validate='one_to_one',suffixes=('','_reference'))
    require(np.isfinite(aligned.mlp_M4_full).all() and np.allclose(aligned.quality_gap,aligned.quality_gap_reference,rtol=0,atol=1e-7),'Travel reference target/fold alignment failed')
    rows=[]; routes=[]; y=t.quality_gap.to_numpy(float)
    def add(name,pred,tolerances):
        r=regression_metrics(y,pred)
        r['scenario_macro_mae']=float(pd.DataFrame({'scenario':t.scenario_id,'ae':np.abs(y-pred)}).groupby('scenario').ae.mean().mean())
        rows.append(dict(experiment=name,rows=len(t),**r))
        routes.extend(dict(experiment=name,**route_stats(t,pred,threshold)) for threshold in tolerances)
    add('E1_travel_reference',aligned.mlp_M4_full.to_numpy(float),old['tolerances'])
    for label,path in combined_runs.items():
        path=Path(path); new=verify_experiment(path,meta)
        # Capacity comparisons against E1 require matching widths, optimization and seed.
        require(new['model_config']==old['model_config'] and new['train_config']==old['train_config'] and new['tolerances']==old['tolerances'],'Reference architecture/training/tolerance mismatch')
        if any(new[k]!=old[k] for k in ('keras_version','backend','numpy_version','sklearn_version')):
            warnings.warn('Reference software versions differ; comparison is exploratory',RuntimeWarning)
        p=pd.read_csv(path/'oof_predictions.csv'); add(label,p.loc[p.domain.eq('travel'),'mlp_M4_full'].to_numpy(float),new['tolerances'])
    return pd.DataFrame(rows),pd.DataFrame(routes)
