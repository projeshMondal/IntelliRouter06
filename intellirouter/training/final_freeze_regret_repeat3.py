"""Stage 34: final eight-model freeze. Development-only, no inference APIs.
Nested grouped epoch selection by routing regret; OOF calibration and all-development refit.
Threshold transfer to refit is approximate; never tune on held-out workflows.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import joblib

OUT = Path('results/training/stage34_final_freeze_regret_repeat3_v2')
FIG = Path('results/training_figures/stage34_final_freeze_regret_repeat3_v2')
MODELS = {
    'C19': ('classification', ('trigger',), 'scenario_balanced', 3697),
    'C20': ('classification', ('trigger','history'), 'scenario_balanced', 6817),
    'C21': ('classification', ('trigger','graph'), 'scenario_balanced', 4657),
    'C16': ('classification', ('graph',), 'scenario_balanced', 1537),
    'C22': ('classification', ('trigger','history','graph'), 'scenario_balanced', 7777),
    'C26': ('classification', ('trigger','history','graph'), 'regret_only', 7777),
    'F19': ('regression', ('graph',), 'scenario_balanced', 1537),
    'F14': ('regression', ('trigger','history','graph'), 'scenario_balanced', 7777),
}
POLICY = dict(max_offload=.20, max_quality_drop=0., max_cer_increase=.01)
SEED=42
EPOCH_POLICY=dict(min_epochs=20, patience=15, max_epochs=100, budgets=[.10,.20,.30,.40,.50])
SCHEMA='intellirouter_final_freeze_regret_repeat3_v2'
LIMITATIONS = [
    'All 40 development scenarios contributed to earlier model selection. Nested epoch-selected OOF calibration is development evidence, not an unbiased final test.',
    'Epoch selection uses inner grouped validation; final refit uses median selected epoch. The optimal epoch can shift with training set size.',
    'Thresholds derived from grouped OOF scores are transferred unchanged to models refitted on all 4171 development rows. Score-distribution shift can change realized offload and quality.',
    'Quality and critical-error constraints are retrospective point estimates, not guarantees or statistical non-inferiority claims.',
    'Weighted classifier output is a preference score (1 minus sigmoid), not a calibrated probability.',
    'Costs are recorded model API costs; local/AWS compute costs and router overhead are excluded from development calibration.',
]

def require(ok,msg):
    if not bool(ok): raise ValueError(msg)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def clean(value):
    if isinstance(value,dict): return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)): return [clean(v) for v in value]
    if isinstance(value,np.generic): return clean(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def write_json(p,v): Path(p).write_text(json.dumps(clean(v),indent=2,allow_nan=False)+'\n',encoding='utf-8')

def verify_hashes(path,manifest):
    path=Path(path)
    actual={p.relative_to(path).as_posix():sha(p) for p in sorted(path.rglob('*')) if p.is_file() and p.name!='experiment_manifest.json'}
    require(actual==manifest['artifact_sha256'],'Artifact mismatch: '+str(path))

def choose_fixed_classifier(rows,branches):
    """Use every inner candidate, not outer outcomes or only fold winners."""
    required={False,True} if 'graph' in branches else {False}
    require(set(rows.graph_log.unique())==required and rows.status.eq('PASS').all(),'Unexpected graph candidate grid')
    table=[]
    for log,sub in rows.groupby('graph_log',sort=True):
        require(len(sub)==5 and set(sub.fold)==set(range(5)),'Expected all five inner folds per transform')
        keys=['mean_budget_regret','mean_budget_critical_error','mean_budget_macro_regret','average_precision']
        require(np.isfinite(sub[keys].to_numpy(float)).all(),'Invalid candidate metrics')
        epochs=sub.best_epoch.to_numpy(int); require((epochs>=1).all() and (epochs<=100).all(),'Invalid epoch')
        table.append(dict(graph_log=bool(log),epochs=int(np.median(epochs)),fold_epochs=epochs.tolist(),**{k:float(sub[k].mean()) for k in keys}))
    winner=min(table,key=lambda z:(z['mean_budget_regret'],z['mean_budget_critical_error'],z['mean_budget_macro_regret'],-z['average_precision'],z['graph_log']))
    return winner,table

def source_plan(root,data,mc,cfg,policy=None,epoch_policy=None):
    """Verify earlier reports and freeze hyperparameters using saved inner diagnostics."""
    from . import classification_ablation_repeat3 as a
    from . import regret_mlp_cv_repeat3 as prev
    from . import feature_cv_repeat3 as f
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); _,meta,prep,_=data
    policy=dict(POLICY if policy is None else policy)
    ep=validate_epoch_policy(EPOCH_POLICY if epoch_policy is None else epoch_policy)
    require(set(policy)==set(POLICY) and all(0<=v<=1 for v in policy.values()),'Invalid calibration policy')
    require(cfg.seed==SEED and cfg.max_epochs==100 and cfg.inner_fraction==.25,'Original experiment settings required')
    require(len(meta)==4171 and meta.scenario_id.nunique()==40 and meta.split.eq('train').all(),'Unexpected development data')
    q,policies,base=a.reference(root,data,mc,cfg)
    report=root/a.OUT/'report'; m=read_json(report/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classification_ablation_repeat3_report_v1' and m['rows']==len(meta) and m['fold_count']==5 and set(m['configurations'])==set(a.CONFIGS) and all(m.get(k)==v for k,v in base.items()),'Stage 32 report mismatch')
    verify_hashes(report,m)
    oof=pd.read_csv(report/'oof_predictions.csv'); require(oof[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(oof.quality_gap,meta.quality_gap,atol=1e-10,rtol=0),'Stage 32 OOF alignment')
    _,_,fbase=f.reference(root,data,mc,cfg)
    freg=root/f.OUT/'report'; fm=read_json(freg/'experiment_manifest.json'); require(fm['status']=='PASS' and fm['schema_version']=='feature_cv_repeat3_report_v1' and fm['rows']==len(meta) and fm['fold_count']==5 and all(fm.get(k)==v for k,v in fbase.items()),'Stage 27 report mismatch'); verify_hashes(freg,fm)
    foof=pd.read_csv(freg/'oof_predictions.csv'); require(foof[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(foof.quality_gap,meta.quality_gap,atol=1e-10,rtol=0),'Stage 27 OOF alignment')
    specs={}; details=[]
    for name,(kind,branches,weighting,params) in MODELS.items():
        if kind=='regression':
            path=root/f.OUT/name; pred=f.verify_config(path,meta,f.config_signature(fbase,name)); sm=sha(path/'experiment_manifest.json')
            require(sm==fm['configuration_manifests'][name] and np.allclose(pred.mlp,foof[name],atol=1e-10,rtol=0),'Regression reference mismatch '+name)
            epochs=[int(read_json(path/f'fold_{i}'/'training_history.json')['best_epochs']) for i in range(5)]
            require(all(1<=e<=cfg.max_epochs for e in epochs),'Regression epoch invalid')
            log=f.CONFIGS[name].graph_log; best=int(np.median(epochs)); candidates=[dict(graph_log=log,epochs=best,fold_epochs=epochs)]
        else:
            if name=='C16':
                path=root/prev.OUT/name; sm=sha(path/'experiment_manifest.json'); require(np.allclose(policies[name].score,oof[name],atol=1e-10,rtol=0),'C16 OOF mismatch')
                require(sm==base['reference_configuration_manifests'][name],'C16 source changed')
            else:
                path=root/a.OUT/name; pred=a.verify_config(path,meta,a.signature(base,name)); sm=sha(path/'experiment_manifest.json')
                require(sm==m['configuration_manifests'][name] and np.allclose(pred.score,oof[name],atol=1e-10,rtol=0),'Classification reference mismatch '+name)
            rows=pd.read_csv(path/'inner_candidate_metrics.csv'); winner,candidates=choose_fixed_classifier(rows,branches); log=winner['graph_log']; best=winner['epochs']; epochs=winner['fold_epochs']
        specs[name]=dict(model=name,kind=kind,branches=list(branches),weight_mode=weighting,parameters=params,graph_log=bool(log),historical_epochs=int(best),historical_fold_epochs=epochs,pca_dim=64 if any(b!='graph' for b in branches) else None,graph_columns=list(prep['feature_columns']) if 'graph' in branches else [],source_manifest_sha256=sm,score_kind='predicted_quality_gap' if kind=='regression' else 'one_minus_sigmoid')
        details.extend(dict(model=name,selected=z['graph_log']==log,**z) for z in candidates)
    import keras, sklearn
    sig=dict(schema_version=SCHEMA,models=list(MODELS),specs=specs,policy=policy,epoch_policy=ep,seed=SEED,model_config=asdict(mc),train_config=asdict(cfg),prepared_manifest_sha256=sha(root/d.R3/'preparation_manifest.json'),stage32_report_sha256=sha(report/'experiment_manifest.json'),stage27_report_sha256=sha(freg/'experiment_manifest.json'),implementation_sha256=sha(Path(__file__)),backend=keras.backend.backend(),versions=dict(keras=keras.__version__,numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__),heldout={k:list(v['heldout_scenarios']) for k,v in prep['domains'].items()})
    return clean(sig),pd.DataFrame(details)


def calibrate_scores(meta,scores,policy=None):
    """All attainable lower-score thresholds up to cap. Never split a score tie.
    Maximize recorded API savings subject to the common quality/CER constraints.
    None means SLM disabled, not a numerical threshold below observed scores.
    """
    p=POLICY if policy is None else policy
    require(set(p)==set(POLICY) and 0<=p['max_offload']<=1 and 0<=p['max_quality_drop']<=1 and 0<=p['max_cer_increase']<=1,'Invalid policy')
    scores=np.asarray(scores,float).reshape(-1); n=len(meta)
    require(n>0 and len(scores)==n and np.isfinite(scores).all(),'Invalid calibration scores')
    quality=meta[['llm_judge_quality_score','slm_judge_quality_score']].to_numpy(float)
    critical=meta[['llm_critical_error','slm_critical_error']].to_numpy()
    require(np.isin(critical,[0,1,False,True]).all(),'Critical flags must be boolean/0/1')
    critical=critical.astype(float); cost=meta[['llm_cost_usd','slm_cost_usd']].to_numpy(float)
    require(np.isfinite(quality).all() and ((quality>=0)&(quality<=1)).all() and np.isfinite(cost).all() and (cost>=0).all() and cost[:,0].sum()>0,'Invalid calibration telemetry')
    order=np.argsort(scores,kind='stable'); s=scores[order]; counts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1,n]; counts=counts[counts/n<=p['max_offload']+1e-12]
    q0=quality[:,0].mean(); e0=critical[:,0].mean(); c0=cost[:,0].sum()
    q=q0+np.r_[0,np.cumsum((quality[:,1]-quality[:,0])[order])][counts]/n
    e=e0+np.r_[0,np.cumsum((critical[:,1]-critical[:,0])[order])][counts]/n
    savings=np.r_[0,np.cumsum((cost[:,0]-cost[:,1])[order])][counts]/c0
    rows=pd.DataFrame(dict(offload_count=counts,offload_ratio=counts/n,score_threshold=[np.nan if k==0 else s[k-1] for k in counts],selected_quality=q,selected_critical_error_rate=e,api_cost_reduction=savings))
    rows['quality_delta_vs_llm']=q-q0; rows['cer_delta_vs_llm']=e-e0
    rows['feasible']=(q>=q0-p['max_quality_drop']-1e-12)&(e<=e0+p['max_cer_increase']+1e-12)
    require(rows.feasible.iloc[0],'Always-LLM must be feasible')
    best=rows[rows.feasible].sort_values(['api_cost_reduction','selected_quality','selected_critical_error_rate','offload_count'],ascending=[False,False,True,True],kind='stable').index[0]
    rows['selected']=rows.index==best; row=clean(rows.loc[best].to_dict()); threshold=row['score_threshold']
    mask=np.zeros(n,bool) if threshold is None else scores<=threshold
    require(int(mask.sum())==row['offload_count'],'Calibration mask mismatch')
    return row,rows,mask


def validate_epoch_policy(policy):
    p=clean(policy)
    require(set(p)==set(EPOCH_POLICY),'Unexpected epoch policy fields')
    require(all(type(p[k]) is int for k in ('min_epochs','patience','max_epochs')),'Epoch policy requires integers')
    require(1<=p['min_epochs']<=p['max_epochs']<=100 and 1<=p['patience']<=p['max_epochs'],'Invalid epoch policy')
    require(p['budgets']==EPOCH_POLICY['budgets'],'Keep historical rank budgets')
    return p


class EpochTracker:
    """Lexicographic selection: regret, CER, macro regret, earliest epoch.
    Count patience from last improvement, but never terminate before min_epochs.
    Track best from epoch 1, not just after the minimum observation window.
    """
    def __init__(self,policy):
        self.policy=validate_epoch_policy(policy); self.best_key=None; self.best_epoch=0; self.rows=[]
    def observe(self,epoch,metrics):
        require(epoch==len(self.rows)+1 and epoch<=self.policy['max_epochs'],'Invalid epoch sequence')
        key=tuple(float(metrics[k]) for k in ('mean_budget_regret','mean_budget_critical_error','mean_budget_macro_regret'))
        require(np.isfinite(key).all(),'Nonfinite validation routing metrics')
        improved=self.best_key is None or key<self.best_key
        if improved: self.best_key=key; self.best_epoch=epoch
        wait=epoch-self.best_epoch
        stop=epoch>=self.policy['max_epochs'] or (epoch>=self.policy['min_epochs'] and wait>=self.policy['patience'])
        self.rows.append(dict(epoch=epoch,**metrics,improved=improved,best_epoch_so_far=self.best_epoch,epochs_since_best=wait))
        return improved,stop


def _prepare_fit(arrays,meta,indices,columns,spec,mc):
    import keras
    from . import classification_ablation_repeat3 as a
    from . import classification_cv_repeat3 as clf
    from . import regret_mlp_cv_repeat3 as prev
    from . import feature_cv_repeat3 as f
    branches=tuple(spec['branches']); ix=np.asarray(indices,int)
    if spec['kind']=='regression':
        feature=f.CONFIGS[spec['model']]; require(feature.graph_log==spec['graph_log'] and tuple(feature.branches)==branches,'Regression feature spec mismatch')
        pre=f.FeaturePreprocessor(feature).fit(arrays,ix,columns,SEED)
    else:
        pre=a.BranchPreprocessor(branches,spec['graph_log']).fit(arrays,ix,columns,SEED)
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
    if spec['kind']=='regression': mod=f.build_model(feature,mc)
    elif spec['model']=='C16': mod=clf.build_mlp(mc)
    else: mod=a.build_mlp(branches,mc)
    require(mod.count_params()==spec['parameters'],'Architecture mismatch')
    return mod,pre


def _partition(arrays,meta,indices,columns,spec,pre):
    from . import regret_mlp_cv_repeat3 as prev
    from . import combined_cv_repeat2 as c
    ix=np.asarray(indices,int); x=pre.transform(arrays,ix,columns)
    if spec['model']=='C16': x=x['graph']
    if spec['kind']=='regression':
        y=arrays['y_quality_gap'][ix]; w=c.subset_weights(meta,ix,'scenario_balanced')
    else:
        y=prev.best_labels(meta.quality_gap)[ix]; w=prev.weights(meta,ix,spec['weight_mode']); prev.check_effective_classes(y,w); y=y.reshape(-1,1)
    return x,y,w


def _fit(arrays,meta,indices,columns,spec,mc,cfg,epochs):
    import keras
    mod,pre=_prepare_fit(arrays,meta,indices,columns,spec,mc)
    x,y,w=_partition(arrays,meta,indices,columns,spec,pre)
    h=mod.fit(x,y,sample_weight=w,epochs=epochs,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.TerminateOnNaN()])
    hist={k:list(map(float,v)) for k,v in h.history.items()}
    require(len(hist['loss'])==epochs and all(np.isfinite(v).all() for v in hist.values()),'Incomplete/nonfinite refit')
    return mod,pre,hist


def _check_disjoint(meta,tr,va):
    require(len(tr)>0 and len(va)>0 and not np.intersect1d(tr,va).size,'Invalid split')
    for key in ('scenario_id','leakage_group','trial_id','input_sha256'):
        require(not set(meta.iloc[tr][key])&set(meta.iloc[va][key]),'Leakage across split: '+key)


def select_epochs(arrays,meta,it,iv,columns,spec,mc,cfg,policy):
    import keras
    from . import classical_cv_repeat3 as r
    from . import regret_mlp_cv_repeat3 as prev
    _check_disjoint(meta,it,iv)
    mod,pre=_prepare_fit(arrays,meta,it,columns,spec,mc)
    require(np.array_equal(pre.fit_indices_,it),'Inner preprocessing leakage')
    x,y,w=_partition(arrays,meta,it,columns,spec,pre)
    vx,vy,vw=_partition(arrays,meta,iv,columns,spec,pre)
    sub=meta.iloc[iv]; tracker=EpochTracker(policy)
    require(list(r.BUDGETS)==policy['budgets'],'Historical budget grid differs')
    class RoutingStop(keras.callbacks.Callback):
        def __init__(self): super().__init__(); self.best_weights=None
        def on_epoch_end(self,epoch,logs=None):
            logs=logs if logs is not None else {}
            require(all(np.isfinite(float(v)) for v in logs.values()),'Nonfinite inner training metrics')
            raw=np.asarray(keras.ops.convert_to_numpy(self.model(vx,training=False)),float).reshape(-1)
            score=raw if spec['kind']=='regression' else 1-raw
            require(len(score)==len(iv) and np.isfinite(score).all(),'Invalid inner scores')
            metrics=prev.selection_metrics(sub,score)
            eligible=prev.eligibility_metrics(sub,score)
            metrics['roc_auc']=eligible['roc_auc']; metrics['average_precision']=eligible['average_precision']
            metrics.update({str(k):float(v) for k,v in logs.items()})
            improved,stop=tracker.observe(epoch+1,metrics)
            if improved: self.best_weights=self.model.get_weights()
            logs['val_routing_regret']=metrics['mean_budget_regret']; logs['val_routing_cer']=metrics['mean_budget_critical_error']
            if stop: self.model.stop_training=True
        def on_train_end(self,logs=None):
            if self.best_weights is not None: self.model.set_weights(self.best_weights)
    callback=RoutingStop()
    mod.fit(x,y,sample_weight=w,validation_data=(vx,vy,vw),epochs=policy['max_epochs'],batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.TerminateOnNaN(),callback])
    require(tracker.best_epoch>0 and len(tracker.rows)>=policy['min_epochs'],'Incomplete epoch selection')
    require(len(tracker.rows)==policy['max_epochs'] or len(tracker.rows)-tracker.best_epoch>=policy['patience'],'Unexpected training termination')
    best=tracker.best_epoch
    print(f'  Inner stopped at {len(tracker.rows)}; best regret epoch {best} ({tracker.best_key[0]:.6f})',flush=True)
    del mod,pre,callback; keras.backend.clear_session()
    return best,tracker.rows


def _scores(model,pre,arrays,indices,columns,spec,forward=False):
    x=pre.transform(arrays,indices,columns)
    if spec['model']=='C16': x=x['graph']
    if forward:
        import keras
        raw=np.asarray(keras.ops.convert_to_numpy(model(x,training=False)),float).reshape(-1)
    else:
        raw=np.asarray(model.predict(x,verbose=0),float).reshape(-1)
    p=raw if spec['kind']=='regression' else 1-raw
    lo=-1 if spec['kind']=='regression' else 0
    require(len(p)==len(indices) and np.isfinite(p).all() and ((p>=lo)&(p<=1)).all(),'Invalid model scores')
    return p

def verify_bundle(path,spec=None,signature=None):
    path=Path(path); m=read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']==SCHEMA and m['spec']['model'] in MODELS,'Invalid frozen bundle')
    if spec is not None: require(m['spec']==spec,'Frozen model configuration changed')
    if signature is not None: require(m['freeze_signature']==signature,'Freeze signature changed; use a new version directory')
    verify_hashes(path,m)
    require(m['training_rows']==4171 and m['training_scenarios']==40 and m['calibration_rows']==4171,'Incomplete training/calibration')
    t=m['score_threshold']; require(t is None or (np.isfinite(t) and (-1 if m['spec']['kind']=='regression' else 0)<=t<=1),'Invalid frozen threshold')
    kind,branches,weighting,params=MODELS[m['spec']['model']]
    require(m['spec']['kind']==kind and tuple(m['spec']['branches'])==branches and m['spec']['weight_mode']==weighting and m['spec']['parameters']==params,'Unexpected frozen architecture')
    require(m['score_orientation']=='lower_is_more_slm','Invalid score orientation')
    ep=validate_epoch_policy(m['freeze_signature']['epoch_policy']); selected=m['inner_best_epochs']
    require(len(selected)==5 and all(type(v) is int and 1<=v<=ep['max_epochs'] for v in selected) and m['final_epochs']==int(np.median(selected)),'Invalid selected epoch contract')
    return m

def run_model(root,data,name,mc,cfg,signature,output=None):
    import keras
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    from . import classical_cv_repeat3 as r
    root=Path(root); arrays,meta,m,_=data; spec=signature['specs'][name]; columns=m['feature_columns']; folds=meta.validation_fold.to_numpy(); ix=np.arange(len(meta)); require(set(folds)==set(range(5)),'Expected original five folds')
    out=Path(output) if output is not None else root/OUT; target=out/name
    if target.exists(): verify_bundle(target,spec,signature); print('Verified existing:',target); return target
    out.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.freeze_',dir=out))
    try:
        pred=np.full(len(meta),np.nan); hist={}; split=[]; epoch_rows=[]; selected_epochs=[]; ep=signature['epoch_policy']
        for fold in range(5):
            tr=ix[folds!=fold]; va=ix[folds==fold]
            _check_disjoint(meta,tr,va)
            it,iv=c.inner_indices(meta,tr,va,cfg)
            require(np.array_equal(np.sort(np.r_[it,iv]),tr),'Inner split must partition outer training only')
            _check_disjoint(meta,it,iv)
            print(f'{name} | calibration fold {fold} | log={spec["graph_log"]} | inner epoch selection',flush=True)
            best,curves=select_epochs(arrays,meta,it,iv,columns,spec,mc,cfg,ep)
            selected_epochs.append(best)
            epoch_rows.extend(dict(model=name,fold=fold,selected_epoch=(row['epoch']==best),**row) for row in curves)
            print(f'{name} | calibration fold {fold} | refit {best} epochs',flush=True)
            mod,pre,h=_fit(arrays,meta,tr,columns,spec,mc,cfg,best)
            require(np.array_equal(pre.fit_indices_,tr),'Unexpected preprocessing indices')
            pred[va]=_scores(mod,pre,arrays,va,columns,spec); hist[str(fold)]=h
            split.append(dict(fold=fold,train_indices=tr.tolist(),validation_indices=va.tolist(),inner_train_indices=it.tolist(),inner_validation_indices=iv.tolist(),best_epoch=best,observed_epochs=len(curves)))
            del mod,pre; keras.backend.clear_session()
        final_epochs=int(np.median(selected_epochs))
        require(np.isfinite(pred).all(),'Incomplete nested OOF')
        chosen,sweep,off=calibrate_scores(meta,pred,signature['policy']); threshold=chosen['score_threshold']; ev=r.DecisionEvaluator(meta)
        baseline=ev.stats(np.zeros(len(meta),bool)); stats=ev.stats(off)
        require(abs(stats['selected_quality']-chosen['selected_quality'])<1e-10 and abs(stats['selected_critical_error_rate']-chosen['selected_critical_error_rate'])<1e-10 and abs(stats['api_cost_reduction']-chosen['api_cost_reduction'])<1e-10,'Calibration metric mismatch')
        print(f'{name} | refit all {len(ix)} development rows | threshold={threshold} OOF offload={off.mean():.2%}',flush=True)
        mod,pre,h=_fit(arrays,meta,ix,columns,spec,mc,cfg,final_epochs); mod.summary(); require(np.array_equal(pre.fit_indices_,ix),'Final preprocessing fit incomplete')
        mod.save(stage/'model.keras'); joblib.dump(pre,stage/'feature_preprocessor.joblib')
        # Round-trip checks with unseen-to-loader raw inputs (development only).
        sample=ix[:min(16,len(ix))]; expected=_scores(mod,pre,arrays,sample,columns,spec)
        reloaded=keras.models.load_model(stage/'model.keras',compile=False); loaded_pre=joblib.load(stage/'feature_preprocessor.joblib'); actual=_scores(reloaded,loaded_pre,arrays,sample,columns,spec)
        require(np.allclose(expected,actual,rtol=1e-6,atol=1e-7),'Saved model/preprocessor roundtrip mismatch')
        forward=np.array([_scores(reloaded,loaded_pre,arrays,np.array([i]),columns,spec,forward=True)[0] for i in sample])
        require(np.allclose(actual,forward,rtol=1e-5,atol=1e-6),'Single-step forward score mismatch')
        fit_scores=_scores(reloaded,loaded_pre,arrays,ix,columns,spec); fit_off=np.zeros(len(ix),bool) if threshold is None else fit_scores<=threshold
        oof=meta[d.KEYS].copy(); oof['score']=pred; oof['route_slm']=off.astype(int); oof.to_csv(stage/'calibration_oof.csv',index=False)
        sweep.to_csv(stage/'threshold_sweep.csv',index=False)
        domain_rows=[]
        for domain,inds in c._subsets(meta):
            evaluator=r.DecisionEvaluator(meta.iloc[inds]); domain_rows.append(dict(model=name,domain=domain,policy='frozen_oof',**evaluator.stats(off[inds]))); domain_rows.append(dict(model=name,domain=domain,policy='always_llm',**evaluator.stats(np.zeros(len(inds),bool))))
        pd.DataFrame(domain_rows).to_csv(stage/'calibration_metrics.csv',index=False)
        pd.DataFrame(epoch_rows).to_csv(stage/'inner_epoch_metrics.csv',index=False)
        write_json(stage/'training_history.json',dict(fold_histories=hist,final_history=h,fold_splits=split,inner_best_epochs=selected_epochs,final_epochs=final_epochs))
        write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version=SCHEMA,spec=spec,freeze_signature=signature,score_orientation='lower_is_more_slm',score_threshold=threshold,inner_best_epochs=selected_epochs,final_epochs=final_epochs,training_rows=len(ix),training_scenarios=int(meta.scenario_id.nunique()),calibration_rows=len(ix),calibration_selected=chosen,calibration_metrics=stats,always_llm_metrics=baseline,final_in_sample_offload=float(fit_off.mean()),final_in_sample_offload_is_not_validation=True,pca_variance=pre.variance_summary(),roundtrip_max_abs_difference=float(np.max(np.abs(expected-actual))),single_step_max_abs_difference=float(np.max(np.abs(actual-forward))),limitations=LIMITATIONS,artifact_sha256=c.file_hashes(stage)))
        verify_bundle(stage,spec,signature); c.publish(stage,target)
    finally:
        shutil.rmtree(stage,ignore_errors=True); keras.backend.clear_session()
    return target

class FrozenRouter:
    """Load only a trusted local bundle; no training data or API calls.
    Raw feature arrays are unbatched (384 embeddings / ten graph counts).
    Integration must extract pre-decision features and handle exceptions fail-closed.
    """
    def __init__(self,path,expected_manifest_sha256=None):
        import keras
        path=Path(path)
        if expected_manifest_sha256 is not None: require(sha(path/'experiment_manifest.json')==expected_manifest_sha256,'Frozen model manifest changed')
        self.manifest=verify_bundle(path); self.spec=self.manifest['spec']; self.threshold=self.manifest['score_threshold']
        self.model=keras.models.load_model(path/'model.keras',compile=False); self.preprocessor=joblib.load(path/'feature_preprocessor.joblib')
        require(self.model.count_params()==self.spec['parameters'],'Model parameter mismatch')
    def score(self,features,graph_columns=()):
        require(set(features)==set(self.spec['branches']),'Exactly active raw branches required')
        require(tuple(graph_columns)==tuple(self.spec['graph_columns']),'Graph feature order mismatch')
        arrays={}
        for k,v in features.items():
            a=np.asarray(v,dtype=np.float32); require(a.shape==(10 if k=='graph' else 384,) and np.isfinite(a).all(),'Invalid raw feature: '+k); arrays['X_'+k]=a[None,:]
        return float(_scores(self.model,self.preprocessor,arrays,np.array([0]),graph_columns,self.spec,forward=True)[0])
    def decide(self,features,graph_columns=()):
        score=self.score(features,graph_columns); return dict(model=self.spec['model'],score=score,threshold=self.threshold,backend='slm' if self.threshold is not None and score<=self.threshold else 'llm')

def finalize(root,data,signature,details,output=None):
    from . import combined_cv_repeat2 as c
    out=Path(output) if output is not None else Path(root)/OUT; target=out/'report'; manifests={}; rows=[]; domains=[]; epochs=[]
    for name in MODELS:
        path=out/name; m=verify_bundle(path,signature['specs'][name],signature); manifests[name]=sha(path/'experiment_manifest.json'); s=m['spec']; q=m['calibration_metrics']; b=m['always_llm_metrics']
        rows.append(dict(model=name,kind=s['kind'],branches='+'.join(s['branches']),weight_mode=s['weight_mode'],graph_log=s['graph_log'],epochs=m['final_epochs'],historical_epochs=s['historical_epochs'],inner_best_epochs=json.dumps(m['inner_best_epochs']),parameters=s['parameters'],score_threshold=m['score_threshold'],slm_enabled=m['score_threshold'] is not None,**q,quality_delta_vs_llm=q['selected_quality']-b['selected_quality'],cer_delta_vs_llm=q['selected_critical_error_rate']-b['selected_critical_error_rate'],final_in_sample_offload=m['final_in_sample_offload']))
        domains.append(pd.read_csv(path/'calibration_metrics.csv')); epochs.append(pd.read_csv(path/'inner_epoch_metrics.csv'))
    sig=dict(freeze_signature=signature,model_manifests=manifests)
    if target.exists():
        m=read_json(target/'experiment_manifest.json'); require(m['status']=='PASS' and all(m.get(k)==v for k,v in sig.items()),'Existing report differs'); verify_hashes(target,m); return target
    stage=Path(tempfile.mkdtemp(prefix='.freeze_report_',dir=out))
    try:
        pd.DataFrame(rows).to_csv(stage/'frozen_model_summary.csv',index=False); pd.concat(domains,ignore_index=True).to_csv(stage/'domain_calibration_metrics.csv',index=False); details.to_csv(stage/'fixed_hyperparameter_selection.csv',index=False); pd.concat(epochs,ignore_index=True).to_csv(stage/'inner_epoch_metrics.csv',index=False)
        write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version=SCHEMA+'_report',**sig,limitations=LIMITATIONS,artifact_sha256=c.file_hashes(stage)))
        c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def verify_freeze(output):
    """Validate the complete frozen model set without reading training data."""
    output=Path(output); path=output/'report'; m=read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']==SCHEMA+'_report' and set(m['model_manifests'])==set(MODELS),'Invalid freeze report')
    verify_hashes(path,m); sig=m['freeze_signature']
    require(sig['models']==list(MODELS),'Incorrect frozen model list')
    for name,digest in m['model_manifests'].items():
        require(sha(output/name/'experiment_manifest.json')==digest,'Model manifest changed: '+name)
        verify_bundle(output/name,sig['specs'][name],sig)
    return m
