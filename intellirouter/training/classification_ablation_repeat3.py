"""Stage 32: classification branch ablations, immutable R3 grouped CV.
All scores lower-is-more-SLM; regret scores are not calibrated probabilities.
Only active branches are preprocessed. PCA and graph scaling fit train only.
"""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from . import classical_cv_repeat3 as r
from . import classification_cv_repeat3 as clf
from . import regret_mlp_cv_repeat3 as prev

OUT = Path('results/training/stage32_classification_ablation_medium_pca64_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage32_classification_ablation_medium_pca64_seed42_repeat3_v1')
CONFIGS = {
    'C19': ('C16', ('trigger',)),
    'C20': ('C16', ('trigger','history')),
    'C21': ('C16', ('trigger','graph')),
    'C22': ('C16', ('trigger','history','graph')),
    'C23': ('C17', ('trigger',)),
    'C24': ('C17', ('trigger','history')),
    'C25': ('C17', ('trigger','graph')),
    'C26': ('C17', ('trigger','history','graph')),
}
REFERENCES = ('F18','F19','C15','C16','C17')
BUDGETS = r.BUDGETS
SEED = r.SEED
PCA_DIM = 64
require = r.require
best_labels = prev.best_labels
weights = prev.weights
check_effective_classes = prev.check_effective_classes
eligibility_metrics = prev.eligibility_metrics
selection_metrics = prev.selection_metrics

def mode(name):
    return prev.CONFIGS[CONFIGS[name][0]]

def transforms(branches):
    return (False,True) if 'graph' in branches else (False,)

class BranchPreprocessor:
    def __init__(self, branches, graph_log=False, pca_dim=PCA_DIM):
        self.branches=tuple(branches); self.graph_log=bool(graph_log); self.pca_dim=pca_dim
        require(bool(self.branches) and len(set(self.branches))==len(self.branches) and set(self.branches)<={'trigger','history','graph'},'Invalid branches')
        require(not self.graph_log or 'graph' in self.branches,'Graph log without graph branch')
    def fit(self,arrays,idx,columns,seed=SEED):
        self.fit_indices_=np.asarray(idx,dtype=int).copy()
        self.pca_={}; self.graph_=None
        for b in self.branches:
            x=np.asarray(arrays['X_'+b])[idx]
            if b=='graph': self.graph_=r.GraphPreprocessor(self.graph_log,columns).fit(x,columns)
            else:
                require(x.ndim==2 and x.shape[1]==384 and np.isfinite(x).all() and min(x.shape)>=self.pca_dim,'Invalid semantic PCA input: '+b)
                self.pca_[b]=PCA(n_components=self.pca_dim,svd_solver='randomized',random_state=seed,whiten=False).fit(x)
        return self
    def transform(self,arrays,idx,columns):
        out={}
        for b in self.branches:
            x=np.asarray(arrays['X_'+b])[idx]
            z=self.graph_.transform(x,columns) if b=='graph' else self.pca_[b].transform(x)
            out[b]=np.asarray(z,dtype=np.float32)
            require(np.isfinite(out[b]).all(),'Nonfinite features: '+b)
        return out
    def variance_summary(self):
        return {b:float(p.explained_variance_ratio_.sum()) for b,p in self.pca_.items()}

def fit_inputs(arrays,tr,va,columns,branches,log,pca_dim=PCA_DIM):
    tr,va=np.asarray(tr,dtype=int),np.asarray(va,dtype=int)
    n=len(arrays['X_'+branches[0]])
    require(tr.ndim==va.ndim==1 and len(tr)>0 and len(va)>0 and len(np.unique(tr))==len(tr) and len(np.unique(va))==len(va) and min(tr.min(),va.min())>=0 and max(tr.max(),va.max())<n,'Invalid split')
    require(not np.intersect1d(tr,va).size,'Preprocessing fit/apply overlap')
    pre=BranchPreprocessor(branches,log,pca_dim).fit(arrays,tr,columns)
    return pre.transform(arrays,tr,columns),pre.transform(arrays,va,columns),pre

def build_mlp(branches,mc,pca_dim=PCA_DIM):
    import keras
    from keras import layers
    inputs={}; outputs=[]
    for b in branches:
        inputs[b]=keras.Input(shape=(10 if b=='graph' else pca_dim,),name=b)
        x=inputs[b]
        for i,n in enumerate(mc.graph_units if b=='graph' else mc.embedding_units):
            x=layers.Dense(n,activation='relu',name=f'{b}_dense_{i}')(x)
        outputs.append(x)
    x=outputs[0] if len(outputs)==1 else layers.Concatenate(name='fusion')(outputs)
    for i,n in enumerate(mc.shared_units):
        x=layers.Dense(n,activation='relu',name=f'shared_dense_{i}')(x)
        if i==0 and mc.dropout: x=layers.Dropout(mc.dropout,name='shared_dropout')(x)
    out=layers.Dense(1,activation='sigmoid',name='slm_eligibility')(x)
    model=keras.Model(inputs=inputs,outputs=out,name='IntelliRouterBranchClassifier')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=mc.learning_rate,weight_decay=mc.weight_decay),loss='binary_crossentropy',metrics=[keras.metrics.BinaryAccuracy(name='accuracy'),keras.metrics.AUC(name='auc')])
    return model

def train_mlp(x,y,w,mc,cfg,branches,validation=None,epochs=None,pca_dim=PCA_DIM):
    import keras
    check_effective_classes(y,w)
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
    model=build_mlp(branches,mc,pca_dim)
    callbacks=[keras.callbacks.TerminateOnNaN()]; kwargs={}
    if validation is not None:
        kwargs['validation_data']=validation
        callbacks.append(keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,restore_best_weights=True))
    h=model.fit(x,y.reshape(-1,1),sample_weight=w,epochs=cfg.max_epochs if epochs is None else epochs,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=callbacks,**kwargs)
    hist={k:list(map(float,v)) for k,v in h.history.items()}
    require(bool(hist['loss']) and all(np.isfinite(v).all() for v in hist.values()),'Nonfinite MLP history')
    best=int(np.argmin(hist['val_loss']))+1 if validation is not None else epochs
    if validation is None: require(len(hist['loss'])==epochs,'Incomplete refit')
    return model,hist,best

def predict_score(model,x):
    p=1-np.asarray(model.predict(x,verbose=0),float).reshape(-1)
    require(len(p)==len(next(iter(x.values()))) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all(),'Invalid score')
    return p

def reference(root,data,mc,cfg):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); _,meta,_,_=data
    q,cp,oldbase=prev.reference(root,data,mc,cfg)
    path=root/prev.OUT/'report'; m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='regret_mlp_cv_repeat3_report_v1' and m['rows']==len(meta) and m['fold_count']==5 and set(m['configurations'])==set(prev.CONFIGS) and all(m.get(k)==v for k,v in oldbase.items()) and c.file_hashes(path)==m['artifact_sha256'],'Stage 31 report mismatch')
    p=pd.read_csv(path/'oof_predictions.csv')
    require(p[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,atol=1e-10,rtol=0),'Stage 31 OOF mismatch')
    policies={'C15':cp}; hashes={}
    for name in ('F18','F19','C15'):
        require(np.allclose(p[name],q[name],atol=1e-10,rtol=0),'Earlier reference mismatch: '+name)
    for name in ('C16','C17'):
        dest=root/prev.OUT/name; z=prev.verify_config(dest,meta,prev.signature(oldbase,name))
        hashes[name]=c.sha(dest/'experiment_manifest.json')
        require(hashes[name]==m['configuration_manifests'][name] and np.allclose(z.score,p[name],atol=1e-10,rtol=0),'Stage 31 configuration mismatch: '+name)
        policies[name]=z
    cal=root/prev.OUT/'regression_calibration'; cm=c.read_json(cal/'experiment_manifest.json')
    require(cm['status']=='PASS' and cm['schema_version']=='regret_mlp_reference_calibration_v1' and all(cm.get(k)==v for k,v in oldbase.items()) and c.file_hashes(cal)==cm['artifact_sha256'] and c.sha(cal/'experiment_manifest.json')==m['reference_calibration_sha256'],'Calibration mismatch')
    for name in ('F18','F19'):
        z=pd.read_csv(cal/(name+'.csv')); require(z[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(z.score,p[name],atol=1e-10,rtol=0),'Regression calibration alignment'); policies[name]=z
    for name,z in policies.items():
        for b in BUDGETS: require(z[f'offload_{int(b*100)}'].isin([0,1]).all(),'Invalid reference mask: '+name)
    sig=dict(stage31_manifest_sha256=c.sha(path/'experiment_manifest.json'),stage31_signature=oldbase,reference_configuration_manifests=hashes,reference_calibration_sha256=c.sha(cal/'experiment_manifest.json'),implementation_sha256=c.sha(Path(__file__)),configurations_spec=CONFIGS,pca_dim=PCA_DIM,pca_seed=SEED,seed=SEED,budgets=list(BUDGETS),true_tolerance=r.TRUE_TOLERANCE,target='gap<=0',epoch_selection='weighted_inner_BCE',selection='rank_budget_micro_regret_then_CER_macro_regret_AP_candidate')
    return p,policies,json.loads(json.dumps(sig))

def signature(base,name):
    return dict(**base,configuration=name,parent=CONFIGS[name][0],branches=list(CONFIGS[name][1]),weight_mode=mode(name))

def verify_config(path,meta,sig):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classification_ablation_repeat3_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Stage 32 configuration mismatch: '+str(path))
    p=pd.read_csv(path/'oof_predictions.csv')
    require(p[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10) and p.score.between(0,1).all() and np.array_equal(p.best_model_label,best_labels(meta.quality_gap)),'Invalid OOF scores')
    for b in BUDGETS: require(p[f'offload_{int(b*100)}'].isin([0,1]).all(),'Invalid policy')
    return p


def run_config(root,data,name,mc,cfg,base,output=None):
    import keras
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); arrays,meta,m,_=data; sig=signature(base,name)
    require(cfg.seed==SEED and cfg.inner_fraction==.25,'Original split required')
    output=Path(output) if output is not None else root/OUT; target=output/name
    if target.exists(): verify_config(target,meta,sig); print('Verified existing:',target); return target
    output.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.c32_',dir=output))
    branches=CONFIGS[name][1]; y=best_labels(meta.quality_gap); cols=m['feature_columns']; folds=meta.validation_fold.to_numpy()
    require(tuple(cols)==tuple(c.GRAPH_COLUMNS),'Graph schema mismatch')
    require(set(folds)==set(range(5)),'Expected five fixed outer folds')
    pred=np.full(len(meta),np.nan); policies={b:np.full(len(meta),-1,int) for b in BUDGETS}
    tuning=[]; selections=[]; diagnostics=[]; calibration=[]; weight_rows=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold); it,iv=c.inner_indices(meta,tr,va,cfg)
            iw,vw,ow=(weights(meta,i,mode(name)) for i in (it,iv,tr))
            for part,ix,w in [('inner_train',it,iw),('inner_val',iv,vw),('outer_train',tr,ow)]:
                check_effective_classes(y[ix],w)
                weight_rows.append(dict(configuration=name,fold=int(fold),partition=part,rows=len(ix),zero_weights=int((w==0).sum()),effective_sample_size=float(w.sum()**2/np.square(w.astype(float)).sum()),positive_weight_fraction=float(w[y[ix]==1].sum()/w.sum())))
            rows=[]; histories={}; scores={}; variances={}
            print(f'{name} | fold {fold} | train {len(tr)} validation {len(va)}',flush=True)
            for k,log in enumerate(transforms(branches)):
                a,b,ip=fit_inputs(arrays,it,iv,cols,branches,log)
                mod,h,best=train_mlp(a,y[it],iw,mc,cfg,branches,validation=(b,y[iv].reshape(-1,1),vw))
                p=predict_score(mod,b); histories[k]=h; scores[k]=p; variances[k]=ip.variance_summary()
                rows.append(dict(configuration=name,fold=int(fold),candidate=k,graph_log=log,status='PASS',best_epoch=best,**selection_metrics(meta.iloc[iv],p)))
                del mod; keras.backend.clear_session()
            winner=clf.choose_candidate(rows); win=int(winner['candidate']); log=bool(winner['graph_log']); best=int(winner['best_epoch'])
            for row in rows: row['selected']=row['candidate']==win
            tuning.extend(rows); selections.append(dict(winner))
            a,b,pre=fit_inputs(arrays,tr,va,cols,branches,log)
            mod,refit,_=train_mlp(a,y[tr],ow,mc,cfg,branches,epochs=best)
            if fold==0: mod.summary()
            tp=predict_score(mod,a); vp=predict_score(mod,b)
            require(not np.isfinite(pred[va]).any(),'Duplicate OOF'); pred[va]=vp
            for budget in BUDGETS:
                threshold,inner_off=r.threshold_for_budget(scores[win],budget); off=vp<=threshold; policies[budget][va]=off.astype(int)
                calibration.append(dict(configuration=name,fold=int(fold),target_offload=budget,score_threshold=threshold,inner_offload=inner_off,**r.DecisionEvaluator(meta.iloc[va]).stats(off)))
            mt=eligibility_metrics(meta.iloc[tr],tp); mv=eligibility_metrics(meta.iloc[va],vp)
            diagnostics.append(dict(configuration=name,fold=int(fold),graph_log=log,best_epoch=best,parameters=mod.count_params(),train_average_precision=mt['average_precision'],val_average_precision=mv['average_precision'],train_roc_auc=mt['roc_auc'],val_roc_auc=mv['roc_auc']))
            dest=stage/f'fold_{fold}'; dest.mkdir(); mod.save(dest/'model.keras'); joblib.dump(pre,dest/'feature_preprocessor.joblib')
            pd.DataFrame({'sample_index':meta.iloc[iv].sample_index.to_numpy(),'score':scores[win]}).to_csv(dest/'inner_scores.csv',index=False)
            c.write_json(dest/'training_history.json',dict(best_epochs=best,inner_history=histories[win],refit_history=refit,all_candidate_histories={str(k):v for k,v in histories.items()}))
            c.write_json(dest/'fit_info.json',dict(selected_candidate=win,graph_log=log,best_epoch=best,weight_mode=mode(name),inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),branches=list(branches),pca_dim=PCA_DIM,inner_pca_variance=variances[win],outer_pca_variance=pre.variance_summary(),graph_features=list(cols) if 'graph' in branches else [],graph_constant_mask=pre.graph_.constant_mask_.tolist() if pre.graph_ is not None else []))
            print(f'  log={log} best epoch={best} inner regret={winner["mean_budget_regret"]:.5f}',flush=True)
            del mod; keras.backend.clear_session()
        require(np.isfinite(pred).all() and all(np.isin(p,[0,1]).all() for p in policies.values()),'Incomplete OOF')
        oof=meta[d.KEYS].copy(); oof['best_model_label']=y; oof['score']=pred
        for b,off in policies.items(): oof[f'offload_{int(b*100)}']=off
        tables=dict(oof_predictions=oof,inner_candidate_metrics=pd.DataFrame(tuning),selected_hyperparameters=pd.DataFrame(selections),classification_diagnostics=pd.DataFrame(diagnostics),calibration_fold_metrics=pd.DataFrame(calibration),weight_diagnostics=pd.DataFrame(weight_rows))
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classification_ablation_repeat3_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def create_report(root,data,names,ref,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); _,meta,_,_=data; q,cp,base=ref; names=tuple(k for k in CONFIGS if k in names)
    require(bool(names),'No new configurations')
    output=Path(output) if output is not None else root/OUT; report=output/('report' if set(names)==set(CONFIGS) else 'report_'+'_'.join(names))
    preds={k:q[k].to_numpy(float) for k in REFERENCES}; policies=dict(cp); hashes={}; tables_in={k:[] for k in ('inner_candidate_metrics','selected_hyperparameters','classification_diagnostics','calibration_fold_metrics','weight_diagnostics')}
    prior=root/prev.OUT/'report'
    for k in tables_in:
        a=pd.read_csv(prior/(k+'.csv')); tables_in[k].append(a[a.configuration.isin(REFERENCES)])
    for name in names:
        path=output/name; p=verify_config(path,meta,signature(base,name)); preds[name]=p.score.to_numpy(float); policies[name]=p; hashes[name]=c.sha(path/'experiment_manifest.json')
        for k in tables_in: tables_in[k].append(pd.read_csv(path/(k+'.csv')))
    sig=dict(**base,configurations=list(names),configuration_manifests=hashes)
    if report.exists():
        m=c.read_json(report/'experiment_manifest.json'); require(m['status']=='PASS' and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(report)==m['artifact_sha256'],'Report mismatch'); return report
    folds=meta.validation_fold.to_numpy(); ranks=[]; fold_rows=[]; scenario_rows=[]; calibrated=[]; metrics=[]; fixed=[]
    for name,p in dict(**preds,random_offload=np.zeros(len(meta)),oracle_rank=meta.quality_gap.to_numpy(float)).items():
        for domain,ix in c._subsets(meta):
            sub=meta.iloc[ix]; ev=r.DecisionEvaluator(sub)
            ranks.extend(dict(model=name,domain=domain,**z) for z in r.budget_metrics(sub,p[ix]))
            if name in preds:
                metrics.append(dict(model=name,domain=domain,**eligibility_metrics(sub,p[ix])))
                for b in BUDGETS:
                    off=policies[name][f'offload_{int(b*100)}'].to_numpy(int)[ix]; require(np.isin(off,[0,1]).all(),'Invalid mask')
                    calibrated.append(dict(model=name,domain=domain,target_offload=b,**ev.stats(off.astype(bool))))
                t=r.TRUE_TOLERANCE if name in ('F18','F19') else .5
                fixed.append(dict(model=name,domain=domain,score_threshold=t,**ev.stats(p[ix]<=t)))
            for fold in sorted(set(folds)):
                fi=ix[folds[ix]==fold]
                fold_rows.extend(dict(model=name,domain=domain,fold=int(fold),**z) for z in r.budget_metrics(meta.iloc[fi],p[fi]))
        order=r.rank_order(meta,p)
        for b in BUDGETS:
            off,_=r.budget_mask(p,order,b)
            for sid,sub in meta.groupby('scenario_id',sort=True):
                ix=sub.index.to_numpy(); scenario_rows.append(dict(model=name,domain=sub.domain.iloc[0],scenario_id=sid,target_offload=b,**r.DecisionEvaluator(sub).stats(off[ix])))
    for domain,ix in c._subsets(meta):
        ev=r.DecisionEvaluator(meta.iloc[ix]); fixed.extend([dict(model='always_llm',domain=domain,score_threshold=None,**ev.stats(np.zeros(len(ix),bool))),dict(model='always_slm',domain=domain,score_threshold=None,**ev.stats(np.ones(len(ix),bool)))])
    rank=pd.DataFrame(ranks); summary=rank.query("domain=='combined'").groupby('model',as_index=False).agg(mean_budget_regret=('regret_vs_best','mean'),mean_budget_macro_regret=('scenario_macro_regret_vs_best','mean'),mean_budget_critical_error=('selected_critical_error_rate','mean'),mean_budget_selected_quality=('selected_quality','mean'),mean_budget_cost_reduction=('api_cost_reduction','mean')).sort_values('mean_budget_regret')
    # Compare families at identical rank budgets, positive reduction means improvement.
    effects=[]
    for parent,ids in [('C16',('C19','C20','C21','C22')),('C17',('C23','C24','C25','C26'))]:
        t,th,tg,full=ids
        for a,b,effect in [(parent,t,'replace_graph_with_trigger'),(parent,tg,'add_trigger_to_graph'),(t,th,'add_history_to_trigger'),(t,tg,'add_graph_to_trigger'),(th,full,'add_graph_to_semantics'),(tg,full,'add_history_to_trigger_graph'),(parent,full,'add_both_semantics_to_graph')]:
            if a not in preds or b not in preds: continue
            x=rank[rank.model.eq(a)]; z=rank[rank.model.eq(b)]
            for domain in ('combined','travel','mortgage'):
                aa=x[x.domain.eq(domain)].sort_values('target_offload'); bb=z[z.domain.eq(domain)].sort_values('target_offload')
                effects.append(dict(objective=parent,before=a,after=b,effect=effect,domain=domain,mean_regret_reduction=float((aa.regret_vs_best.to_numpy()-bb.regret_vs_best.to_numpy()).mean()),mean_macro_regret_reduction=float((aa.scenario_macro_regret_vs_best.to_numpy()-bb.scenario_macro_regret_vs_best.to_numpy()).mean()),mean_critical_error_reduction=float((aa.selected_critical_error_rate.to_numpy()-bb.selected_critical_error_rate.to_numpy()).mean())))
    pca_rows=[]
    for name in names:
        for fold in range(5):
            info=c.read_json(output/name/f'fold_{fold}'/'fit_info.json')
            for partition,key in [('inner_train','inner_pca_variance'),('outer_train','outer_pca_variance')]:
                for branch,var in info[key].items(): pca_rows.append(dict(configuration=name,fold=fold,partition=partition,branch=branch,explained_variance=var))
    oof=meta[d.KEYS].copy(); oof['best_model_label']=best_labels(meta.quality_gap); oof['eligible']=clf.labels(meta)
    for name,p in preds.items(): oof[name]=p
    tables=dict(branch_effects=pd.DataFrame(effects),pca_variance=pd.DataFrame(pca_rows),oof_predictions=oof,rank_budget_metrics=rank,rank_budget_summary=summary,rank_budget_fold_metrics=pd.DataFrame(fold_rows),rank_budget_scenario_metrics=pd.DataFrame(scenario_rows),calibrated_policy_metrics=pd.DataFrame(calibrated),native_policy_metrics=pd.DataFrame(fixed),eligibility_ranking_metrics=pd.DataFrame(metrics),reference_replay_diagnostics=pd.read_csv(prior/'reference_replay_diagnostics.csv'),**{k:pd.concat(v,ignore_index=True) for k,v in tables_in.items()})
    stage=Path(tempfile.mkdtemp(prefix='.c32_report_',dir=output))
    try:
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classification_ablation_repeat3_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF, single seed, no live workflow results.','C16/C17 and C19-C26 use best-model labels; C15 uses tolerance labels. Common evaluation uses tolerance .05. Weighted scores are not probabilities.','PCA64 fitted independently on active semantic branches. Graph transform selected on inner regret; semantic-only has one candidate. Parameter counts differ by branch set. Zero-gap samples have zero regret weight.','Rank budgets are retrospective; inner-calibrated thresholds may miss intended offload. F18/F19 inner scores are replays; see replay diagnostics.','Step telemetry excludes router overhead and local compute costs; not end-to-end latency.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
