"""Stage 30: graph-only SLM eligibility classifiers, fixed grouped nested CV.
Lower routing score means more eligible. Scores are NOT quality-gap estimates.
"""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import tempfile
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, confusion_matrix)
from . import classical_cv_repeat3 as r

OUT = Path('results/training/stage30_classification_graph_g10_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage30_classification_graph_g10_seed42_repeat3_v1')
SEED = r.SEED
BUDGETS = r.BUDGETS
TRUE_TOLERANCE = r.TRUE_TOLERANCE
WEIGHTING = r.WEIGHTING
ALGORITHMS = {'C9':'Logistic Regression','C10':'Linear SVM','C11':'RBF SVM',
              'C12':'Random Forest','C13':'Extra Trees','C14':'XGBoost','C15':'MLP classifier'}
GRIDS = {
    'C9':[dict(C=c) for c in (.01,.1,1.,10.)],
    'C10':[dict(C=c) for c in (.01,.1,1.,10.)],
    'C11':[dict(C=c,gamma=g) for c in (.1,1.,10.) for g in ('scale',.1)],
    'C12':r.GRIDS['C5'], 'C13':r.GRIDS['C6'], 'C14':r.GRIDS['C8'],
    'C15':[{}],
}
REFERENCES = ('M5_graph_only_G10','F18','F19','C1','C6')
PROBABILITY = ('C9','C12','C13','C14','C15')

def require(condition,message):
    if not condition: raise ValueError(message)


def labels(meta):
    gap=meta.quality_gap.to_numpy(float)
    require(np.isfinite(gap).all(),'Nonfinite quality gap')
    return (gap<=TRUE_TOLERANCE+1e-12).astype(np.int32)


def candidates(name):
    return [dict(graph_log=log,params=dict(p)) for log in (False,True) for p in GRIDS[name]]


def score_kind(name):
    return 'probability_complement' if name in PROBABILITY else 'negative_margin' if name in ('C10','C11') else 'quality_gap'


def native_threshold(name):
    return .5 if name in PROBABILITY else 0. if name in ('C10','C11') else TRUE_TOLERANCE


def estimator(name,params):
    p=dict(params)
    if name=='C9': return LogisticRegression(**p,solver='lbfgs',max_iter=10000,random_state=SEED)
    if name=='C10': return LinearSVC(**p,dual='auto',max_iter=50000,random_state=SEED)
    if name=='C11': return SVC(**p,kernel='rbf',probability=False)
    if name=='C12': return RandomForestClassifier(**p,n_jobs=1,random_state=SEED)
    if name=='C13': return ExtraTreesClassifier(**p,n_jobs=1,random_state=SEED)
    if name=='C14':
        from xgboost import XGBClassifier
        return XGBClassifier(**p,n_jobs=1,random_state=SEED,tree_method='hist',objective='binary:logistic',eval_metric='logloss',verbosity=0)
    raise ValueError('Not a classical classifier: '+name)


def fit_checked(name,params,x,y,w):
    require(np.array_equal(np.unique(y),[0,1]),'Both classes required for training')
    mod=estimator(name,params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        mod.fit(x,y,sample_weight=w)
    return mod,[str(v.message) for v in caught],any(issubclass(v.category,ConvergenceWarning) for v in caught)


def predict_score(name,model,x):
    if name=='C15': p=1-np.asarray(model.predict(x,verbose=0),float).reshape(-1)
    elif name in PROBABILITY:
        require(np.array_equal(model.classes_,[0,1]),'Unexpected classifier class order')
        p=1-np.asarray(model.predict_proba(x),float)[:,1]
    else:
        require(np.array_equal(model.classes_,[0,1]),'Unexpected SVM class order')
        p=-np.asarray(model.decision_function(x),float).reshape(-1)
    require(len(p)==len(x) and np.isfinite(p).all(),'Invalid classification score')
    if name in PROBABILITY: require(((p>=0)&(p<=1)).all(),'Probability range violation')
    return p


def classifier_metrics(y,score,name):
    y=np.asarray(y,int); p=np.asarray(score,float).reshape(-1)
    require(y.shape==p.shape and np.isfinite(p).all() and np.isin(y,[0,1]).all(),'Invalid classification input')
    pred=(p<=native_threshold(name)).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    both=len(np.unique(y))==2
    d=dict(rows=len(y),eligible_rate=float(y.mean()),predicted_eligible_rate=float(pred.mean()),
           accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float(balanced_accuracy_score(y,pred)) if both else np.nan,
           precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),
           f1=float(f1_score(y,pred,zero_division=0)),roc_auc=float(roc_auc_score(y,-p)) if both else np.nan,
           average_precision=float(average_precision_score(y,-p)) if both else np.nan,
           tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),score_kind=score_kind(name),native_threshold=native_threshold(name))
    # Weighted training scores need not be calibrated on the unweighted distribution.
    d['brier']=float(brier_score_loss(y,1-p)) if name in PROBABILITY else np.nan
    d['log_loss']=float(log_loss(y,np.column_stack((p,1-p)),labels=[0,1])) if name in PROBABILITY else np.nan
    return d


def selection_metrics(meta,p,y):
    a=r.budget_metrics(meta,p)
    return dict(mean_budget_regret=float(np.mean([z['regret_vs_best'] for z in a])),
                mean_budget_critical_error=float(np.mean([z['selected_critical_error_rate'] for z in a])),
                mean_budget_macro_regret=float(np.mean([z['scenario_macro_regret_vs_best'] for z in a])),
                average_precision=float(average_precision_score(y,-p)) if len(np.unique(y))==2 else 0.)


def choose_candidate(rows):
    valid=[v for v in rows if v['status']=='PASS']
    require(bool(valid),'No successful inner candidate')
    return min(valid,key=lambda v:(v['mean_budget_regret'],v['mean_budget_critical_error'],v['mean_budget_macro_regret'],-v['average_precision'],v['candidate']))


def build_mlp(mc):
    import keras
    from keras import layers
    inputs=keras.Input(shape=(10,),name='graph'); x=inputs
    for i,n in enumerate(mc.graph_units): x=layers.Dense(n,activation='relu',name=f'graph_dense_{i}')(x)
    for i,n in enumerate(mc.shared_units):
        x=layers.Dense(n,activation='relu',name=f'shared_dense_{i}')(x)
        if i==0 and mc.dropout: x=layers.Dropout(mc.dropout,name='shared_dropout')(x)
    out=layers.Dense(1,activation='sigmoid',name='slm_eligibility')(x)
    mod=keras.Model(inputs=inputs,outputs=out,name='IntelliRouterEligibilityMLP')
    mod.compile(optimizer=keras.optimizers.AdamW(learning_rate=mc.learning_rate,weight_decay=mc.weight_decay),
                loss='binary_crossentropy',metrics=[keras.metrics.BinaryAccuracy(name='accuracy'),keras.metrics.AUC(name='auc')])
    return mod


def train_mlp(x,y,w,mc,cfg,validation=None,epochs=None):
    import keras
    require(np.array_equal(np.unique(y),[0,1]),'Both classes required for training')
    keras.backend.clear_session(); keras.utils.set_random_seed(SEED)
    model=build_mlp(mc)
    callbacks=[keras.callbacks.TerminateOnNaN()]
    kwargs={}
    if validation is not None:
        vx,vy,vw=validation
        kwargs['validation_data']=(vx,vy,vw)
        callbacks.append(keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,restore_best_weights=True))
    h=model.fit(x,y.reshape(-1,1),sample_weight=w,epochs=cfg.max_epochs if epochs is None else epochs,
                batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=callbacks,**kwargs)
    hist={k:list(map(float,v)) for k,v in h.history.items()}
    require(bool(hist['loss']) and all(np.isfinite(v).all() for v in hist.values()),'Nonfinite MLP history')
    if validation is not None:
        best=int(np.argmin(hist['val_loss']))+1
    else:
        require(len(hist['loss'])==epochs,'Incomplete MLP refit'); best=epochs
    return model,hist,best


def reference(root,data,mc,cfg):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    root=Path(root); _,meta,_,_=data
    p,_,base=r.reference(root,data,mc,cfg,list(r.ALGORITHMS))
    path=root/r.OUT/'report'; m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classical_cv_repeat3_report_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in base.items()) and set(m['configurations'])==set(r.ALGORITHMS) and c.file_hashes(path)==m['artifact_sha256'],'Stage 29 report mismatch')
    q=pd.read_csv(path/'oof_predictions.csv')
    require(q[r3.KEYS[:-1]].equals(meta[r3.KEYS[:-1]]) and np.allclose(q.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'Reference OOF mismatch')
    for name in r.REFERENCES:
        require(np.allclose(q[name],p[name],rtol=0,atol=1e-10),'Reference prediction changed: '+name)
    for name in r.ALGORITHMS:
        d=root/r.OUT/name; pred=r.verify_config(d,meta,r.signature(base,name))
        require(c.sha(d/'experiment_manifest.json')==m['configuration_manifests'][name] and np.allclose(pred.prediction,q[name],rtol=0,atol=1e-10),'Stage 29 configuration mismatch: '+name)
    sig=dict(stage29_manifest_sha256=c.sha(path/'experiment_manifest.json'),stage29_signature=base,
             implementation_sha256=c.sha(Path(__file__)),weighting=WEIGHTING,seed=SEED,
             budgets=list(BUDGETS),true_tolerance=TRUE_TOLERANCE,grids=GRIDS,
             selection='rank_budget_micro_regret_then_CER_macro_regret_AP_candidate',
             mlp_epoch_selection='minimum_inner_weighted_BCE',tie_break='sha256(inference_id), ascending')
    return q,json.loads(json.dumps(sig))


def signature(base,name): return dict(**base,configuration=name,algorithm=ALGORITHMS[name],score_kind=score_kind(name))


def verify_config(path,meta,sig):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classification_cv_repeat3_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Run mismatch: '+str(path))
    p=pd.read_csv(path/'oof_predictions.csv')
    require(p[r3.KEYS[:-1]].equals(meta[r3.KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10) and np.array_equal(p.eligible,labels(meta)) and np.isfinite(p.score).all(),'OOF mismatch')
    if sig['configuration'] in PROBABILITY: require(p.score.between(0,1).all(),'Invalid probability complement')
    for b in BUDGETS: require(p[f'offload_{int(b*100)}'].isin([0,1]).all(),'Invalid policy')
    return p


def run_config(root,data,name,mc,cfg,base,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    root=Path(root); arrays,meta,m,_=data; sig=signature(base,name)
    require(cfg.seed==SEED and cfg.inner_fraction==.25,'Original split required')
    output=Path(output) if output is not None else root/OUT; target=output/name
    if target.exists(): verify_config(target,meta,sig); print('Verified existing:',target); return target
    output.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.c30_',dir=output))
    x=arrays['X_graph']; y=labels(meta); columns=m['feature_columns']; folds=meta.validation_fold.to_numpy()
    require(tuple(columns)==tuple(c.GRAPH_COLUMNS),'Unexpected graph schema')
    pred=np.full(len(meta),np.nan); policies={b:np.full(len(meta),-1,int) for b in BUDGETS}
    tuning=[]; selected=[]; diagnostics=[]; calibration=[]; importance=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold); it,iv=c.inner_indices(meta,tr,va,cfg)
            iw=c.subset_weights(meta,it,WEIGHTING); vw=c.subset_weights(meta,iv,WEIGHTING); ow=c.subset_weights(meta,tr,WEIGHTING)
            cache={log:r.fit_inputs(x,it,iv,columns,log) for log in (False,True)}
            rows=[]; inner_scores={}; histories={}
            print(f'{name} {ALGORITHMS[name]} | fold {fold} | train {len(tr)} validation {len(va)}',flush=True)
            for k,v in enumerate(candidates(name)):
                a,b,_=cache[v['graph_log']]; row=dict(configuration=name,fold=int(fold),candidate=k,graph_log=v['graph_log'],params=json.dumps(v['params'],sort_keys=True),status='PASS',warnings='',best_epoch=None)
                try:
                    if name=='C15':
                        mod,hist,best=train_mlp(a,y[it],iw,mc,cfg,validation=(b,y[iv].reshape(-1,1),vw)); histories[k]=hist; row['best_epoch']=best
                    else:
                        mod,notes,failed=fit_checked(name,v['params'],a,y[it],iw); row['warnings']='; '.join(notes)
                        require(not failed,'Convergence warning')
                    p=predict_score(name,mod,b); inner_scores[k]=p
                    row.update(selection_metrics(meta.iloc[iv],p,y[iv])); del mod
                except Exception as e:
                    row.update(status='FAIL',warnings=str(e))
                rows.append(row)
            winner=choose_candidate(rows); win=int(winner['candidate']); variant=candidates(name)[win]
            for row in rows: row['selected']=row['candidate']==win
            tuning.extend(rows); selected.append(dict(winner))
            a,b,pre=r.fit_inputs(x,tr,va,columns,variant['graph_log']); notes=[]
            if name=='C15':
                mod,refit,_=train_mlp(a,y[tr],ow,mc,cfg,epochs=int(winner['best_epoch']))
                if fold==0: mod.summary()
            else:
                mod,notes,failed=fit_checked(name,variant['params'],a,y[tr],ow); require(not failed,'Outer convergence warning')
            tp=predict_score(name,mod,a); vp=predict_score(name,mod,b)
            require(not np.isfinite(pred[va]).any(),'Duplicate OOF'); pred[va]=vp
            for budget in BUDGETS:
                threshold,inner_off=r.threshold_for_budget(inner_scores[win],budget); off=vp<=threshold; policies[budget][va]=off.astype(int)
                calibration.append(dict(configuration=name,fold=int(fold),target_offload=budget,score_threshold=threshold,inner_offload=inner_off,**r.DecisionEvaluator(meta.iloc[va]).stats(off)))
            for domain in ('combined','travel','mortgage'):
                tm=np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy(); vm=np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
                if not tm.any() or not vm.any(): continue
                mt=classifier_metrics(y[tr][tm],tp[tm],name); mv=classifier_metrics(y[va][vm],vp[vm],name)
                diagnostics.append(dict(configuration=name,fold=int(fold),domain=domain,graph_log=variant['graph_log'],best_epoch=winner['best_epoch'],**{f'train_{k}':mt[k] for k in ('accuracy','balanced_accuracy','average_precision','roc_auc','brier','log_loss')},**{f'val_{k}':mv[k] for k in ('accuracy','balanced_accuracy','average_precision','roc_auc','brier','log_loss')}))
            values=getattr(mod,'feature_importances_',None); kind='xgboost_gain_importance' if name=='C14' else 'impurity_importance'
            if values is None: values=getattr(mod,'coef_',None); kind='signed_eligibility_coefficient'
            if values is not None:
                for feature,value in zip(columns,np.asarray(values).reshape(-1)):
                    importance.append(dict(configuration=name,fold=int(fold),feature=feature,kind=kind,value=float(value),graph_log=variant['graph_log']))
            dest=stage/f'fold_{fold}'; dest.mkdir(); joblib.dump(pre,dest/'graph_preprocessor.joblib')
            if name=='C15':
                mod.save(dest/'model.keras'); c.write_json(dest/'training_history.json',dict(best_epochs=int(winner['best_epoch']),inner_history=histories[win],refit_history=refit,all_candidate_histories={str(k):v for k,v in histories.items()}))
            else: joblib.dump(mod,dest/'model.joblib')
            c.write_json(dest/'fit_info.json',dict(selected_candidate=win,graph_log=variant['graph_log'],params=variant['params'],best_epoch=winner['best_epoch'],inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),graph_features=list(columns),graph_constant_mask=pre.constant_mask_.tolist(),refit_warnings=notes))
            print(f'  Selected {win}: {variant}; inner regret {winner["mean_budget_regret"]:.5f}; outer AP {classifier_metrics(y[va],vp,name)["average_precision"]:.4f}',flush=True)
            del mod
            if name=='C15':
                import keras
                keras.backend.clear_session()
        require(np.isfinite(pred).all() and all(np.isin(p,[0,1]).all() for p in policies.values()),'Incomplete OOF')
        oof=meta[r3.KEYS].copy(); oof['eligible']=y; oof['score']=pred
        for budget,off in policies.items(): oof[f'offload_{int(budget*100)}']=off
        tables=dict(oof_predictions=oof,inner_candidate_metrics=pd.DataFrame(tuning),selected_hyperparameters=pd.DataFrame(selected),classification_diagnostics=pd.DataFrame(diagnostics),calibration_fold_metrics=pd.DataFrame(calibration),feature_importance=pd.DataFrame(importance,columns=['configuration','fold','feature','kind','value','graph_log']))
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classification_cv_repeat3_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def create_report(root,data,names,ref,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    root=Path(root); _,meta,_,_=data; p,base=ref; y=labels(meta)
    names=tuple(k for k in ALGORITHMS if k in names); require(bool(names),'No selected configs')
    output=Path(output) if output is not None else root/OUT
    report=output/('report' if set(names)==set(ALGORITHMS) else 'report_'+'_'.join(names))
    preds={k:p[k].to_numpy(float) for k in REFERENCES}; policies={}; hashes={}; tables_in={k:[] for k in ('inner_candidate_metrics','selected_hyperparameters','classification_diagnostics','calibration_fold_metrics','feature_importance')}
    for name in names:
        path=output/name; q=verify_config(path,meta,signature(base,name)); preds[name]=q.score.to_numpy(float); policies[name]=q
        hashes[name]=c.sha(path/'experiment_manifest.json')
        for k in tables_in: tables_in[k].append(pd.read_csv(path/(k+'.csv')))
    # Reuse honest inner-calibrated decisions for the two Stage 29 classical references.
    for name in ('C1','C6'): policies[name]=pd.read_csv(root/r.OUT/name/'oof_predictions.csv')
    sig=dict(**base,configurations=list(names),configuration_manifests=hashes)
    if report.exists():
        rm=c.read_json(report/'experiment_manifest.json'); require(rm['status']=='PASS' and all(rm.get(k)==v for k,v in sig.items()) and c.file_hashes(report)==rm['artifact_sha256'],'Existing report mismatch'); return report
    folds=meta.validation_fold.to_numpy(); cls=[]; fold_cls=[]; scenario_cls=[]; native=[]; rank=[]; rank_fold=[]; rank_scenarios=[]; calibrated=[]; curves=[]
    rank_preds=dict(**preds,random_offload=np.zeros(len(meta)),oracle_rank=meta.quality_gap.to_numpy(float))
    for name,score in rank_preds.items():
        for domain,ix in c._subsets(meta):
            sub=meta.iloc[ix]; s=score[ix]; ev=r.DecisionEvaluator(sub)
            for row in r.budget_metrics(sub,s): rank.append(dict(model=name,domain=domain,**row))
            if name in preds:
                cls.append(dict(model=name,domain=domain,**classifier_metrics(y[ix],s,name)))
                native.append(dict(model=name,domain=domain,score_threshold=native_threshold(name),**ev.stats(s<=native_threshold(name))))
                if name in policies:
                    for b in BUDGETS:
                        off=policies[name][f'offload_{int(b*100)}'].to_numpy(int)[ix].astype(bool)
                        calibrated.append(dict(model=name,domain=domain,target_offload=b,**ev.stats(off)))
                # Score scales differ: sweep by pooled rank budgets only. Native thresholds separately.
            for fold in sorted(set(folds)):
                fi=ix[folds[ix]==fold]
                if name in preds: fold_cls.append(dict(model=name,domain=domain,fold=int(fold),**classifier_metrics(y[fi],score[fi],name)))
                for row in r.budget_metrics(meta.iloc[fi],score[fi]): rank_fold.append(dict(model=name,domain=domain,fold=int(fold),**row))
        order=r.rank_order(meta,score)
        for sid,sub in meta.groupby('scenario_id',sort=True):
            ix=sub.index.to_numpy()
            if name in preds: scenario_cls.append(dict(model=name,domain=sub.domain.iloc[0],scenario_id=sid,**classifier_metrics(y[ix],score[ix],name)))
            for b in BUDGETS:
                off,_=r.budget_mask(score,order,b); rank_scenarios.append(dict(model=name,domain=sub.domain.iloc[0],scenario_id=sid,target_offload=b,**r.DecisionEvaluator(sub).stats(off[ix])))
    for domain,ix in c._subsets(meta):
        ev=r.DecisionEvaluator(meta.iloc[ix]); native.extend([dict(model='always_llm',domain=domain,score_threshold=None,**ev.stats(np.zeros(len(ix),bool))),dict(model='always_slm',domain=domain,score_threshold=None,**ev.stats(np.ones(len(ix),bool)))])
    rank=pd.DataFrame(rank); combined=rank.query("domain=='combined'")
    budget_summary=combined.groupby('model',as_index=False).agg(mean_budget_regret=('regret_vs_best','mean'),mean_budget_macro_regret=('scenario_macro_regret_vs_best','mean'),mean_budget_critical_error=('selected_critical_error_rate','mean'),mean_budget_selected_quality=('selected_quality','mean'),mean_budget_cost_reduction=('api_cost_reduction','mean')).sort_values('mean_budget_regret')
    oof=meta[r3.KEYS].copy(); oof['eligible']=y
    for k,v in preds.items(): oof[k]=v
    cls=pd.DataFrame(cls); sc=pd.DataFrame(scenario_cls)
    for i,row in cls.iterrows():
        s=sc[sc.model.eq(row.model)]; s=s if row.domain=='combined' else s[s.domain.eq(row.domain)]
        for k in ('accuracy','average_precision','roc_auc','f1'):
            cls.loc[i,'scenario_macro_'+k]=s[k].mean()
        cls.loc[i,'scenarios_with_both_classes']=int(s.roc_auc.notna().sum())
    tables=dict(oof_predictions=oof,classification_summary=cls.query("domain=='combined'"),domain_classification_metrics=cls,fold_classification_metrics=pd.DataFrame(fold_cls),scenario_classification_metrics=sc,native_policy_metrics=pd.DataFrame(native),calibrated_policy_metrics=pd.DataFrame(calibrated),rank_budget_metrics=rank,rank_budget_fold_metrics=pd.DataFrame(rank_fold),rank_budget_scenario_metrics=pd.DataFrame(rank_scenarios),rank_budget_summary=budget_summary,**{k:pd.concat(v,ignore_index=True) for k,v in tables_in.items()})
    stage=Path(tempfile.mkdtemp(prefix='.c30_report_',dir=output))
    try:
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classification_cv_repeat3_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF, single seed; no held-out workflows or APIs.','Positive label = actual quality gap <= 0.05 (+ numerical tolerance); weighted BCE and weighted classifier training do not guarantee probability calibration. SVM scores are margins, not probabilities.','Rank budgets use evaluation cohort ordering and label-independent hash ties; descriptive, not live deployment. Inner thresholds transferred to outer refit may change achieved offload. MLP regression references have native gap thresholds only, not inner calibration.','C15 selects epoch by weighted inner BCE then graph transform by regret. Other classifier hyperparameters selected by regret. Comparison is between complete learning procedures.','Scenario AP and ROC-AUC macro averages exclude scenarios with only one class. Cost/latency are paired step telemetry, excluding router/local compute.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
