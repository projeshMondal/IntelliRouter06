"""Stage 29: classical graph-only regression, nested grouped selection by routing regret.
No model API calls. Immutable experiment outputs. Rank-budget results are descriptive,
not a deployment threshold; separately report inner-calibrated threshold policies.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import asdict
import hashlib
import json
import shutil
import tempfile
import warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.svm import LinearSVR, SVR
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning

OUT = Path('results/training/stage29_classical_graph_g10_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage29_classical_graph_g10_seed42_repeat3_v1')
BUDGETS = (.10,.20,.30,.40,.50)
TOLERANCES = (0.,.05)
TRUE_TOLERANCE = .05
SEED = 42
WEIGHTING = 'scenario_balanced'
REFERENCES = ('M5_graph_only_G10','F18','F19','mean')
ALGORITHMS = {'C1':'Ridge','C2':'Elastic Net','C3':'Linear SVR','C4':'RBF SVR',
              'C5':'Random Forest','C6':'Extra Trees','C7':'Gradient Boosting','C8':'XGBoost'}
# Small, preregistered grids. Every candidate is tried with raw and log1p graph inputs.
GRIDS = {
    'C1':[dict(alpha=a) for a in (.1,1.,10.,100.)],
    'C2':[dict(alpha=a,l1_ratio=l) for a in (.001,.01,.05) for l in (.2,.7)],
    'C3':[dict(C=c,epsilon=e) for c in (.01,.1,1.) for e in (.05,.1)],
    'C4':[dict(C=c,epsilon=.05,gamma=g) for c in (.1,1.,10.) for g in ('scale',.1)],
    'C5':[dict(n_estimators=200,max_depth=d,min_samples_leaf=l,max_features=1.) for d in (3,6) for l in (5,20)],
    'C6':[dict(n_estimators=200,max_depth=d,min_samples_leaf=l,max_features=1.) for d in (3,6) for l in (5,20)],
    'C7':[dict(n_estimators=n,max_depth=d,learning_rate=.05,min_samples_leaf=10,subsample=1.) for n in (100,200) for d in (1,3)],
    'C8':[dict(n_estimators=n,max_depth=d,learning_rate=.05,min_child_weight=10,reg_lambda=5.,subsample=1.,colsample_bytree=1.) for n in (100,200) for d in (2,3)],
}


def require(condition,message):
    if not condition: raise ValueError(message)


def candidates(name):
    return [dict(graph_log=log,params=dict(p)) for log in (False,True) for p in GRIDS[name]]


def estimator(name,params,seed=SEED):
    p=dict(params)
    if name=='C1': return Ridge(**p)
    if name=='C2': return ElasticNet(**p,random_state=seed,max_iter=30000,tol=1e-5)
    if name=='C3': return LinearSVR(**p,random_state=seed,dual='auto',max_iter=50000,tol=1e-4)
    if name=='C4': return SVR(kernel='rbf',**p)
    if name=='C5': return RandomForestRegressor(**p,random_state=seed,n_jobs=1)
    if name=='C6': return ExtraTreesRegressor(**p,random_state=seed,n_jobs=1)
    if name=='C7': return GradientBoostingRegressor(**p,random_state=seed,loss='squared_error')
    if name=='C8':
        from xgboost import XGBRegressor
        return XGBRegressor(**p,random_state=seed,n_jobs=1,tree_method='hist',objective='reg:squarederror',verbosity=0)
    raise ValueError('Unknown classical algorithm: '+name)


class GraphPreprocessor:
    """Exactly the Stage 27 G10 log/raw + StandardScaler/constant-mask convention."""
    def __init__(self,graph_log,columns):
        self.graph_log=bool(graph_log); self.feature_names=tuple(columns)
        require(len(self.feature_names)==10 and len(set(self.feature_names))==10,'Expected G10 feature names')
    def raw(self,x,columns):
        require(tuple(columns)==self.feature_names,'Graph feature order changed')
        x=np.asarray(x)
        require(x.ndim==2 and x.shape[1]==10 and np.isfinite(x).all() and (x>=0).all() and (x==np.floor(x)).all(),'Invalid G10 counts')
        x=x.astype(np.float32)
        return np.log1p(x) if self.graph_log else x
    def fit(self,x,columns):
        self.scaler_=StandardScaler().fit(self.raw(x,columns)); self.constant_mask_=self.scaler_.var_==0
        return self
    def transform(self,x,columns):
        z=self.scaler_.transform(self.raw(x,columns)); z[:,self.constant_mask_]=0
        require(np.isfinite(z).all(),'Nonfinite graph features')
        return z.astype(np.float32,copy=False)


def fit_inputs(x,tr,va,columns,log):
    tr,va=np.asarray(tr,dtype=int),np.asarray(va,dtype=int)
    require(tr.ndim==va.ndim==1 and len(tr)>0 and len(va)>0 and len(np.unique(tr))==len(tr) and len(np.unique(va))==len(va) and min(tr.min(),va.min())>=0 and max(tr.max(),va.max())<len(x),'Invalid split indices')
    require(not np.intersect1d(tr,va).size,'Preprocessing fit/apply overlap')
    pre=GraphPreprocessor(log,columns).fit(x[tr],columns)
    return pre.transform(x[tr],columns),pre.transform(x[va],columns),pre


def predict(model,x):
    raw=np.asarray(model.predict(x),dtype=float).reshape(-1)
    require(len(raw)==len(x) and np.isfinite(raw).all(),'Invalid regression prediction')
    # Clipping respects the same bounded quality-gap range as the MLP's tanh.
    return np.clip(raw,-1.,1.)


def tie_keys(meta):
    # Label-independent stable secondary order; no favourable use of actual quality.
    ids=meta.inference_id.astype(str).tolist()
    require(len(set(ids))==len(ids),'Nonunique inference identifiers')
    return np.asarray([hashlib.sha256(s.encode('utf-8')).hexdigest() for s in ids])


def rank_order(meta,pred):
    p=np.asarray(pred,float).reshape(-1)
    require(len(p)==len(meta) and np.isfinite(p).all() and len(p)>0,'Invalid rank scores')
    return np.lexsort((tie_keys(meta),p))


def budget_mask(pred,order,budget):
    p=np.asarray(pred,float).reshape(-1); n=len(p)
    require(0<=budget<=1 and len(order)==n,'Invalid budget')
    k=int(np.floor(n*budget+.5)); off=np.zeros(n,dtype=bool); off[order[:k]]=True
    boundary=float(p[order[k-1]]) if k else None
    tied=int(np.sum(p==boundary)) if k else 0
    split_tie=bool(0<k<n and p[order[k-1]]==p[order[k]])
    return off,dict(target_offload=float(budget),boundary_score=boundary,boundary_tie_rows=tied,split_tie=split_tie)


def threshold_for_budget(pred,budget):
    """Choose nearest attainable threshold on inner validation, favor smaller count on ties."""
    p=np.asarray(pred,float).reshape(-1)
    require(len(p)>0 and np.isfinite(p).all() and 0<=budget<=1,'Invalid calibration input')
    values,counts=np.unique(p,return_counts=True)
    ratios=np.r_[0,np.cumsum(counts)/len(p)]
    thresholds=np.r_[np.nextafter(values[0],-np.inf),values]
    i=int(np.argmin(np.abs(ratios-budget)))
    return float(thresholds[i]),float(ratios[i])


class DecisionEvaluator:
    """All metrics are unweighted; macro metrics average scenarios equally."""
    def __init__(self,meta):
        self.n=len(meta); require(self.n>0,'Empty decision cohort')
        self.slm=meta.slm_judge_quality_score.to_numpy(float); self.llm=meta.llm_judge_quality_score.to_numpy(float)
        self.gap=meta.quality_gap.to_numpy(float); self.best=np.maximum(self.slm,self.llm)
        self.sc=meta.slm_critical_error.to_numpy(bool); self.lc=meta.llm_critical_error.to_numpy(bool)
        self.s_cost=meta.slm_cost_usd.to_numpy(float); self.l_cost=meta.llm_cost_usd.to_numpy(float)
        self.s_lat=meta.slm_latency_ms.to_numpy(float); self.l_lat=meta.llm_latency_ms.to_numpy(float)
        _,self.groups=np.unique(meta.scenario_id.astype(str),return_inverse=True); self.counts=np.bincount(self.groups)
    def macro(self,x): return float(np.mean(np.bincount(self.groups,weights=np.asarray(x,float))/self.counts))
    def stats(self,off,tolerance=TRUE_TOLERANCE):
        off=np.asarray(off,dtype=bool).reshape(-1); require(len(off)==self.n,'Decision alignment mismatch')
        q=np.where(off,self.slm,self.llm); regret=self.best-q; critical=np.where(off,self.sc,self.lc)
        cost=np.where(off,self.s_cost,self.l_cost); lat=np.where(off,self.s_lat,self.l_lat)
        excess=off&(self.gap>tolerance+1e-12)
        return dict(rows=self.n,offload_ratio=float(off.mean()),selected_quality=float(q.mean()),regret_vs_best=float(regret.mean()),
            selected_critical_error_rate=float(critical.mean()),excess_gap_offload_rate=float(excess.sum()/off.sum()) if off.any() else np.nan,
            mean_selected_cost_usd=float(cost.mean()),sum_selected_cost_usd=float(cost.sum()),
            api_cost_reduction=float(1-cost.sum()/self.l_cost.sum()) if self.l_cost.sum()>0 else np.nan,
            mean_selected_latency_ms=float(lat.mean()),sum_selected_latency_ms=float(lat.sum()),
            scenario_macro_offload_ratio=self.macro(off),scenario_macro_selected_quality=self.macro(q),
            scenario_macro_regret_vs_best=self.macro(regret),scenario_macro_selected_critical_error_rate=self.macro(critical))


def budget_metrics(meta,pred,budgets=BUDGETS):
    order=rank_order(meta,pred); ev=DecisionEvaluator(meta); rows=[]
    for b in budgets:
        off,info=budget_mask(pred,order,b)
        rows.append(dict(**info,**ev.stats(off)))
    return rows


def selection_metrics(meta,pred,y):
    rows=budget_metrics(meta,pred)
    return dict(mean_budget_regret=float(np.mean([r['regret_vs_best'] for r in rows])),
                mean_budget_critical_error=float(np.mean([r['selected_critical_error_rate'] for r in rows])),
                mean_budget_macro_regret=float(np.mean([r['scenario_macro_regret_vs_best'] for r in rows])),
                mae=float(np.abs(np.asarray(y)-pred).mean()))


def choose_candidate(rows):
    valid=[r for r in rows if r['status']=='PASS']
    require(bool(valid),'All inner candidates failed/convergence warnings')
    return min(valid,key=lambda r:(r['mean_budget_regret'],r['mean_budget_critical_error'],r['mean_budget_macro_regret'],r['mae'],r['candidate']))


def fit_checked(name,params,x,y,weights):
    model=estimator(name,params)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',ConvergenceWarning)
        model.fit(x,y,sample_weight=weights)
    notes=[str(w.message) for w in caught]
    return model,notes,any(issubclass(w.category,ConvergenceWarning) for w in caught)


def reference(root,data,mc,cfg,run_names):
    from . import combined_cv_repeat2 as c
    from . import feature_cv_repeat3_targeted as f28
    # Exact Stage 26/27 configuration/environment and artifact verification.
    p,diag,base=f28.reference(root,data,mc,cfg)
    versions={'numpy':np.__version__,'pandas':pd.__version__,'scikit_learn':sklearn.__version__,'joblib':joblib.__version__}
    # Record XGBoost version consistently for partial/resumed experiments if installed.
    try:
        import xgboost
        versions['xgboost']=xgboost.__version__
    except ImportError:
        require('C8' not in run_names,'C8 requires xgboost; install before running all configurations')
        versions['xgboost']=None
    sig=dict(reference_signature=base,implementation_sha256=c.sha(Path(__file__)),versions=versions,
        weighting=WEIGHTING,seed=SEED,budgets=list(BUDGETS),true_tolerance=TRUE_TOLERANCE,tolerances=list(TOLERANCES),
        selection='mean_micro_regret_at_rank_budgets_then_CER_macro_regret_MAE_candidate_id',
        tie_break='sha256(inference_id), ascending',grids=GRIDS)
    return p,diag,json.loads(json.dumps(sig))


def signature(base,name):
    return dict(**base,configuration=name,algorithm=ALGORITHMS[name])


def verify_config(path,meta,sig):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classical_cv_repeat3_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Existing run differs or damaged: '+str(path))
    p=pd.read_csv(path/'oof_predictions.csv')
    require(p[r3.KEYS[:-1]].equals(meta[r3.KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,atol=1e-10,rtol=0) and np.isfinite(p.prediction).all() and p.prediction.abs().le(1).all(),'OOF alignment/range failure')
    for b in BUDGETS:
        require(p[f'offload_{int(b*100)}'].isin([0,1]).all(),'Invalid calibrated policy')
    return p


def run_config(root,data,name,cfg,base,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    root=Path(root); arrays,meta,m,_=data; sig=signature(base,name)
    require(cfg.seed==SEED and cfg.inner_fraction==.25,'Use original inner split seed/fraction')
    output=Path(output) if output is not None else root/OUT; target=output/name
    if target.exists():
        verify_config(target,meta,sig); print('Verified existing:',target); return target
    output.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.c29_',dir=output))
    x=arrays['X_graph']; y=arrays['y_quality_gap'][:,0].astype(float); columns=m['feature_columns']; folds=meta.validation_fold.to_numpy()
    require(tuple(columns)==tuple(c.GRAPH_COLUMNS),'Unexpected graph schema')
    pred=np.full(len(meta),np.nan); policies={b:np.full(len(meta),-1,dtype=int) for b in BUDGETS}
    diagnostics=[]; selections=[]; tuning=[]; importance=[]; calibration=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
            it,iv=c.inner_indices(meta,tr,va,cfg)
            iw=c.subset_weights(meta,it,WEIGHTING); ow=c.subset_weights(meta,tr,WEIGHTING)
            cache={log:fit_inputs(x,it,iv,columns,log) for log in (False,True)}
            rows=[]; inner_predictions={}
            print(f'{name} {ALGORITHMS[name]} | fold {fold} | {len(tr)} train / {len(va)} validation',flush=True)
            for j,variant in enumerate(candidates(name)):
                a,b,_=cache[variant['graph_log']]
                mod,notes,failed=fit_checked(name,variant['params'],a,y[it],iw)
                row=dict(configuration=name,fold=int(fold),candidate=j,graph_log=variant['graph_log'],params=json.dumps(variant['params'],sort_keys=True),status='CONVERGENCE_WARNING' if failed else 'PASS',warnings='; '.join(notes))
                if not failed:
                    vp=predict(mod,b); inner_predictions[j]=vp
                    row.update(selection_metrics(meta.iloc[iv],vp,y[iv]))
                rows.append(row)
            winner=choose_candidate(rows); win=int(winner['candidate']); variant=candidates(name)[win]
            for row in rows: row['selected']=row['candidate']==win
            tuning.extend(rows); selections.append(dict(winner))
            a,b,pre=fit_inputs(x,tr,va,columns,variant['graph_log'])
            mod,notes,failed=fit_checked(name,variant['params'],a,y[tr],ow)
            require(not failed,'Outer refit convergence warning: '+name)
            tp=predict(mod,a); vp=predict(mod,b)
            require(not np.isfinite(pred[va]).any(),'Duplicate OOF prediction'); pred[va]=vp
            for budget in BUDGETS:
                threshold,inner_off=threshold_for_budget(inner_predictions[win],budget)
                off=vp<=threshold; policies[budget][va]=off.astype(int)
                calibration.append(dict(configuration=name,fold=int(fold),target_offload=budget,predicted_threshold=threshold,inner_offload=inner_off,**DecisionEvaluator(meta.iloc[va]).stats(off)))
            for domain in ('combined','travel','mortgage'):
                tm=np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy()
                vm=np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
                if not tm.any() or not vm.any(): continue
                te=tp[tm]-y[tr][tm]; ve=vp[vm]-y[va][vm]
                diagnostics.append(dict(configuration=name,fold=int(fold),domain=domain,graph_log=variant['graph_log'],outer_train_mae=float(np.abs(te).mean()),outer_val_mae=float(np.abs(ve).mean()),outer_mae_gap=float(np.abs(ve).mean()-np.abs(te).mean()),outer_train_rmse=float(np.sqrt(np.mean(te**2))),outer_val_rmse=float(np.sqrt(np.mean(ve**2)))))
            values=getattr(mod,'feature_importances_',None); kind='xgboost_gain_importance' if name=='C8' else 'impurity_importance'
            if values is None: values=getattr(mod,'coef_',None); kind='signed_coefficient'
            if values is not None:
                for feature,value in zip(columns,np.asarray(values).reshape(-1)):
                    importance.append(dict(configuration=name,fold=int(fold),feature=feature,kind=kind,value=float(value),graph_log=variant['graph_log']))
            dest=stage/f'fold_{fold}'; dest.mkdir()
            joblib.dump(mod,dest/'model.joblib'); joblib.dump(pre,dest/'graph_preprocessor.joblib')
            c.write_json(dest/'fit_info.json',dict(selected_candidate=win,graph_log=variant['graph_log'],params=variant['params'],inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),graph_features=list(columns),graph_constant_mask=pre.constant_mask_.tolist(),refit_warnings=notes))
            print(f'  Selected {win}: {variant}; inner budget regret {winner["mean_budget_regret"]:.5f}; outer MAE {np.abs(vp-y[va]).mean():.5f}',flush=True)
        require(np.isfinite(pred).all() and all(np.isin(p,[0,1]).all() for p in policies.values()),'Incomplete OOF')
        oof=meta[r3.KEYS].copy(); oof['prediction']=pred
        for budget,off in policies.items(): oof[f'offload_{int(budget*100)}']=off
        tables=dict(oof_predictions=oof,inner_candidate_metrics=pd.DataFrame(tuning),selected_hyperparameters=pd.DataFrame(selections),overfitting_diagnostics=pd.DataFrame(diagnostics),calibration_fold_metrics=pd.DataFrame(calibration),feature_importance=pd.DataFrame(importance,columns=['configuration','fold','feature','kind','value','graph_log']))
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classical_cv_repeat3_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def create_report(root,data,names,ref,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as r3
    from . import feature_cv_repeat3 as f27
    root=Path(root); arrays,meta,_,_=data; p,old_diag,base=ref
    names=tuple(k for k in ALGORITHMS if k in names); require(bool(names),'No selected models')
    output=Path(output) if output is not None else root/OUT
    report=output/('report' if set(names)==set(ALGORITHMS) else 'report_'+'_'.join(names))
    preds={k:p[k].to_numpy(float) for k in REFERENCES}; diagnostics=[old_diag[old_diag.configuration.isin(REFERENCES)].copy()]
    hashes={}; tuning=[]; selections=[]; calibrations=[]; importance=[]; policies={}
    for name in names:
        path=output/name; q=verify_config(path,meta,signature(base,name)); preds[name]=q.prediction.to_numpy(float); policies[name]=q
        hashes[name]=c.sha(path/'experiment_manifest.json')
        for dest,file in [(diagnostics,'overfitting_diagnostics'),(tuning,'inner_candidate_metrics'),(selections,'selected_hyperparameters'),(calibrations,'calibration_fold_metrics'),(importance,'feature_importance')]: dest.append(pd.read_csv(path/(file+'.csv')))
    sig=dict(**base,configurations=list(names),configuration_manifests=hashes)
    if report.exists():
        rm=c.read_json(report/'experiment_manifest.json'); require(rm['status']=='PASS' and all(rm.get(k)==v for k,v in sig.items()) and c.file_hashes(report)==rm['artifact_sha256'],'Existing report mismatch'); return report
    y=arrays['y_quality_gap'][:,0].astype(float); dm,sr,dr,rr=c.summarize(meta,y,preds,TOLERANCES)
    folds=meta.validation_fold.to_numpy(); fold_rows=[]; rank_rows=[]; rank_fold=[]; calibrated=[]; rank_scenarios=[]
    rank_preds=dict(**preds,random_offload=np.zeros(len(meta)),oracle_rank=meta.quality_gap.to_numpy(float))
    for name,pred in rank_preds.items():
        for domain,ix in c._subsets(meta):
            sub=meta.iloc[ix]; vals=pred[ix]
            for row in budget_metrics(sub,vals): rank_rows.append(dict(model=name,domain=domain,**row))
            for fold in sorted(set(folds)):
                fi=ix[folds[ix]==fold]
                if name in preds:
                    fold_rows.append(dict(model=name,domain=domain,fold=int(fold),rows=len(fi),**c.regression_metrics(y[fi],pred[fi])))
                for row in budget_metrics(meta.iloc[fi],pred[fi]): rank_fold.append(dict(model=name,domain=domain,fold=int(fold),**row))
            if name in policies:
                for budget in BUDGETS:
                    off=policies[name][f'offload_{int(budget*100)}'].to_numpy(int)[ix].astype(bool)
                    calibrated.append(dict(model=name,domain=domain,target_offload=budget,**DecisionEvaluator(sub).stats(off)))
        # Scenario metrics for the pooled (combined) rank-budget decisions, NOT reranking per scenario.
        order=rank_order(meta,pred)
        for budget in BUDGETS:
            off,_=budget_mask(pred,order,budget)
            for sid,sub in meta.groupby('scenario_id',sort=True):
                ix=sub.index.to_numpy(); rank_scenarios.append(dict(model=name,domain=sub.domain.iloc[0],scenario_id=sid,target_offload=budget,**DecisionEvaluator(sub).stats(off[ix])))
    ranking=pd.DataFrame(rank_rows)
    combined=ranking.query("domain=='combined'")
    budget_summary=combined.groupby('model',as_index=False).agg(mean_budget_regret=('regret_vs_best','mean'),mean_budget_macro_regret=('scenario_macro_regret_vs_best','mean'),mean_budget_critical_error=('selected_critical_error_rate','mean'),mean_budget_selected_quality=('selected_quality','mean'),mean_budget_cost_reduction=('api_cost_reduction','mean')).sort_values('mean_budget_regret')
    oof=meta[r3.KEYS].copy()
    for k,pred in preds.items(): oof[k]=pred
    tables=dict(oof_predictions=oof,model_summary=dm.query("domain=='combined'"),domain_metrics=dm,scenario_metrics=sr,routing_summary=dr.query("domain=='combined'"),domain_routing_metrics=dr,scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_rows),overfitting_diagnostics=pd.concat(diagnostics,ignore_index=True),inner_candidate_metrics=pd.concat(tuning,ignore_index=True),selected_hyperparameters=pd.concat(selections,ignore_index=True),feature_importance=pd.concat(importance,ignore_index=True),calibration_fold_metrics=pd.concat(calibrations,ignore_index=True),calibrated_policy_metrics=pd.DataFrame(calibrated),rank_budget_metrics=ranking,rank_budget_fold_metrics=pd.DataFrame(rank_fold),rank_budget_scenario_metrics=pd.DataFrame(rank_scenarios),rank_budget_summary=budget_summary,threshold_sweep=f27.threshold_sweep(meta,preds))
    stage=Path(tempfile.mkdtemp(prefix='.c29_report_',dir=output))
    try:
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='classical_cv_repeat3_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF only; no held-out workflows or API calls. Single seed and one inner group partition per outer fold.','Rank-budget policies sort all scores within the evaluation cohort; tied scores use stable label-independent SHA256 ordering. This is descriptive and not an online threshold policy. Mean baseline ranking uses arbitrary tie ordering within equal scores; random_offload is a label-independent hash ordering and oracle_rank ranks actual gaps (unattainable upper bound).','Calibrated thresholds chosen on inner validation then applied to independently refit outer models; actual offload may differ. Only classical models have these inner thresholds.','Sample weights are scenario balanced; log transform and hyperparameters selected on inner validation regret. MLP references used inner MSE for early stopping; comparison is between complete procedures, not architecture alone.','Recorded cost excludes local compute; recorded latency is step telemetry, not workflow measurements.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
