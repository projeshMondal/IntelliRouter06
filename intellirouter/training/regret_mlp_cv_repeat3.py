"""Stage 31: compact regret-aware MLP, fixed R3 grouped CV.
All routing scores have lower-is-more-SLM orientation. Weighted outputs are scores,
not calibrated probabilities. References are immutable; no inference APIs.
"""
from __future__ import annotations
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score, roc_auc_score
from . import classical_cv_repeat3 as r
from . import classification_cv_repeat3 as clf

OUT = Path('results/training/stage31_regret_mlp_graph_g10_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage31_regret_mlp_graph_g10_seed42_repeat3_v1')
CONFIGS = {'C16':'scenario_balanced','C17':'regret_only','C18':'scenario_x_regret'}
REFERENCES = ('F18','F19','C15')
BUDGETS = r.BUDGETS
SEED = r.SEED
require = r.require


def best_labels(gap):
    gap=np.asarray(gap,float).reshape(-1)
    require(np.isfinite(gap).all(),'Nonfinite gap')
    return (gap<=0).astype(np.int32)


def weights(meta,idx,mode):
    """Mean-one weights in each actual training/validation partition.
    Regret weights are zero at ties. Product weights do not guarantee equal scenario mass.
    """
    require(mode in CONFIGS.values(),'Invalid weight mode')
    sub=meta.iloc[np.asarray(idx,dtype=int)]
    gap=sub.quality_gap.to_numpy(float)
    require(len(gap)>0 and np.isfinite(gap).all(),'Invalid weight partition')
    w=np.ones(len(gap),float)
    if mode in ('scenario_balanced','scenario_x_regret'):
        counts=sub.groupby('scenario_id')['scenario_id'].transform('size').to_numpy(float)
        w/=counts
    if mode in ('regret_only','scenario_x_regret'): w*=np.abs(gap)
    require(np.isfinite(w).all() and w.sum()>0,'No positive training weights')
    return (w/w.mean()).astype(np.float32)


def check_effective_classes(y,w):
    require(set(np.unique(np.asarray(y)[np.asarray(w)>0]))=={0,1},'Both effective classes required')


def eligibility_metrics(meta,score):
    """Common evaluation label (gap <= .05) for all algorithms, ranking only."""
    y=clf.labels(meta); p=np.asarray(score,float).reshape(-1)
    require(len(y)==len(p) and np.isfinite(p).all(),'Bad scores')
    return dict(rows=len(y),eligible_rate=float(y.mean()),
                roc_auc=float(roc_auc_score(y,-p)) if len(np.unique(y))==2 else np.nan,
                average_precision=float(average_precision_score(y,-p)) if len(np.unique(y))==2 else np.nan)


def selection_metrics(meta,score):
    return clf.selection_metrics(meta,score,clf.labels(meta))


def reference(root,data,mc,cfg):
    """Validate Stage 30 plus transitive Stage 26/27/29 contracts."""
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); _,meta,_,_=data
    p,base=clf.reference(root,data,mc,cfg)
    path=root/clf.OUT/'report'; m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='classification_cv_repeat3_report_v1' and m['rows']==len(meta) and m['fold_count']==5 and set(m['configurations'])==set(clf.ALGORITHMS) and all(m.get(k)==v for k,v in base.items()) and c.file_hashes(path)==m['artifact_sha256'],'Stage 30 report mismatch')
    q=pd.read_csv(path/'oof_predictions.csv')
    require(q[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(q.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'Stage 30 OOF mismatch')
    for name in ('F18','F19'):
        require(np.allclose(q[name],p[name],rtol=0,atol=1e-10),'Regression reference mismatch: '+name)
    dest=root/clf.OUT/'C15'; cp=clf.verify_config(dest,meta,clf.signature(base,'C15'))
    require(c.sha(dest/'experiment_manifest.json')==m['configuration_manifests']['C15'] and np.allclose(cp.score,q.C15,rtol=0,atol=1e-10),'C15 reference mismatch')
    sig=dict(stage30_manifest_sha256=c.sha(path/'experiment_manifest.json'),stage30_signature=base,implementation_sha256=c.sha(Path(__file__)),configurations_spec=CONFIGS,seed=SEED,budgets=list(BUDGETS),true_tolerance=r.TRUE_TOLERANCE,target='gap<=0',transforms=['raw','log1p'],epoch_selection='weighted_inner_BCE',selection='rank_budget_micro_regret_then_CER_macro_regret_AP_candidate',weight_normalization='mean_one_per_partition')
    return q,cp,json.loads(json.dumps(sig))


def signature(base,name):
    return dict(**base,configuration=name,weight_mode=CONFIGS[name])


def verify_config(path,meta,sig):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    require(m['status']=='PASS' and m['schema_version']=='regret_mlp_cv_repeat3_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Stage 31 configuration mismatch: '+str(path))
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
    output.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.c31_',dir=output))
    x=arrays['X_graph']; y=best_labels(meta.quality_gap); cols=m['feature_columns']; folds=meta.validation_fold.to_numpy()
    require(tuple(cols)==tuple(c.GRAPH_COLUMNS),'Graph schema mismatch')
    pred=np.full(len(meta),np.nan); policies={b:np.full(len(meta),-1,int) for b in BUDGETS}
    tuning=[]; selections=[]; diagnostics=[]; calibration=[]; weight_rows=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold); it,iv=c.inner_indices(meta,tr,va,cfg)
            iw,vw,ow=(weights(meta,i,CONFIGS[name]) for i in (it,iv,tr))
            for part,ix,w in [('inner_train',it,iw),('inner_val',iv,vw),('outer_train',tr,ow)]:
                check_effective_classes(y[ix],w)
                weight_rows.append(dict(configuration=name,fold=int(fold),partition=part,rows=len(ix),zero_weights=int((w==0).sum()),effective_sample_size=float(w.sum()**2/np.square(w.astype(float)).sum()),positive_weight_fraction=float(w[y[ix]==1].sum()/w.sum())))
            rows=[]; histories={}; scores={}
            print(f'{name} | fold {fold} | train {len(tr)} validation {len(va)}',flush=True)
            for k,log in enumerate((False,True)):
                a,b,_=r.fit_inputs(x,it,iv,cols,log)
                mod,h,best=clf.train_mlp(a,y[it],iw,mc,cfg,validation=(b,y[iv].reshape(-1,1),vw))
                require(mod.count_params()==1537,'Unexpected MLP capacity')
                p=clf.predict_score('C15',mod,b); histories[k]=h; scores[k]=p
                rows.append(dict(configuration=name,fold=int(fold),candidate=k,graph_log=log,status='PASS',best_epoch=best,**selection_metrics(meta.iloc[iv],p)))
                del mod; keras.backend.clear_session()
            winner=clf.choose_candidate(rows); win=int(winner['candidate']); log=bool(winner['graph_log']); best=int(winner['best_epoch'])
            for row in rows: row['selected']=row['candidate']==win
            tuning.extend(rows); selections.append(dict(winner))
            a,b,pre=r.fit_inputs(x,tr,va,cols,log)
            mod,refit,_=clf.train_mlp(a,y[tr],ow,mc,cfg,epochs=best)
            if fold==0: mod.summary()
            tp=clf.predict_score('C15',mod,a); vp=clf.predict_score('C15',mod,b)
            require(not np.isfinite(pred[va]).any(),'Duplicate OOF'); pred[va]=vp
            for budget in BUDGETS:
                threshold,inner_off=r.threshold_for_budget(scores[win],budget); off=vp<=threshold; policies[budget][va]=off.astype(int)
                calibration.append(dict(configuration=name,fold=int(fold),target_offload=budget,score_threshold=threshold,inner_offload=inner_off,**r.DecisionEvaluator(meta.iloc[va]).stats(off)))
            mt=eligibility_metrics(meta.iloc[tr],tp); mv=eligibility_metrics(meta.iloc[va],vp)
            diagnostics.append(dict(configuration=name,fold=int(fold),graph_log=log,best_epoch=best,parameters=mod.count_params(),train_average_precision=mt['average_precision'],val_average_precision=mv['average_precision'],train_roc_auc=mt['roc_auc'],val_roc_auc=mv['roc_auc']))
            dest=stage/f'fold_{fold}'; dest.mkdir(); mod.save(dest/'model.keras'); joblib.dump(pre,dest/'graph_preprocessor.joblib')
            c.write_json(dest/'training_history.json',dict(best_epochs=best,inner_history=histories[win],refit_history=refit,all_candidate_histories={str(k):v for k,v in histories.items()}))
            c.write_json(dest/'fit_info.json',dict(selected_candidate=win,graph_log=log,best_epoch=best,weight_mode=CONFIGS[name],inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),graph_features=list(cols),graph_constant_mask=pre.constant_mask_.tolist()))
            print(f'  log={log} best epoch={best} inner regret={winner["mean_budget_regret"]:.5f}',flush=True)
            del mod; keras.backend.clear_session()
        require(np.isfinite(pred).all() and all(np.isin(p,[0,1]).all() for p in policies.values()),'Incomplete OOF')
        oof=meta[d.KEYS].copy(); oof['best_model_label']=y; oof['score']=pred
        for b,off in policies.items(): oof[f'offload_{int(b*100)}']=off
        tables=dict(oof_predictions=oof,inner_candidate_metrics=pd.DataFrame(tuning),selected_hyperparameters=pd.DataFrame(selections),classification_diagnostics=pd.DataFrame(diagnostics),calibration_fold_metrics=pd.DataFrame(calibration),weight_diagnostics=pd.DataFrame(weight_rows))
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='regret_mlp_cv_repeat3_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def calibrate_regression_references(root,data,mc,cfg,ref,output=None):
    """Replay original inner model to its recorded best epoch, no outer refit.
    Compare replay history to original; report any discrepancy explicitly.
    Thresholds learned on replayed inner scores, applied to immutable outer OOF.
    """
    import keras
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    from . import feature_cv_repeat3 as f27
    root=Path(root); arrays,meta,m,_=data; q,_,base=ref
    output=Path(output) if output is not None else root/OUT; target=output/'regression_calibration'
    sig=dict(**base,calibration='replay_inner_to_recorded_best_epoch',references=['F18','F19'])
    def verify(path):
        z=c.read_json(path/'experiment_manifest.json')
        require(z['status']=='PASS' and z['schema_version']=='regret_mlp_reference_calibration_v1' and all(z.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==z['artifact_sha256'],'Reference calibration mismatch')
        for name in ('F18','F19'):
            p=pd.read_csv(path/(name+'.csv')); require(p[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10) and np.allclose(p.score,q[name],rtol=0,atol=1e-10),'Reference score mismatch')
            for b in BUDGETS: require(p[f'offload_{int(b*100)}'].isin([0,1]).all(),'Invalid reference policy')
    if target.exists(): verify(target); print('Verified existing:',target); return target
    output.mkdir(parents=True,exist_ok=True); stage=Path(tempfile.mkdtemp(prefix='.ref31_',dir=output)); folds=meta.validation_fold.to_numpy(); y=arrays['y_quality_gap']; rows=[]; history_rows=[]
    try:
        for name in ('F18','F19'):
            features=f27.CONFIGS[name]; p=q[name].to_numpy(float); policies={b:np.full(len(meta),-1,int) for b in BUDGETS}
            for fold in sorted(set(folds)):
                tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold); it,iv=c.inner_indices(meta,tr,va,cfg)
                h=c.read_json(root/f27.OUT/name/f'fold_{fold}'/'training_history.json'); best=int(h['best_epochs'])
                require(h['inner_train_indices']==it.tolist() and h['inner_val_indices']==iv.tolist() and h['outer_train_indices']==tr.tolist() and h['outer_val_indices']==va.tolist(),'Original partitions mismatch')
                require(best==int(np.argmin(h['inner_history']['val_loss']))+1,'Original best epoch mismatch')
                a,b,_=f27.make_inputs(arrays,it,iv,m['feature_columns'],features,cfg.seed)
                w,vw=(c.subset_weights(meta,i,features.weighting) for i in (it,iv))
                keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed); mod=f27.build_model(features,mc)
                replay=mod.fit(a,y[it],sample_weight=w,validation_data=(b,y[iv],vw),epochs=best,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.TerminateOnNaN()])
                actual=np.asarray(replay.history['val_loss'],float); expected=np.asarray(h['inner_history']['val_loss'][:best],float)
                require(len(actual)==best and np.isfinite(actual).all(),'Incomplete replay')
                delta=float(np.max(np.abs(actual-expected))); close=bool(np.allclose(actual,expected,rtol=1e-4,atol=1e-6))
                history_rows.append(dict(model=name,fold=int(fold),best_epoch=best,max_abs_val_loss_difference=delta,history_matches=close))
                print(f'{name} calibration replay fold {fold}: epoch {best}, history matches={close}, max delta={delta:.3g}',flush=True)
                inner=np.asarray(mod.predict(b,verbose=0),float).reshape(-1); require(len(inner)==len(iv) and np.isfinite(inner).all(),'Invalid inner scores')
                for budget in BUDGETS:
                    threshold,inner_off=r.threshold_for_budget(inner,budget); off=p[va]<=threshold; policies[budget][va]=off.astype(int)
                    rows.append(dict(configuration=name,fold=int(fold),target_offload=budget,score_threshold=threshold,inner_offload=inner_off,**r.DecisionEvaluator(meta.iloc[va]).stats(off)))
                pd.DataFrame({'sample_index':meta.iloc[iv].sample_index.to_numpy(),'score':inner}).to_csv(stage/f'{name}_fold_{fold}_inner_scores.csv',index=False)
                del mod; keras.backend.clear_session()
            out=meta[d.KEYS].copy(); out['score']=p
            for budget,off in policies.items(): require(np.isin(off,[0,1]).all(),'Incomplete calibration'); out[f'offload_{int(budget*100)}']=off
            out.to_csv(stage/(name+'.csv'),index=False)
        pd.DataFrame(rows).to_csv(stage/'calibration_fold_metrics.csv',index=False); pd.DataFrame(history_rows).to_csv(stage/'replay_diagnostics.csv',index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='regret_mlp_reference_calibration_v1',**sig,artifact_sha256=c.file_hashes(stage)))
        verify(stage); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def create_report(root,data,names,ref,calibration_path,output=None):
    from . import combined_cv_repeat2 as c
    from . import branch_ablation_repeat3 as d
    root=Path(root); _,meta,_,_=data; q,cp,base=ref; names=tuple(k for k in CONFIGS if k in names)
    require(bool(names),'No new configurations')
    output=Path(output) if output is not None else root/OUT; report=output/('report' if set(names)==set(CONFIGS) else 'report_'+'_'.join(names))
    preds={k:q[k].to_numpy(float) for k in REFERENCES}; policies={'C15':cp}; hashes={}; tables_in={k:[] for k in ('inner_candidate_metrics','selected_hyperparameters','classification_diagnostics','calibration_fold_metrics','weight_diagnostics')}
    cal=Path(calibration_path); cm=c.read_json(cal/'experiment_manifest.json')
    require(cm['status']=='PASS' and cm['schema_version']=='regret_mlp_reference_calibration_v1' and all(cm.get(k)==v for k,v in base.items()) and c.file_hashes(cal)==cm['artifact_sha256'],'Reference calibration invalid')
    for name in ('F18','F19'):
        p=pd.read_csv(cal/(name+'.csv')); require(p[d.KEYS[:-1]].equals(meta[d.KEYS[:-1]]) and np.allclose(p.score,preds[name],rtol=0,atol=1e-10),'Calibration alignment'); policies[name]=p
    tables_in['calibration_fold_metrics'].append(pd.read_csv(cal/'calibration_fold_metrics.csv'))
    tables_in['calibration_fold_metrics'].append(pd.read_csv(root/clf.OUT/'C15'/'calibration_fold_metrics.csv'))
    for name in names:
        path=output/name; p=verify_config(path,meta,signature(base,name)); preds[name]=p.score.to_numpy(float); policies[name]=p; hashes[name]=c.sha(path/'experiment_manifest.json')
        for k in tables_in: tables_in[k].append(pd.read_csv(path/(k+'.csv')))
    sig=dict(**base,configurations=list(names),configuration_manifests=hashes,reference_calibration_sha256=c.sha(cal/'experiment_manifest.json'))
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
    oof=meta[d.KEYS].copy(); oof['best_model_label']=best_labels(meta.quality_gap); oof['eligible']=clf.labels(meta)
    for name,p in preds.items(): oof[name]=p
    tables=dict(oof_predictions=oof,rank_budget_metrics=rank,rank_budget_summary=summary,rank_budget_fold_metrics=pd.DataFrame(fold_rows),rank_budget_scenario_metrics=pd.DataFrame(scenario_rows),calibrated_policy_metrics=pd.DataFrame(calibrated),native_policy_metrics=pd.DataFrame(fixed),eligibility_ranking_metrics=pd.DataFrame(metrics),reference_replay_diagnostics=pd.read_csv(cal/'replay_diagnostics.csv'),**{k:pd.concat(v,ignore_index=True) for k,v in tables_in.items()})
    stage=Path(tempfile.mkdtemp(prefix='.c31_report_',dir=output))
    try:
        for k,v in tables.items(): v.to_csv(stage/(k+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='regret_mlp_cv_repeat3_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF, single seed, no live workflow results.','C16-C18 use best-model labels; C15 uses tolerance labels. Common ranking diagnostics use actual tolerance .05. Weighted scores are not probabilities.','Scenario x regret weights change total weight per scenario. Zero-gap samples contribute zero regret weight.','Rank budgets are retrospective; inner-calibrated thresholds may miss intended offload. F18/F19 inner scores are replays; see replay diagnostics.','Step telemetry excludes router overhead and local compute costs; not end-to-end latency.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
