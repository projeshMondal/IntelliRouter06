"""Stage 26: repeat-3 G9/G10 development ablation; immutable per-configuration runs.
Reuses the Stage 20 nested training implementation, not the R2-only loader.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.linear_model import Ridge
from . import combined_cv_repeat2 as c
from . import ablation_cv_repeat2 as a

R2 = Path('training_data/macs/combined/prepared_v3_2_travel_mortgage_repeat2')
R3 = Path('training_data/macs/combined/prepared_v3_2_travel_mortgage_repeat3')
OLD = Path('results/training/cosine_branch_ablation_medium_g10_g11_seed42_expanded_v1')
OUT = Path('results/training/branch_ablation_medium_g9_g10_seed42_repeat3_v1')
FIG = Path('results/training_figures/branch_ablation_medium_g9_g10_seed42_repeat3_v1')
CONFIGS = {'M1_trigger': ('M1_trigger', 9), 'M2_trigger_history': ('M2_trigger_history', 9)}
CONFIGS.update({f'{v}_G{d}': (v, d) for d in (9,10) for v in
                ('M3_trigger_graph','M4_full','M5_graph_only')})
TOLERANCES = (0., .05)
KEYS = a.KEYS


def check_alignment(old, new):
    """Preserve every original inference, target, scenario and fold in order."""
    keys = ['sample_index','domain','task_id','scenario_id','leakage_group',
            'trial_id','inference_id','validation_fold','input_sha256']
    prefix = new.iloc[:len(old)].reset_index(drop=True)
    c.require(len(new)>=len(old) and prefix[keys].equals(old[keys].reset_index(drop=True)),
              'Repeat-2 identity/fold prefix mismatch')
    c.require(np.allclose(prefix.quality_gap,old.quality_gap,atol=1e-10,rtol=0), 'Old target changed')
    return np.arange(len(old))


def load_repeat3(root):
    from prepare_combined_v32_repeat3 import verify_prepared
    root = Path(root).resolve(); path = root/R3
    verify_prepared(root)
    old_arrays,old_meta,old_manifest = c.load_combined(root/R2)
    m = c.read_json(path/'preparation_manifest.json')
    c.require(m['feature_columns']==c.GRAPH_COLUMNS and m['fold_count']==5 and
              m['rows']==4171 and m['trials']==240 and m['scenarios']==40 and
              m['group_by']=='leakage_group', 'Unexpected R3 contract')
    c.require(m['source_sha256'][str(R2/'preparation_manifest.json').replace('\\','/')]==
              c.sha(root/R2/'preparation_manifest.json'), 'R2 manifest mismatch')
    with np.load(path/'model_arrays.npz',allow_pickle=False) as z:
        c.require(set(z.files)==set(c.DIMS),'Unexpected arrays')
        arrays={k:z[k] for k in c.DIMS}
    for k,d in c.DIMS.items():
        x=arrays[k]; c.require(x.shape==(4171,d) and x.dtype==np.float32 and np.isfinite(x).all(), 'Invalid '+k)
        c.require(np.array_equal(x[:3028],old_arrays[k]), 'R2 array changed: '+k)
    meta=pd.read_csv(path/'sample_metadata.csv')
    c.require(len(meta)==4171 and meta.inference_id.is_unique and
              np.array_equal(meta.sample_index,np.arange(len(meta))) and meta.trial_id.nunique()==240 and
              meta.scenario_id.nunique()==40 and meta.scenario_id.eq(meta.domain+'::'+meta.task_id).all() and
              meta.domain.value_counts().to_dict()=={'travel':2260,'mortgage':1911} and
              meta.split.eq('train').all() and meta.dataset.eq('macs').all() and
              meta.run_status.isin(['completed','primary_output_limit']).all(),'Invalid R3 metadata')
    for domain,spec in m['domains'].items():
        sub=meta[meta.domain.eq(domain)]
        c.require(set(sub.task_id)==set(spec['train_scenarios']) and not set(sub.task_id)&set(spec['heldout_scenarios']) and
                  sub.trial_id.nunique()==120,'Domain/held-out mismatch')
    c.require(meta.groupby(['scenario_id','primary_backend','repeat_index']).trial_id.nunique().eq(1).all() and
              meta.groupby('scenario_id').trial_id.nunique().eq(6).all() and set(meta.repeat_index)=={1,2,3} and
              set(meta.primary_backend)=={'llm','slm'}, 'Trial slots mismatch')
    c.require(set(meta.validation_fold)==set(range(5)), 'Fold IDs')
    for k in ('scenario_id','input_sha256','trial_id','leakage_group'):
        c.require(meta[k].notna().all() and meta.groupby(k).validation_fold.nunique().eq(1).all(),'Outer leakage: '+k)
        c.require(meta.groupby(k).leakage_group.nunique().eq(1).all(),'Inner leakage: '+k)
    c.require(meta.history_complete.astype(str).str.lower().eq('true').all() and
              meta.missing_history_messages.eq(0).all() and meta.ambiguous_history_messages.eq(0).all(),'Incomplete history')
    for b in ('llm','slm'):
        q=meta[f'{b}_judge_quality_score'].to_numpy(float); flag=meta[f'{b}_critical_error'].astype(str).str.lower()
        c.require(meta[f'{b}_judge_status'].eq('scored').all() and np.isfinite(q).all() and
                  ((q>=0)&(q<=1)).all() and flag.isin(['true','false']).all(),'Invalid label: '+b)
        meta[f'{b}_critical_error']=flag.eq('true')
        for suffix in ('latency_ms','cost_usd'):
            x=meta[f'{b}_{suffix}'].to_numpy(float)
            c.require(np.isfinite(x).all() and ((x>0) if suffix=='latency_ms' else (x>=0)).all(),'Invalid telemetry: '+b+suffix)
    gap=meta.llm_judge_quality_score-meta.slm_judge_quality_score
    c.require(np.allclose(gap,meta.quality_gap,atol=1e-10,rtol=0) and
              np.allclose(gap,arrays['y_quality_gap'][:,0],atol=1e-7,rtol=0),'Target mismatch')
    c.validate_graph(arrays['X_graph'])
    check_alignment(old_meta,meta)
    return arrays,meta,m,old_meta


def signature(root, model_config, train_config):
    import keras
    root=Path(root)
    return json.loads(json.dumps(dict(prepared_manifest_sha256=c.sha(root/R3/'preparation_manifest.json'),
        repeat2_manifest_sha256=c.sha(root/R2/'preparation_manifest.json'),model_config=asdict(model_config),
        train_config=asdict(train_config),weighting='unweighted',ridge_alpha=1.,tolerances=TOLERANCES,
        implementation_sha256=c.sha(Path(__file__)),base_implementation_sha256=c.sha(Path(c.__file__)),
        ablation_implementation_sha256=c.sha(Path(a.__file__)),keras_version=keras.__version__,
        backend=keras.backend.backend(),numpy_version=np.__version__,sklearn_version=sklearn.__version__)))


def verify_config(path, meta, sig, name):
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    c.require(m['status']=='PASS' and m['configuration']==name and m['rows']==len(meta) and
              all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],
              'Existing run differs or is damaged: '+str(path))
    p=pd.read_csv(path/'oof_predictions.csv')
    c.require(p[KEYS[:-1]].equals(meta[KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,atol=1e-10,rtol=0) and
              np.isfinite(p[['ridge','mlp']].to_numpy(float)).all(),'OOF mismatch')
    return p


def diagnostic_rows(meta,y,tr,va,tp,vp,info,name,fold):
    rows=[]; h=info['inner_history']; k=info['best_epochs']-1
    for domain in ('combined','travel','mortgage'):
        tm=np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy()
        vm=np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
        if not tm.any() or not vm.any(): continue
        te=tp[tm]-y[tr][tm]; ve=vp[vm]-y[va][vm]
        tmae=float(np.abs(te).mean()); vmae=float(np.abs(ve).mean())
        rows.append(dict(configuration=name,fold=int(fold),domain=domain,parameters=info['parameters'],
            best_epoch=k+1,epochs_run=len(h['loss']),inner_train_loss_at_best=h['loss'][k],
            inner_val_loss_at_best=h['val_loss'][k],inner_val_loss_growth=h['val_loss'][-1]-h['val_loss'][k],
            outer_train_mae=tmae,outer_val_mae=vmae,outer_mae_gap=vmae-tmae,
            outer_train_rmse=float(np.sqrt(np.mean(te**2))),outer_val_rmse=float(np.sqrt(np.mean(ve**2)))))
    return rows


def run_config(root, data, name, model_config, train_config, output=None):
    import keras
    root=Path(root); arrays,meta,m,_=data; variant,dim=CONFIGS[name]; branches=a.BRANCHES[variant]
    output=Path(output) if output is not None else root/OUT
    target=output/name; sig=signature(root,model_config,train_config)
    if target.exists():
        verify_config(target,meta,sig,name); print('Verified existing:',target); return target
    target.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.r3_',dir=target.parent))
    y=arrays['y_quality_gap'][:,0]; folds=meta.validation_fold.to_numpy()
    preds={k:np.full(len(meta),np.nan) for k in ('ridge','mlp')}; diagnostics=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
            print(f'{name} | fold {fold} | train {len(tr)} | validation {len(va)}',flush=True)
            x,z,_=c.make_inputs(arrays,branches,tr,va,m['feature_columns'],dim)
            ridge=Ridge(alpha=1.).fit(np.concatenate([x[b] for b in branches],axis=1),y[tr])
            preds['ridge'][va]=np.clip(ridge.predict(np.concatenate([z[b] for b in branches],axis=1)),-1,1)
            # Existing synchronous M5 registry guard also works for all other variants.
            with a.graph_only_variant():
                vp,model,pre,info=c.train_fold(arrays,meta,tr,va,branches,m['feature_columns'],dim,'unweighted',model_config,train_config)
            a.validate_history(info,meta,fold,train_config)
            preds['mlp'][va]=vp
            tp=model.predict(x,verbose=0).reshape(-1)
            c.require(np.isfinite(tp).all() and np.isfinite(vp).all(),'Nonfinite predictions')
            diagnostics.extend(diagnostic_rows(meta,y,tr,va,tp,vp,info,name,fold))
            dest=stage/f'fold_{fold}'; dest.mkdir()
            joblib.dump(ridge,dest/'ridge.joblib'); model.save(dest/'model.keras')
            if pre is not None: joblib.dump(pre,dest/'graph_preprocessor.joblib')
            c.write_json(dest/'training_history.json',info)
            print(f'  Selected epochs: {info["best_epochs"]}; outer MAE: {np.abs(y[va]-vp).mean():.4f}',flush=True)
            del model; keras.backend.clear_session()
        c.require(all(np.isfinite(p).all() for p in preds.values()),'Incomplete OOF')
        df=meta[KEYS].copy()
        for k,p in preds.items(): df[k]=p
        df.to_csv(stage/'oof_predictions.csv',index=False)
        pd.DataFrame(diagnostics).to_csv(stage/'overfitting_diagnostics.csv',index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='branch_ablation_repeat3_v1',
            configuration=name,branches=list(branches),graph_dim=dim if 'graph' in branches else None,
            rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig,name); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def matched_metrics(old_meta, old_predictions, new_predictions):
    y=old_meta.quality_gap.to_numpy(float); rows=[]; routes=[]
    for label,pred in [('repeat2',old_predictions),('repeat3_matched',new_predictions)]:
        dm,_,dr,_=c.summarize(old_meta,y,pred,TOLERANCES)
        rows.append(dm.assign(cohort=label)); routes.append(dr.assign(cohort=label))
    return pd.concat(rows,ignore_index=True),pd.concat(routes,ignore_index=True)


def create_report(root,data,model_config,train_config,output=None):
    root=Path(root); arrays,meta,m,old_meta=data; sig=signature(root,model_config,train_config)
    output=Path(output) if output is not None else root/OUT
    y=arrays['y_quality_gap'][:,0]; folds=meta.validation_fold.to_numpy()
    mean=np.full(len(meta),np.nan)
    for fold in sorted(set(folds)): mean[folds==fold]=y[folds!=fold].mean()
    predictions={'mean':mean}; diagnostics=[]; hashes={}
    for name in CONFIGS:
        p=verify_config(output/name,meta,sig,name)
        hashes[name]=c.sha(output/name/'experiment_manifest.json')
        for kind in ('ridge','mlp'): predictions[f'{kind}_{name}']=p[kind].to_numpy(float)
        diagnostics.append(pd.read_csv(output/name/'overfitting_diagnostics.csv'))
    dm,sr,dr,rr=c.summarize(meta,y,predictions,TOLERANCES)
    oof=meta[KEYS].copy()
    for k,p in predictions.items(): oof[k]=p
    fold_rows=[]; fold_routes=[]
    for fold in sorted(set(folds)):
        for domain,ix in c._subsets(meta):
            ix=ix[folds[ix]==fold]
            for name,p in predictions.items():
                fold_rows.append(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.regression_metrics(y[ix],p[ix])))
                fold_routes.extend(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.route_stats(meta.iloc[ix],p[ix],t)) for t in TOLERANCES)
    # R2 notebook 23 includes R2 G9/M1/M2 references and trained G10, exactly matching names.
    ref=root/OLD; refm=c.read_json(ref/'experiment_manifest.json')
    c.require(refm['status']=='PASS' and refm['rows']==3028 and refm['prepared_manifest_sha256']==sig['repeat2_manifest_sha256'] and
              all(refm[k]==sig[k] for k in ('model_config','train_config','weighting','ridge_alpha','tolerances')) and
              refm['base_implementation_sha256']==sig['base_implementation_sha256'] and
              c.file_hashes(ref)==refm['artifact_sha256'],'Historical reference mismatch')
    refp=pd.read_csv(ref/'oof_predictions.csv')
    c.require(refp[KEYS[:-1]].equals(old_meta[KEYS[:-1]]) and np.allclose(refp.quality_gap,old_meta.quality_gap,atol=1e-10,rtol=0), 'Reference OOF mismatch')
    old_predictions={k:refp[k].to_numpy(float) for k in predictions}
    c.require(all(np.isfinite(p).all() for p in old_predictions.values()),'Invalid reference predictions')
    ix=check_alignment(old_meta,meta)
    matched,matched_route=matched_metrics(old_meta,old_predictions,{k:p[ix] for k,p in predictions.items()})
    olddm,_,olddr,_=c.summarize(old_meta,old_meta.quality_gap.to_numpy(float),old_predictions,TOLERANCES)
    # Positive improvement = lower error. Full cohorts differ; matched is the primary comparison.
    effects=[]
    for domain in ('combined','travel','mortgage'):
        d=dm[dm.domain.eq(domain)].set_index('model')
        for kind in ('ridge','mlp'):
            for dim in (9,10):
                for label,before,after in [('history_given_trigger','M1_trigger','M2_trigger_history'),
                    ('graph_given_trigger','M1_trigger',f'M3_trigger_graph_G{dim}'),
                    ('graph_given_trigger_history','M2_trigger_history',f'M4_full_G{dim}'),
                    ('history_given_trigger_graph',f'M3_trigger_graph_G{dim}',f'M4_full_G{dim}'),
                    ('trigger_given_graph',f'M5_graph_only_G{dim}',f'M3_trigger_graph_G{dim}')]:
                    b,q=d.loc[f'{kind}_{before}'],d.loc[f'{kind}_{after}']
                    effects.append(dict(domain=domain,model_type=kind,graph_dim=dim,comparison=label,
                        mae_improvement=b.mae-q.mae,macro_mae_improvement=b.scenario_macro_mae-q.scenario_macro_mae,r2_change=q.r2-b.r2))
    graph=[]
    for domain in ('combined','travel','mortgage'):
        d=dm[dm.domain.eq(domain)].set_index('model')
        for kind in ('ridge','mlp'):
            for v in ('M3_trigger_graph','M4_full','M5_graph_only'):
                b,q=d.loc[f'{kind}_{v}_G9'],d.loc[f'{kind}_{v}_G10']
                graph.append(dict(domain=domain,model_type=kind,variant=v,mae_improvement=b.mae-q.mae,
                                  macro_mae_improvement=b.scenario_macro_mae-q.scenario_macro_mae,r2_change=q.r2-b.r2))
    diag=pd.concat(diagnostics,ignore_index=True)
    tables=dict(oof_predictions=oof,model_summary=dm.query("domain == 'combined'"),domain_metrics=dm,
        scenario_metrics=sr,routing_summary=dr.query("domain == 'combined'"),domain_routing_metrics=dr,
        scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_rows),fold_routing_metrics=pd.DataFrame(fold_routes),
        overfitting_diagnostics=diag,branch_effects=pd.DataFrame(effects),graph_feature_effects=pd.DataFrame(graph),
        matched_repeat2_regression=matched,matched_repeat2_routing=matched_route,
        full_cohort_regression=pd.concat([olddm.assign(cohort='repeat2_3028'),dm.assign(cohort='repeat3_4171')]),
        full_cohort_routing=pd.concat([olddr.assign(cohort='repeat2_3028'),dr.assign(cohort='repeat3_4171')]))
    report=output/'report'; report_sig=dict(**sig,configuration_manifests=hashes,
        reference_manifest_sha256=c.sha(ref/'experiment_manifest.json'),reference_environment_matches=
        all(refm[k]==sig[k] for k in ('keras_version','backend','numpy_version','sklearn_version')))
    if report.exists():
        rm=c.read_json(report/'experiment_manifest.json')
        c.require(rm['status']=='PASS' and all(rm.get(k)==v for k,v in report_sig.items()) and
                  c.file_hashes(report)==rm['artifact_sha256'],'Existing report mismatch')
        return report
    stage=Path(tempfile.mkdtemp(prefix='.r3_report_',dir=output))
    try:
        for name,df in tables.items(): df.to_csv(stage/(name+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='branch_ablation_repeat3_report_v1',
            **report_sig,rows=len(meta),matched_rows=len(old_meta),fold_count=5,artifact_sha256=c.file_hashes(stage),
            limitations=['Development OOF only. No held-out workflows or model APIs.',
                         'R2 vs R3 matched rows control evaluation cohort, not seed variability or label noise.',
                         'Retrospective routing uses paired step telemetry, not live workflow quality/cost/latency.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
