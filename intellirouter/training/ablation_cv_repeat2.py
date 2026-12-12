"""Stage 21: controlled branch ablations on frozen Stage 19 data.
Reuse the completed M4 run; train only M1/M2/M3/M5. No model APIs.
The Stage 20 source and its historical implementation hashes stay unchanged.
"""
from __future__ import annotations
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from . import combined_cv_repeat2 as c

NEW_VARIANTS = ('M1_trigger', 'M2_trigger_history', 'M3_trigger_graph', 'M5_graph_only')
ALL_VARIANTS = (*NEW_VARIANTS[:3], 'M4_full', NEW_VARIANTS[-1])
BRANCHES = {**c.ABLATIONS, 'M5_graph_only': ('graph',)}
KEYS = ['sample_index', 'domain', 'task_id', 'scenario_id', 'leakage_group',
        'trial_id', 'inference_id', 'validation_fold', 'quality_gap']
SIGNATURE_KEYS = ('prepared_manifest_sha256','model_config','train_config','graph_dim',
                  'graph_features','weighting','ridge_alpha','tolerances','implementation_sha256',
                  'keras_version','backend','numpy_version','sklearn_version','rows','scenarios','fold_count')


@contextmanager
def graph_only_variant():
    """Temporarily register the graph-only tuple in the unchanged Stage 20 runner.
    Synchronous notebook use only; restore registry even on failure.
    """
    key = 'M5_graph_only'
    c.require(key not in c.ABLATIONS, 'Graph-only registry already modified; restart kernel')
    c.ABLATIONS[key] = BRANCHES[key]
    try:
        yield
    finally:
        del c.ABLATIONS[key]


def build_variant(name, config, graph_dim=9):
    with graph_only_variant():
        return c.build_model(BRANCHES[name], config, graph_dim)


def validate_reference(prepared, reference, meta, model_config, train_config,
                       graph_dim=9, weighting='unweighted', ridge_alpha=1., tolerances=(0.,.05)):
    """Fail closed if existing M4 is not an exact configuration reference."""
    import keras
    m = c.verify_experiment(reference, meta)
    expected = dict(prepared_manifest_sha256=c.sha(Path(prepared)/'preparation_manifest.json'),
                    model_config=asdict(model_config),train_config=asdict(train_config),
                    variants=['M4_full'], graph_dim=graph_dim,graph_features=list(c.graph_features(graph_dim)),
                    weighting=weighting,ridge_alpha=ridge_alpha,tolerances=list(tolerances),
                    implementation_sha256=c.sha(Path(c.__file__)),keras_version=keras.__version__,
                    backend=keras.backend.backend(),numpy_version=np.__version__,sklearn_version=sklearn.__version__)
    expected=json.loads(json.dumps(expected))
    diffs=[k for k,v in expected.items() if m.get(k)!=v]
    c.require(not diffs, 'Existing M4 reference differs: '+', '.join(diffs)+'. Restore original settings/environment; no automatic retraining.')
    return m


def run_ablations(prepared, output, reference, *, model_config, train_config,
                  graph_dim=9, weighting='unweighted', ridge_alpha=1., tolerances=(0.,.05)):
    _,meta,_=c.load_combined(prepared)
    validate_reference(prepared,reference,meta,model_config,train_config,graph_dim,weighting,ridge_alpha,tolerances)
    with graph_only_variant():
        return c.run_combined_cv(prepared,output,model_config=model_config,train_config=train_config,
                                 graph_dim=graph_dim,weighting=weighting,variants=NEW_VARIANTS,
                                 ridge_alpha=ridge_alpha,tolerances=tolerances)


def merge_predictions(reference, new, meta):
    """Use identical OOF identities and mean baseline; no recomputation of M4."""
    old, cur = [pd.read_csv(Path(p)/'oof_predictions.csv') for p in (reference,new)]
    c.require(old[KEYS[:-1]].equals(cur[KEYS[:-1]]) and old[KEYS[:-1]].equals(meta[KEYS[:-1]])
              and np.allclose(old.quality_gap,cur.quality_gap,atol=1e-10,rtol=0)
              and np.allclose(old.quality_gap,meta.quality_gap,atol=1e-10,rtol=0), 'OOF identity/target mismatch')
    c.require(np.allclose(old['mean'],cur['mean'],atol=1e-10,rtol=0),'Mean baseline differs')
    oof=cur[KEYS+['mean']].copy()
    for v in ALL_VARIANTS:
        source=old if v=='M4_full' else cur
        for kind in ('ridge','mlp'):
            name=f'{kind}_{v}'; oof[name]=source[name]
    c.require(np.isfinite(oof.drop(columns=KEYS).to_numpy(float)).all(),'Nonfinite OOF values')
    return oof


def validate_history(h, meta, fold, cfg):
    """Check that every variant used the identical original inner and outer splits."""
    folds=meta.validation_fold.to_numpy(); tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
    it,iv=c.inner_indices(meta,tr,va,cfg)
    for name,idx in [('inner_train_indices',it),('inner_val_indices',iv),('outer_train_indices',tr),('outer_val_indices',va)]:
        c.require(np.array_equal(h[name],idx),f'Fold {fold}: {name} differs')
    t=h['inner_history']; best=h['best_epochs']
    c.require(best==int(np.argmin(t['val_loss']))+1 and len(h['refit_history']['loss'])==best,'Invalid epoch selection')
    return tr,va


def refit_diagnostics(arrays, meta, columns, oof, reference, new, cfg, graph_dim):
    """Load saved fold models (no fitting); compare inference-mode train/val errors.
    The source folders have already been checksum-verified. Load only local,
    trusted joblib and Keras artifacts from these experiment folders.
    """
    import keras
    y=arrays['y_quality_gap'][:,0]; rows=[]
    for v in ALL_VARIANTS:
        root=Path(reference if v=='M4_full' else new)
        for fold in sorted(meta.validation_fold.unique()):
            p=root/v/f'fold_{fold}'; h=c.read_json(p/'training_history.json')
            tr,va=validate_history(h,meta,fold,cfg)
            branches=BRANCHES[v]
            pre=joblib.load(p/'graph_preprocessor.joblib') if 'graph' in branches else None
            if pre is not None:
                c.require(tuple(pre.feature_names)==c.graph_features(graph_dim),'Saved graph schema differs')
            def inputs(idx):
                d={b:arrays['X_'+b][idx] for b in branches if b!='graph'}
                if pre is not None: d['graph']=pre.transform(arrays['X_graph'][idx],feature_columns=columns)
                return d
            keras.backend.clear_session()
            model=keras.models.load_model(p/'model.keras',compile=False)
            c.require(model.count_params()==h['parameters'],'Model parameter mismatch')
            a=model.predict(inputs(tr),verbose=0).reshape(-1)
            b=model.predict(inputs(va),verbose=0).reshape(-1)
            expected=oof.iloc[va]['mlp_'+v].to_numpy(float)
            # Minor platform-dependent numeric round-off is allowed, not new predictions.
            c.require(np.allclose(b,expected,rtol=1e-4,atol=1e-5),f'Saved MLP replay differs: {v} fold {fold}')
            t=h['inner_history']; k=h['best_epochs']-1
            for domain in ('combined','travel','mortgage'):
                tm=np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy()
                vm=np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
                if not tm.any() or not vm.any(): continue
                aerr=a[tm]-y[tr][tm]; berr=expected[vm]-y[va][vm]
                tmae=float(np.abs(aerr).mean()); vmae=float(np.abs(berr).mean())
                rows.append(dict(variant=v,fold=int(fold),domain=domain,parameters=h['parameters'],
                    train_rows=int(tm.sum()),validation_rows=int(vm.sum()),best_epoch=k+1,epochs_run=len(t['loss']),
                    inner_train_loss_at_best=t['loss'][k],inner_val_loss_at_best=t['val_loss'][k],
                    inner_train_loss_last=t['loss'][-1],inner_val_loss_last=t['val_loss'][-1],
                    inner_val_loss_growth=float(t['val_loss'][-1]-t['val_loss'][k]),
                    outer_train_mae=tmae,outer_val_mae=vmae,outer_mae_gap=vmae-tmae,
                    outer_train_rmse=float(np.sqrt(np.mean(aerr**2))),outer_val_rmse=float(np.sqrt(np.mean(berr**2))),
                    replay_max_abs_error=float(np.max(np.abs(b-expected)))))
            del model
    keras.backend.clear_session()
    return pd.DataFrame(rows)


def branch_effects(dm):
    """Positive improvement means adding a branch reduced OOF error."""
    comparisons=[('history_given_trigger','M1_trigger','M2_trigger_history'),
                 ('graph_given_trigger','M1_trigger','M3_trigger_graph'),
                 ('graph_given_trigger_history','M2_trigger_history','M4_full'),
                 ('history_given_trigger_graph','M3_trigger_graph','M4_full'),
                 ('trigger_given_graph','M5_graph_only','M3_trigger_graph')]
    rows=[]
    for domain in ('combined','travel','mortgage'):
        m=dm[dm.domain.eq(domain)].set_index('model')
        for kind in ('ridge','mlp'):
            for label,before,after in comparisons:
                a=m.loc[kind+'_'+before]; b=m.loc[kind+'_'+after]
                rows.append(dict(domain=domain,model_type=kind,comparison=label,before=before,after=after,
                                 mae_before=a.mae,mae_after=b.mae,mae_improvement=a.mae-b.mae,
                                 macro_mae_improvement=a.scenario_macro_mae-b.scenario_macro_mae,rmse_improvement=a.rmse-b.rmse))
    return pd.DataFrame(rows)


def create_report(prepared, reference, new, report, *, model_config, train_config,
                  graph_dim=9,weighting='unweighted',ridge_alpha=1.,tolerances=(0.,.05)):
    """Merge validated runs; write analysis only, retaining source model artifacts."""
    arrays,meta,pm=c.load_combined(prepared); reference,new,report=map(Path,(reference,new,report))
    ref=validate_reference(prepared,reference,meta,model_config,train_config,graph_dim,weighting,ridge_alpha,tolerances)
    cur=c.verify_experiment(new,meta)
    c.require(cur['variants']==list(NEW_VARIANTS),'Unexpected diagnostic variants')
    c.require(all(ref[k]==cur[k] for k in SIGNATURE_KEYS),'M4 and ablation settings differ')
    signature=dict(reference_manifest_sha256=c.sha(reference/'experiment_manifest.json'),
                   ablation_manifest_sha256=c.sha(new/'experiment_manifest.json'),
                   prepared_manifest_sha256=ref['prepared_manifest_sha256'],
                   analysis_implementation_sha256=c.sha(Path(__file__)),variants=list(ALL_VARIANTS))
    if report.exists():
        m=c.read_json(report/'experiment_manifest.json')
        c.require(m['status']=='PASS' and all(m[k]==v for k,v in signature.items()) and
                  c.file_hashes(report)==m['artifact_sha256'],'Existing ablation report differs; choose new folder')
        return report
    oof=merge_predictions(reference,new,meta)
    pred={name:oof[name].to_numpy(float) for name in oof.columns if name not in KEYS}
    y=arrays['y_quality_gap'][:,0]
    dm,sr,dr,rr=c.summarize(meta,y,pred,tolerances)
    fold_rows=[]; fold_routes=[]
    for fold in sorted(meta.validation_fold.unique()):
        for domain in ('combined','travel','mortgage'):
            ix=np.flatnonzero(meta.validation_fold.eq(fold).to_numpy() & (True if domain=='combined' else meta.domain.eq(domain).to_numpy()))
            for name,p in pred.items():
                fold_rows.append(dict(model=name,fold=int(fold),domain=domain,rows=len(ix),**c.regression_metrics(y[ix],p[ix])))
                fold_routes.extend(dict(model=name,fold=int(fold),domain=domain,rows=len(ix),**c.route_stats(meta.iloc[ix],p[ix],t)) for t in tolerances)
    diagnostic=refit_diagnostics(arrays,meta,pm['feature_columns'],oof,reference,new,train_config,graph_dim)
    tables=dict(oof_predictions=oof,domain_metrics=dm,scenario_metrics=sr,domain_routing_metrics=dr,
                scenario_routing_metrics=rr,model_summary=dm[dm.domain.eq('combined')].drop(columns='domain'),
                routing_summary=dr[dr.domain.eq('combined')].drop(columns='domain'),fold_metrics=pd.DataFrame(fold_rows),
                fold_routing_metrics=pd.DataFrame(fold_routes),overfitting_diagnostics=diagnostic,
                branch_effects=branch_effects(dm))
    report.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.abl_report_',dir=report.parent))
    try:
        for name,table in tables.items(): table.to_csv(stage/(name+'.csv'),index=False)
        for variant in ALL_VARIANTS:
            source=reference if variant=='M4_full' else new
            for fold in range(ref['fold_count']):
                rel=Path(variant)/f'fold_{fold}'/'training_history.json'; target=stage/rel
                target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source/rel,target)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='ablation_report_v1',
                     **signature,fold_count=ref['fold_count'],model_config=ref['model_config'],train_config=ref['train_config'],
                     graph_dim=graph_dim,weighting=weighting,rows=len(meta),reference=str(reference.name),new_run=str(new.name),
                     artifact_sha256=c.file_hashes(stage),limitations=['M4 reused; report contains histories and metrics, not new model binaries.',
                     'Outer refit train vs validation gap measures generalization across scenarios; domain composition and model capacity may also affect the gap.',
                     'Branch removal changes parameter count; results are conditional contributions, not causal proof of overfitting.',
                     'One seed; exploratory development OOF only. No live workflow cost/latency/GSR or held-out evaluation.']))
        c.publish(stage,report)
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    return report
