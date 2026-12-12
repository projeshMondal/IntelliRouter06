"""Run reproducible development CV using frozen Notebook 15 artifacts."""
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import sklearn
import keras
import joblib
from sklearn.linear_model import Ridge
from .data_preparation import sha, GRAPH_COLUMNS
from .mlp import ABLATIONS, ModelConfig
from .trainer import TrainConfig, train_outer_fold, make_inputs
from .evaluation import regression_metrics, routing_metrics


def load_prepared(path, expected_rows=731):
    path=Path(path)
    manifest=json.loads((path/'preparation_manifest.json').read_text(encoding='utf-8'))
    if manifest['status']!='PASS' or manifest['rows']!=expected_rows or manifest['feature_columns']!=GRAPH_COLUMNS:
        raise ValueError('Unexpected prepared dataset')
    required={'model_arrays.npz','sample_metadata.csv','fold_summary.csv','graph_feature_statistics.csv'}
    if set(manifest['artifact_sha256'])!=required or any(sha(path/k)!=v for k,v in manifest['artifact_sha256'].items()):
        raise ValueError('Prepared artifact fingerprint mismatch')
    with np.load(path/'model_arrays.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in ('X_trigger','X_history','X_graph','y_quality_gap')}
    meta=pd.read_csv(path/'sample_metadata.csv')
    for k,d in [('X_trigger',384),('X_history',384),('X_graph',10),('y_quality_gap',1)]:
        a=arrays[k]
        if a.shape!=(expected_rows,d) or a.dtype!=np.float32 or not np.isfinite(a).all():
            raise ValueError(f'Invalid array {k}')
    if len(meta)!=expected_rows or not np.array_equal(meta.sample_index,np.arange(expected_rows)) or not meta.inference_id.is_unique:
        raise ValueError('Metadata identity mismatch')
    if not meta.split.eq('train').all() or meta.task_id.nunique()!=20 or set(meta.validation_fold)!=set(range(manifest['fold_count'])):
        raise ValueError('Invalid development partition')
    for k in ('task_id','input_sha256','trial_id'):
        if not meta.groupby(k).validation_fold.nunique().eq(1).all():
            raise ValueError(f'Fold leakage: {k}')
    if not np.allclose(arrays['y_quality_gap'][:,0],meta.llm_judge_quality_score-meta.slm_judge_quality_score,atol=1e-7):
        raise ValueError('Target mismatch')
    for b in ('llm','slm'):
        k=f'{b}_critical_error'
        flag=meta[k].astype(str).str.lower()
        if not flag.isin(['true','false']).all(): raise ValueError('Invalid critical flag')
        meta[k]=flag.eq('true')
    return arrays,meta,manifest


def run_cv(prepared, output, *, model_config=ModelConfig(), train_config=TrainConfig(),
           variants=tuple(ABLATIONS), ridge_alpha=1.0, tolerances=(0.,.05), expected_rows=731):
    arrays,meta,manifest=load_prepared(prepared,expected_rows)
    output=Path(output)
    if output.exists(): raise FileExistsError(output)
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(ABLATIONS):
        raise ValueError('Invalid ablations')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.cv_',dir=output.parent))
    groups=meta.task_id.to_numpy(); folds=meta.validation_fold.to_numpy(); y=arrays['y_quality_gap'][:,0]
    cols=manifest['feature_columns']
    names=['mean']+[f'{kind}_{v}' for v in variants for kind in ('ridge','mlp')]
    oof={name:np.full(len(y),np.nan) for name in names}; records=[]; routes=[]
    def record(name,fold,idx,pred):
        if np.isfinite(oof[name][idx]).any(): raise ValueError('Duplicate OOF prediction')
        oof[name][idx]=pred
        records.append(dict(model=name,fold=int(fold),rows=len(idx),**regression_metrics(y[idx],pred)))
        routes.extend(dict(model=name,fold=int(fold),**routing_metrics(meta.iloc[idx],pred,t)) for t in tolerances)
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
            record('mean',fold,va,np.full(len(va),y[tr].mean()))
            for variant in variants:
                branches=ABLATIONS[variant]
                print(f'Fold {fold} | {variant} | train={len(tr)} validation={len(va)}',flush=True)
                a,b,_=make_inputs(arrays,branches,tr,va,cols)
                ridge=Ridge(alpha=ridge_alpha).fit(np.concatenate([a[k] for k in branches],axis=1),y[tr])
                pred=np.clip(ridge.predict(np.concatenate([b[k] for k in branches],axis=1)),-1,1)
                record('ridge_'+variant,fold,va,pred)
                pred,model,pre,info=train_outer_fold(arrays,groups,tr,va,branches,cols,model_config,train_config)
                record('mlp_'+variant,fold,va,pred)
                p=tmp/variant/f'fold_{fold}'; p.mkdir(parents=True)
                model.save(p/'model.keras')
                if pre is not None: joblib.dump(pre,p/'graph_preprocessor.joblib')
                (p/'training_history.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
                print(f'  epochs={info["best_epochs"]} MAE={records[-1]["mae"]:.4f}',flush=True)
                del model
        if any(not np.isfinite(p).all() for p in oof.values()): raise ValueError('Incomplete OOF predictions')
        pred_df=meta[['sample_index','task_id','trial_id','inference_id','validation_fold','quality_gap']].copy()
        summary=[]; scenario=[]; overall_routes=[]
        for name,pred in oof.items():
            pred_df[name]=pred
            for task in sorted(set(groups)):
                idx=np.flatnonzero(groups==task)
                scenario.append(dict(model=name,task_id=task,rows=len(idx),**regression_metrics(y[idx],pred[idx])))
            macro=np.mean([r['mae'] for r in scenario if r['model']==name])
            summary.append(dict(model=name,**regression_metrics(y,pred),scenario_macro_mae=float(macro)))
            overall_routes.extend(dict(model=name,**routing_metrics(meta,pred,t)) for t in tolerances)
        for name,df in [('oof_predictions',pred_df),('fold_metrics',pd.DataFrame(records)),
                        ('scenario_metrics',pd.DataFrame(scenario)),('model_summary',pd.DataFrame(summary)),
                        ('fold_routing_metrics',pd.DataFrame(routes)),('routing_summary',pd.DataFrame(overall_routes))]:
            df.to_csv(tmp/(name+'.csv'),index=False)
        config=dict(status='PASS',prepared_manifest_sha256=sha(Path(prepared)/'preparation_manifest.json'),
                    model_config=asdict(model_config),train_config=asdict(train_config),variants=list(variants),
                    ridge_alpha=ridge_alpha,tolerances=list(tolerances),keras_version=keras.__version__,
                    backend=keras.backend.backend(),numpy_version=np.__version__,sklearn_version=sklearn.__version__,
                    limitations=['Development CV only; no final refit or held-out evaluation.',
                    'Fixed illustrative thresholds, retrospective step metrics, not live workflow GSR/cost/latency.',
                    'One seed; model comparisons exploratory; no automatic hyperparameter search.'])
        (tmp/'experiment_manifest.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
        tmp.rename(output)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise
    return output
