"""Notebook 22: controlled feature engineering on the frozen 3,028 rows.
No APIs or held-out data. Historical modules and artifacts are read-only.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import shutil
import tempfile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from . import combined_cv_repeat2 as c
from .evaluation import regression_metrics


@dataclass(frozen=True)
class FeatureConfig:
    graph_dim: int = 10
    graph_log: bool = False
    pca_dim: int | None = None
    weighting: str = 'unweighted'

    def __post_init__(self):
        c.require(self.graph_dim in (9, 10), 'graph_dim must be 9 or 10')
        c.require(self.pca_dim in (None, 32, 64, 128), 'Unsupported PCA dimension')
        c.require(self.weighting in ('unweighted', 'scenario_balanced'), 'Unknown weighting')


CONFIGS = {
    'F1': FeatureConfig(),
    'F2': FeatureConfig(graph_log=True),
    'F3': FeatureConfig(pca_dim=128),
    'F4': FeatureConfig(pca_dim=64),
    'F5': FeatureConfig(pca_dim=32),
}
BRANCHES = ('trigger', 'history', 'graph')
KEYS = ['sample_index', 'domain', 'task_id', 'scenario_id', 'leakage_group',
        'trial_id', 'inference_id', 'validation_fold']
FIXED_TOLERANCES = (0., .05)


class FeaturePreprocessor:
    """Persist this object beside the model; fit only on the current training split."""
    def __init__(self, config: FeatureConfig):
        self.config = config
        self.feature_names = c.graph_features(config.graph_dim)

    def graph_input(self, x, columns):
        c.require(tuple(columns) == tuple(c.GRAPH_COLUMNS), 'Raw graph feature order changed')
        x = c.validate_graph(x)[:, [c.GRAPH_COLUMNS.index(k) for k in self.feature_names]].astype(np.float32)
        # Binary 0/1 features also pass through log1p; standardization cancels the scale change.
        return np.log1p(x) if self.config.graph_log else x

    def fit(self, arrays, fit_idx, columns, seed):
        idx = np.asarray(fit_idx, dtype=int)
        c.require(idx.ndim == 1 and len(idx) > 0 and len(np.unique(idx)) == len(idx), 'Invalid fit indices')
        self.fit_indices_ = idx.copy()
        self.graph_scaler_ = StandardScaler().fit(self.graph_input(arrays['X_graph'][idx], columns))
        self.constant_mask_ = self.graph_scaler_.var_ == 0
        self.pca_ = {}
        if self.config.pca_dim is not None:
            for b in ('trigger', 'history'):
                x = arrays['X_' + b][idx]
                c.require(self.config.pca_dim <= min(x.shape), 'Too few training rows for PCA')
                # Center only, no per-component standardization or whitening.
                self.pca_[b] = PCA(n_components=self.config.pca_dim, svd_solver='randomized',
                                   random_state=seed, whiten=False).fit(x)
        return self

    def transform(self, arrays, idx, columns):
        idx = np.asarray(idx, dtype=int)
        out = {}
        for b in ('trigger', 'history'):
            x = arrays['X_' + b][idx]
            out[b] = (self.pca_[b].transform(x) if b in self.pca_ else x).astype(np.float32, copy=False)
        g = self.graph_scaler_.transform(self.graph_input(arrays['X_graph'][idx], columns))
        g[:, self.constant_mask_] = 0
        out['graph'] = g.astype(np.float32, copy=False)
        c.require(all(np.isfinite(x).all() for x in out.values()), 'Nonfinite transformed input')
        return out

    def variance_summary(self):
        return {b: float(p.explained_variance_ratio_.sum()) for b, p in self.pca_.items()}


def make_inputs(arrays, fit_idx, apply_idx, columns, features, seed):
    c.require(not np.intersect1d(fit_idx, apply_idx).size, 'Preprocessing fit/apply overlap')
    pre = FeaturePreprocessor(features).fit(arrays, fit_idx, columns, seed)
    return pre.transform(arrays, fit_idx, columns), pre.transform(arrays, apply_idx, columns), pre


def build_model(features, model_config):
    # Reuse the exact historical architecture when the embedding dimensions are unchanged.
    if features.pca_dim is None:
        return c.build_model(BRANCHES, model_config, features.graph_dim)
    import keras
    from keras import layers
    inputs, outputs = {}, []
    for b in BRANCHES:
        inputs[b] = keras.Input(shape=(features.graph_dim if b == 'graph' else features.pca_dim,), name=b)
        x = inputs[b]
        for i, n in enumerate(model_config.graph_units if b == 'graph' else model_config.embedding_units):
            x = layers.Dense(n, activation='relu', name=f'{b}_dense_{i}')(x)
        outputs.append(x)
    x = layers.Concatenate(name='fusion')(outputs)
    for i, n in enumerate(model_config.shared_units):
        x = layers.Dense(n, activation='relu', name=f'shared_dense_{i}')(x)
        if i == 0 and model_config.dropout:
            x = layers.Dropout(model_config.dropout, name='shared_dropout')(x)
    y = layers.Dense(1, activation='tanh', name='quality_gap')(x)
    model = keras.Model(inputs=inputs, outputs=y, name='IntelliRouterMLP')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=model_config.learning_rate,
                                                  weight_decay=model_config.weight_decay),
                  loss=model_config.loss, metrics=[keras.metrics.MeanAbsoluteError(name='mae'),
                                                  keras.metrics.RootMeanSquaredError(name='rmse')])
    return model


def train_fold(arrays, meta, tr, va, columns, features, model_config, cfg):
    import keras
    it, iv = c.inner_indices(meta, tr, va, cfg)
    y = arrays['y_quality_gap']
    w, vw = (c.subset_weights(meta, i, features.weighting) for i in (it, iv))
    a, b, inner_pre = make_inputs(arrays, it, iv, columns, features, cfg.seed)
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)
    model = build_model(features, model_config)
    hist = model.fit(a, y[it], sample_weight=w,
                     validation_data=(b, y[iv]) if vw is None else (b, y[iv], vw),
                     epochs=cfg.max_epochs, batch_size=cfg.batch_size, verbose=cfg.verbose,
                     callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=cfg.patience,
                                                               restore_best_weights=False),
                                keras.callbacks.TerminateOnNaN()])
    losses = np.asarray(hist.history['val_loss'])
    c.require(len(losses) and np.isfinite(losses).all() and np.isfinite(hist.history['loss']).all(), 'Invalid inner loss')
    best = int(np.argmin(losses)) + 1
    inner_hist = {k: list(map(float, v)) for k, v in hist.history.items()}
    del model, hist
    # Fit fresh PCA and graph scaler on all outer-training rows, NOT the outer-validation rows.
    a, b, pre = make_inputs(arrays, tr, va, columns, features, cfg.seed)
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)
    model = build_model(features, model_config)
    refit = model.fit(a, y[tr], sample_weight=c.subset_weights(meta, tr, features.weighting),
                      epochs=best, batch_size=cfg.batch_size, verbose=cfg.verbose,
                      callbacks=[keras.callbacks.TerminateOnNaN()])
    c.require(len(refit.history['loss']) == best and np.isfinite(refit.history['loss']).all(), 'Invalid refit')
    pred = model.predict(b, verbose=0).reshape(-1)
    train_pred = model.predict(a, verbose=0).reshape(-1)
    c.require(np.isfinite(pred).all() and np.isfinite(train_pred).all(), 'Invalid predictions')
    info = dict(best_epochs=best, parameters=int(model.count_params()),
                inner_train_indices=it.tolist(), inner_val_indices=iv.tolist(),
                outer_train_indices=tr.tolist(), outer_val_indices=va.tolist(),
                graph_features=list(pre.feature_names), graph_constant_mask=pre.constant_mask_.tolist(),
                inner_pca_variance=inner_pre.variance_summary(), outer_pca_variance=pre.variance_summary(),
                inner_history=inner_hist, refit_history={k:list(map(float,v)) for k,v in refit.history.items()})
    return pred, train_pred, model, pre, info


def verify_run(path, meta, signature=None):
    path = Path(path)
    m = c.read_json(path/'experiment_manifest.json')
    c.require(m['status']=='PASS' and m['schema_version']=='feature_cv_repeat2_v1', 'Incomplete feature run')
    c.require(c.file_hashes(path)==m['artifact_sha256'], 'Feature run artifact fingerprint mismatch')
    if signature is not None:
        c.require(all(m.get(k)==v for k,v in signature.items()), 'Existing run settings differ; choose a new output folder')
    p = pd.read_csv(path/'oof_predictions.csv')
    c.require(p[KEYS].equals(meta[KEYS]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10)
              and np.isfinite(p.prediction).all(), 'Feature OOF alignment failed')
    return m


def run_feature_cv(prepared, output, *, features, model_config, train_config):
    import keras
    prepared, output = Path(prepared), Path(output)
    arrays, meta, m = c.load_combined(prepared)
    signature = json.loads(json.dumps(dict(prepared_manifest_sha256=c.sha(prepared/'preparation_manifest.json'),
        feature_config=asdict(features), model_config=asdict(model_config), train_config=asdict(train_config),
        implementation_sha256=c.sha(Path(__file__)), base_implementation_sha256=c.sha(Path(c.__file__)),
        keras_version=keras.__version__, backend=keras.backend.backend(), numpy_version=np.__version__,
        sklearn_version=sklearn.__version__)))
    if output.exists():
        # The legacy module used exactly the same training code. Only the
        # comparison validator and this explicit compatibility path changed.
        existing = c.read_json(output/'experiment_manifest.json')
        expected_signature = dict(signature)
        if (existing.get('implementation_sha256') == LEGACY_FEATURE_IMPLEMENTATION_SHA256
                and tuple(model_config.graph_units) == (16, 16)):
            expected_signature['implementation_sha256'] = LEGACY_FEATURE_IMPLEMENTATION_SHA256
        verify_run(output, meta, expected_signature)
        print('Verified existing run:', output, flush=True)
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.feature_', dir=output.parent))
    y = arrays['y_quality_gap'][:,0]
    folds = meta.validation_fold.to_numpy()
    oof = np.full(len(meta), np.nan)
    diagnostic, fold_metrics, fold_routes = [], [], []
    try:
        for f in sorted(set(folds)):
            tr, va = np.flatnonzero(folds!=f), np.flatnonzero(folds==f)
            print(f'Fold {f} | {features} | train={len(tr)} val={len(va)}', flush=True)
            pred, tp, model, pre, info = train_fold(arrays, meta, tr, va, m['feature_columns'], features, model_config, train_config)
            c.require(not np.isfinite(oof[va]).any() and len(pred)==len(va), 'Duplicate or missing OOF')
            oof[va] = pred
            d = stage/f'fold_{f}'; d.mkdir()
            model.save(d/'model.keras'); joblib.dump(pre,d/'feature_preprocessor.joblib')
            c.write_json(d/'training_history.json',info)
            for domain in ('combined','travel','mortgage'):
                a = np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy()
                b = np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
                train_mae = float(np.mean(np.abs(y[tr][a]-tp[a])))
                val_mae = float(np.mean(np.abs(y[va][b]-pred[b])))
                diagnostic.append(dict(fold=int(f),domain=domain,parameters=info['parameters'],best_epoch=info['best_epochs'],
                    outer_train_mae=train_mae,outer_val_mae=val_mae,outer_mae_gap=val_mae-train_mae,
                    inner_val_loss_growth=info['inner_history']['val_loss'][-1]-min(info['inner_history']['val_loss']),
                    trigger_pca_variance=info['outer_pca_variance'].get('trigger',np.nan),
                    history_pca_variance=info['outer_pca_variance'].get('history',np.nan)))
                fold_metrics.append(dict(fold=int(f),domain=domain,rows=int(b.sum()),**regression_metrics(y[va][b],pred[b])))
                fold_routes.extend(dict(fold=int(f),domain=domain,rows=int(b.sum()),**c.route_stats(meta.iloc[va[b]],pred[b],t)) for t in FIXED_TOLERANCES)
            print(f'  Epochs={info["best_epochs"]}, OOF MAE={np.mean(np.abs(y[va]-pred)):.4f}',flush=True)
            del model
        c.require(np.isfinite(oof).all(),'Incomplete OOF')
        p = meta[KEYS+['quality_gap']].copy(); p['prediction']=oof
        dm,sr,dr,rr = c.summarize(meta,y,{'mlp_M4_full':oof},FIXED_TOLERANCES)
        tables = dict(oof_predictions=p,domain_metrics=dm,scenario_metrics=sr,domain_routing_metrics=dr,
                      scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_metrics),
                      fold_routing_metrics=pd.DataFrame(fold_routes),overfitting_diagnostics=pd.DataFrame(diagnostic))
        for name, table in tables.items(): table.to_csv(stage/(name+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='feature_cv_repeat2_v1',
            **signature,rows=len(meta),fold_count=5,artifact_sha256=c.file_hashes(stage),
            limitations=['Development OOF only. No APIs or held-out evaluation.',
                         'PCA is separate for each embedding branch, centered, unwhitened and train-only.',
                         'Scenario weighting applies to model loss, not to PCA or scaling.',
                         'PCA also changes trainable parameter count. Cost and latency are retrospective step estimates.']))
        verify_run(stage,meta,signature)
        c.publish(stage,output)
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    return output


# F8–F11: controlled graph branch widths
GRAPH_WIDTH_EXPERIMENTS = {
    'F8': ((32, 16), 'unweighted'),
    'F9': ((32, 16), 'scenario_balanced'),
    'F10': ((32, 32), 'unweighted'),
    'F11': ((32, 32), 'scenario_balanced'),
}
LEGACY_FEATURE_IMPLEMENTATION_SHA256 = 'fbedcbe95a36befe2b0940722e1db4d3a4ce20c35bf515e7f3f789dd1add8aba'


def require_comparable_model_config(name, run, baseline):
    """Allow only the four declared graph-width interventions."""
    expected = dict(baseline['model_config'])
    if name in GRAPH_WIDTH_EXPERIMENTS:
        widths, weighting = GRAPH_WIDTH_EXPERIMENTS[name]
        expected['graph_units'] = list(widths)
        expected_features = asdict(FeatureConfig(graph_dim=10, graph_log=True,
                                                pca_dim=64, weighting=weighting))
        c.require(run['feature_config'] == expected_features,
                  'Unexpected feature configuration: ' + name)
    c.require(run['model_config'] == expected, 'Incompatible model configuration: ' + name)


def compare_runs(prepared, reference, ablation_report, runs, report_dir):
    """Read verified predictions only. No automatic model or threshold selection."""
    prepared,reference,ablation_report,report_dir=map(Path,(prepared,reference,ablation_report,report_dir))
    arrays,meta,_=c.load_combined(prepared)
    baseline=c.verify_experiment(reference,meta)
    prepared_hash=c.sha(prepared/'preparation_manifest.json')
    c.require(baseline['prepared_manifest_sha256']==prepared_hash and baseline['graph_dim']==9
              and baseline['weighting']=='unweighted' and baseline['variants']==['M4_full'], 'Wrong F0 reference')
    p=pd.read_csv(reference/'oof_predictions.csv')
    oof={'F0':p.mlp_M4_full.to_numpy(float)}
    ab=c.read_json(ablation_report/'experiment_manifest.json')
    c.require(ab['status']=='PASS' and ab['prepared_manifest_sha256']==prepared_hash and
              ab['reference_manifest_sha256']==c.sha(reference/'experiment_manifest.json') and
              all(ab[k]==baseline[k] for k in ('model_config','train_config','graph_dim','weighting')), 'Wrong ablation reference')
    for name in ('oof_predictions.csv','overfitting_diagnostics.csv'):
        c.require(c.sha(ablation_report/name)==ab['artifact_sha256'][name], 'Ablation artifact changed: '+name)
    a=pd.read_csv(ablation_report/'oof_predictions.csv')
    c.require(a[KEYS].equals(meta[KEYS]) and np.allclose(a.quality_gap,meta.quality_gap,rtol=0,atol=1e-10)
              and np.isfinite(a.mlp_M2_trigger_history).all() and np.allclose(a.mlp_M4_full,oof['F0'],rtol=0,atol=1e-10), 'Ablation alignment mismatch')
    oof['M2_reference']=a.mlp_M2_trigger_history.to_numpy(float)
    d=pd.read_csv(ablation_report/'overfitting_diagnostics.csv')
    diag=[d[d.variant.eq(v)].assign(configuration=k) for v,k in [('M4_full','F0'),('M2_trigger_history','M2_reference')]]
    for name,path in runs.items():
        path=Path(path); cfg=verify_run(path,meta)
        c.require(cfg['prepared_manifest_sha256']==prepared_hash and all(cfg[k]==baseline[k] for k in
            ('train_config','keras_version','backend','numpy_version','sklearn_version')), 'Incompatible run: '+name)
        require_comparable_model_config(name, cfg, baseline)
        c.require(cfg['base_implementation_sha256']==c.sha(Path(c.__file__)),
                  'Base implementation changed: '+name)
        oof[name]=pd.read_csv(path/'oof_predictions.csv').prediction.to_numpy(float)
        diag.append(pd.read_csv(path/'overfitting_diagnostics.csv').assign(configuration=name))
    dm,sr,dr,rr=c.summarize(meta,arrays['y_quality_gap'][:,0],oof,FIXED_TOLERANCES)
    report_dir.mkdir(parents=True,exist_ok=True)
    # This report is a regenerable view, not the immutable training artifacts.
    tables=dict(domain_metrics=dm,scenario_metrics=sr,domain_routing_metrics=dr,scenario_routing_metrics=rr,
                model_summary=dm[dm.domain.eq('combined')],routing_summary=dr[dr.domain.eq('combined')],
                overfitting_diagnostics=pd.concat(diag,ignore_index=True))
    for name,table in tables.items(): table.to_csv(report_dir/(name+'.csv'),index=False)
    # A threshold sweep is descriptive only. Eligibility is kept fixed at true gap <= 0.05,
    # unlike the two fixed-tolerance experiments in the historical report.
    sweep=[]
    for name,pred in oof.items():
        for domain,idx in c._subsets(meta):
            sub=meta.iloc[idx]; gap=sub.quality_gap.to_numpy(float)
            for threshold in np.round(np.arange(-.15,.151,.01),2):
                off=pred[idx]<=threshold
                q=np.where(off,sub.slm_judge_quality_score,sub.llm_judge_quality_score)
                critical=np.where(off,sub.slm_critical_error,sub.llm_critical_error)
                regret=np.maximum(sub.slm_judge_quality_score,sub.llm_judge_quality_score)-q
                cost=np.where(off,sub.slm_cost_usd,sub.llm_cost_usd)
                latency=np.where(off,sub.slm_latency_ms,sub.llm_latency_ms)
                by_scenario=pd.DataFrame(dict(scenario=sub.scenario_id.to_numpy(),off=off,q=q,critical=critical,regret=regret)).groupby('scenario').mean()
                sweep.append(dict(model=name,domain=domain,predicted_threshold=float(threshold),true_tolerance=.05,
                    offload_ratio=float(off.mean()),selected_quality=float(q.mean()),regret_vs_best=float(regret.mean()),
                    selected_critical_error_rate=float(critical.mean()),excess_gap_offload_rate=float((off&(gap>.05+1e-12)).sum()/off.sum()) if off.any() else np.nan,
                    mean_selected_latency_ms=float(latency.mean()),sum_selected_cost_usd=float(cost.sum()),
                    scenario_macro_offload_ratio=float(by_scenario.off.mean()),scenario_macro_selected_quality=float(by_scenario.q.mean()),
                    scenario_macro_regret_vs_best=float(by_scenario.regret.mean()),scenario_macro_selected_critical_error_rate=float(by_scenario.critical.mean())))
    pd.DataFrame(sweep).to_csv(report_dir/'threshold_sweep.csv',index=False)
    return tables
