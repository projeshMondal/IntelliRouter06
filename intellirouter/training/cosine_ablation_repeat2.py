"""Controlled G10/G11 branch ablation, frozen expanded development data only."""
from dataclasses import asdict
from pathlib import Path
import json
import shutil
import tempfile
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from . import combined_cv_repeat2 as c
from . import ablation_cv_repeat2 as a

VARIANTS = ('M3_trigger_graph', 'M4_full', 'M5_graph_only')
SIM_NAME = 'trigger_history_cosine_similarity'
TOLERANCES = (0., .05)


def cosine_feature(trigger, history, history_count):
    """Signed cosine in original shared embedding space; undefined -> 0.
    Existing history_event_count distinguishes genuinely empty history.
    Return validity separately for audit, not as a model feature.
    """
    t, h = np.asarray(trigger, dtype=np.float64), np.asarray(history, dtype=np.float64)
    count = np.asarray(history_count).reshape(-1)
    c.require(t.ndim == 2 and t.shape == h.shape and t.shape[0] == len(count), 'Cosine input alignment')
    c.require(np.isfinite(t).all() and np.isfinite(h).all() and np.isfinite(count).all(), 'Nonfinite cosine inputs')
    tn, hn = np.linalg.norm(t, axis=1), np.linalg.norm(h, axis=1)
    valid = (tn > 1e-12) & (hn > 1e-12) & (count > 0)
    s = np.zeros(len(t), dtype=np.float64)
    s[valid] = np.einsum('ij,ij->i', t[valid], h[valid]) / (tn[valid]*hn[valid])
    return np.clip(s, -1., 1.).astype(np.float32), valid


def augment(arrays, columns):
    c.require(tuple(columns) == tuple(c.GRAPH_COLUMNS), 'Graph schema changed')
    g = c.validate_graph(arrays['X_graph'])
    count = g[:, list(columns).index('history_event_count')]
    sim, valid = cosine_feature(arrays['X_trigger'], arrays['X_history'], count)
    return np.column_stack((g, sim)).astype(np.float32), valid


def feature_audit(arrays, meta, columns):
    g, valid = augment(arrays, columns)
    table = meta[['sample_index','domain','scenario_id','quality_gap','slm_critical_error']].copy()
    table['history_event_count'] = g[:, list(columns).index('history_event_count')]
    table[SIM_NAME] = g[:, -1]
    table['cosine_defined'] = valid
    summaries, correlations, bins = [], [], []
    for domain, ix in c._subsets(meta):
        sub = table.iloc[ix]; defined = sub[sub.cosine_defined].copy(); x = defined[SIM_NAME]
        summaries.append(dict(domain=domain, rows=len(sub), defined=len(defined), empty_history=int(sub.history_event_count.eq(0).sum()), undefined_nonempty=int((~sub.cosine_defined & sub.history_event_count.gt(0)).sum()), mean=x.mean(), median=x.median(), std=x.std(), min=x.min(), max=x.max(), unique=x.nunique(), zero_fraction=float(sub[SIM_NAME].eq(0).mean())))
        if len(defined) > 1:
            z = pd.DataFrame(g[defined.index, :], columns=[*columns, SIM_NAME], index=defined.index)
            z['quality_gap'] = defined.quality_gap
            z['slm_critical_error'] = defined.slm_critical_error.astype(float)
            for col in [*columns, 'quality_gap','slm_critical_error']:
                correlations.append(dict(domain=domain, feature=col, pearson=z[SIM_NAME].corr(z[col]), spearman=z[SIM_NAME].corr(z[col],method='spearman')))
            defined['similarity_bin'] = pd.cut(x, np.linspace(-1,1,11), include_lowest=True)
            for interval, group in defined.groupby('similarity_bin',observed=True):
                bins.append(dict(domain=domain, similarity_bin=str(interval), rows=len(group), mean_quality_gap=group.quality_gap.mean(), slm_critical_error_rate=group.slm_critical_error.mean()))
    return table, pd.DataFrame(summaries), pd.DataFrame(correlations), pd.DataFrame(bins)


class CosineGraphPreprocessor:
    """Train-only scaler for raw structural features and optionally signed cosine."""
    def __init__(self, graph_dim):
        c.require(graph_dim in (10,11), 'Expected G10 or G11')
        self.graph_dim = graph_dim
        self.feature_names = tuple(c.GRAPH_COLUMNS) + ((SIM_NAME,) if graph_dim == 11 else ())
    def fit(self, graph):
        self.scaler_ = StandardScaler().fit(graph[:, :self.graph_dim])
        self.constant_mask_ = self.scaler_.var_ == 0
        return self
    def transform(self, graph):
        z = self.scaler_.transform(graph[:, :self.graph_dim]); z[:,self.constant_mask_] = 0
        c.require(np.isfinite(z).all(), 'Invalid scaled graph')
        return z.astype(np.float32,copy=False)


def inputs(arrays, graph, branches, tr, va, graph_dim):
    pre = CosineGraphPreprocessor(graph_dim).fit(graph[tr])
    def apply(idx):
        return {b:pre.transform(graph[idx]) if b == 'graph' else arrays['X_'+b][idx] for b in branches}
    return apply(tr), apply(va), pre


def build_model(branches, config, graph_dim):
    # Same layer ordering, names, activations and optimizer as combined_cv_repeat2.
    import keras
    from keras import layers
    ins, outs = {}, []
    for b in branches:
        ins[b] = keras.Input(shape=(graph_dim if b == 'graph' else 384,),name=b)
        x = ins[b]
        for i,n in enumerate(config.graph_units if b == 'graph' else config.embedding_units):
            x = layers.Dense(n,activation='relu',name=f'{b}_dense_{i}')(x)
        outs.append(x)
    x = outs[0] if len(outs)==1 else layers.Concatenate(name='fusion')(outs)
    for i,n in enumerate(config.shared_units):
        x = layers.Dense(n,activation='relu',name=f'shared_dense_{i}')(x)
        if i==0 and config.dropout: x = layers.Dropout(config.dropout,name='shared_dropout')(x)
    y = layers.Dense(1,activation='tanh',name='quality_gap')(x)
    model = keras.Model(inputs=ins,outputs=y,name='IntelliRouterMLP')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=config.learning_rate,weight_decay=config.weight_decay),loss=config.loss,metrics=[keras.metrics.MeanAbsoluteError(name='mae'),keras.metrics.RootMeanSquaredError(name='rmse')])
    return model


def train_fold(arrays, graph, meta, tr, va, branches, dim, mc, cfg):
    import keras
    it,iv = c.inner_indices(meta,tr,va,cfg); y=arrays['y_quality_gap']
    x,z,_ = inputs(arrays,graph,branches,it,iv,dim)
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(branches,mc,dim)
    h=model.fit(x,y[it],validation_data=(z,y[iv]),epochs=cfg.max_epochs,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,restore_best_weights=False),keras.callbacks.TerminateOnNaN()])
    c.require(np.isfinite(h.history['val_loss']).all() and np.isfinite(h.history['loss']).all(), 'Invalid inner losses')
    best=int(np.argmin(h.history['val_loss']))+1
    hist={k:list(map(float,v)) for k,v in h.history.items()}; del model,h
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(branches,mc,dim)
    x,z,pre=inputs(arrays,graph,branches,tr,va,dim)
    refit=model.fit(x,y[tr],epochs=best,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.TerminateOnNaN()])
    c.require(len(refit.history['loss'])==best and np.isfinite(refit.history['loss']).all(), 'Invalid refit')
    tp=model.predict(x,verbose=0).reshape(-1); vp=model.predict(z,verbose=0).reshape(-1)
    c.require(np.isfinite(tp).all() and np.isfinite(vp).all(), 'Invalid prediction')
    info=dict(best_epochs=best,parameters=model.count_params(),inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),graph_features=list(pre.feature_names),graph_constant_mask=pre.constant_mask_.tolist(),inner_history=hist,refit_history={k:list(map(float,v)) for k,v in refit.history.items()})
    return tp,vp,model,pre,info


def run_ablation(prepared, old_report, old_reference, old_run, output, *, model_config, train_config):
    import keras
    prepared,old_report,old_reference,old_run,output=map(Path,(prepared,old_report,old_reference,old_run,output))
    arrays,meta,pm=c.load_combined(prepared)
    ref=a.validate_reference(prepared,old_reference,meta,model_config,train_config)
    old=c.verify_experiment(old_run,meta)
    c.require(all(ref[k]==old[k] for k in a.SIGNATURE_KEYS) and old['variants']==list(a.NEW_VARIANTS),'Old run mismatch')
    report=c.read_json(old_report/'experiment_manifest.json')
    c.require(report['status']=='PASS' and report['reference_manifest_sha256']==c.sha(old_reference/'experiment_manifest.json') and report['ablation_manifest_sha256']==c.sha(old_run/'experiment_manifest.json') and report['prepared_manifest_sha256']==ref['prepared_manifest_sha256'] and c.file_hashes(old_report)==report['artifact_sha256'],'Historical report mismatch')
    prior=a.merge_predictions(old_reference,old_run,meta)
    p=pd.read_csv(old_report/'oof_predictions.csv')
    c.require(p[a.KEYS].equals(prior[a.KEYS]) and np.allclose(p.drop(columns=a.KEYS),prior.drop(columns=a.KEYS),rtol=0,atol=1e-10),'Historical predictions differ')
    signature=json.loads(json.dumps(dict(prepared_manifest_sha256=ref['prepared_manifest_sha256'],reference_manifest_sha256=c.sha(old_report/'experiment_manifest.json'),implementation_sha256=c.sha(Path(__file__)),base_implementation_sha256=c.sha(Path(c.__file__)),model_config=asdict(model_config),train_config=asdict(train_config),keras_version=keras.__version__,backend=keras.backend.backend(),numpy_version=np.__version__,sklearn_version=sklearn.__version__,graph_dims=[10,11],weighting='unweighted',ridge_alpha=1.,tolerances=TOLERANCES)))
    if output.exists():
        m=c.read_json(output/'experiment_manifest.json')
        c.require(m['status']=='PASS' and all(m.get(k)==v for k,v in signature.items()) and c.file_hashes(output)==m['artifact_sha256'],'Existing output differs; choose new folder')
        print('Verified existing run:',output); return output
    graph,valid=augment(arrays,pm['feature_columns']); y=arrays['y_quality_gap'][:,0]
    predictions={k:prior[k].to_numpy(float) for k in ['mean','ridge_M1_trigger','mlp_M1_trigger','ridge_M2_trigger_history','mlp_M2_trigger_history']}
    for v in VARIANTS:
        for kind in ('ridge','mlp'):
            predictions[f'{kind}_{v}_G9']=prior[f'{kind}_{v}'].to_numpy(float)
            for dim in (10,11): predictions[f'{kind}_{v}_G{dim}']=np.full(len(meta),np.nan)
    diag=pd.read_csv(old_report/'overfitting_diagnostics.csv')
    diag['configuration']=diag.variant.map(lambda v:v+'_G9' if v in VARIANTS else v)
    diagnostic=[]; fold_rows=[]; fold_routes=[]
    output.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.cosine_ablation_',dir=output.parent))
    try:
        for dim in (10,11):
            for v in VARIANTS:
                branches=a.BRANCHES[v]; name=f'{v}_G{dim}'
                for fold in sorted(meta.validation_fold.unique()):
                    tr=np.flatnonzero(meta.validation_fold.to_numpy()!=fold); va=np.flatnonzero(meta.validation_fold.to_numpy()==fold)
                    print(f'{name} | fold {fold} | train={len(tr)} val={len(va)}',flush=True)
                    x,z,_=inputs(arrays,graph,branches,tr,va,dim)
                    ridge=Ridge(alpha=1.).fit(np.concatenate([x[b] for b in branches],axis=1),y[tr])
                    predictions['ridge_'+name][va]=np.clip(ridge.predict(np.concatenate([z[b] for b in branches],axis=1)),-1,1)
                    tp,vp,model,pre,info=train_fold(arrays,graph,meta,tr,va,branches,dim,model_config,train_config)
                    a.validate_history(info,meta,fold,train_config)
                    predictions['mlp_'+name][va]=vp
                    dest=stage/name/f'fold_{fold}'; dest.mkdir(parents=True)
                    joblib.dump(ridge,dest/'ridge.joblib'); joblib.dump(pre,dest/'graph_preprocessor.joblib'); model.save(dest/'model.keras'); c.write_json(dest/'training_history.json',info)
                    for domain in ('combined','travel','mortgage'):
                        tm=np.ones(len(tr),bool) if domain=='combined' else meta.iloc[tr].domain.eq(domain).to_numpy()
                        vm=np.ones(len(va),bool) if domain=='combined' else meta.iloc[va].domain.eq(domain).to_numpy()
                        tmae=float(np.abs(y[tr][tm]-tp[tm]).mean()); vmae=float(np.abs(y[va][vm]-vp[vm]).mean())
                        diagnostic.append(dict(configuration=name,variant=v,fold=int(fold),domain=domain,parameters=info['parameters'],best_epoch=info['best_epochs'],outer_train_mae=tmae,outer_val_mae=vmae,outer_mae_gap=vmae-tmae,inner_val_loss_growth=info['inner_history']['val_loss'][-1]-min(info['inner_history']['val_loss'])))
                    del model
        c.require(all(np.isfinite(v).all() for v in predictions.values()),'Incomplete OOF predictions')
        dm,sr,dr,rr=c.summarize(meta,y,predictions,TOLERANCES)
        for fold in sorted(meta.validation_fold.unique()):
            for domain,ix in c._subsets(meta):
                ix=ix[meta.validation_fold.to_numpy()[ix]==fold]
                for name,pred in predictions.items():
                    fold_rows.append(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.regression_metrics(y[ix],pred[ix])))
                    fold_routes.extend(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.route_stats(meta.iloc[ix],pred[ix],t)) for t in TOLERANCES)
        oof=meta[a.KEYS].copy()
        for name,pred in predictions.items(): oof[name]=pred
        audit,stats,corr,bins=feature_audit(arrays,meta,pm['feature_columns'])
        tables=dict(oof_predictions=oof,model_summary=dm.query("domain == 'combined'"),domain_metrics=dm,scenario_metrics=sr,routing_summary=dr.query("domain == 'combined'"),domain_routing_metrics=dr,scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_rows),fold_routing_metrics=pd.DataFrame(fold_routes),overfitting_diagnostics=pd.concat([diag,pd.DataFrame(diagnostic)],ignore_index=True),cosine_samples=audit,cosine_distribution=stats,cosine_correlations=corr,cosine_bins=bins)
        # Paired effects, positive MAE improvement means G11 is better.
        effects=[]
        for domain in ('combined','travel','mortgage'):
            d=dm[dm.domain.eq(domain)].set_index('model')
            for v in VARIANTS:
                for kind in ('ridge','mlp'):
                    for before,after in ((9,10),(10,11)):
                        b=d.loc[f'{kind}_{v}_G{before}']; q=d.loc[f'{kind}_{v}_G{after}']
                        effects.append(dict(domain=domain,variant=v,model_type=kind,comparison=f'G{before}->G{after}',mae_improvement=b.mae-q.mae,scenario_macro_mae_improvement=b.scenario_macro_mae-q.scenario_macro_mae,r2_change=q.r2-b.r2))
        tables['feature_effects']=pd.DataFrame(effects)
        # Compare at approximately matched offload using fixed descriptive sweep.
        sweep=[]
        for name,pred in predictions.items():
            for domain,ix in c._subsets(meta):
                for t in np.round(np.arange(-.15,.151,.01),2):
                    sub=meta.iloc[ix]; off=pred[ix]<=t
                    q=np.where(off,sub.slm_judge_quality_score,sub.llm_judge_quality_score)
                    critical=np.where(off,sub.slm_critical_error,sub.llm_critical_error)
                    eligible=sub.quality_gap.to_numpy(float)<=.05+1e-12
                    macro=pd.DataFrame(dict(scenario=sub.scenario_id.to_numpy(),quality=q,critical=critical)).groupby('scenario').mean()
                    stats=c.route_stats(sub,pred[ix],float(t))
                    stats.pop('tolerance'); stats['agreement']=float((off==eligible).mean())
                    stats['excess_gap_offload_rate']=float((off & ~eligible).sum()/off.sum()) if off.any() else np.nan
                    sweep.append(dict(model=name,domain=domain,predicted_threshold=float(t),true_tolerance=.05,scenario_macro_selected_quality=float(macro.quality.mean()),scenario_macro_selected_critical_error_rate=float(macro.critical.mean()),**stats))
        tables['threshold_sweep']=pd.DataFrame(sweep)
        for name,table in tables.items(): table.to_csv(stage/(name+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='cosine_ablation_repeat2_v1',**signature,rows=len(meta),fold_count=5,artifact_sha256=c.file_hashes(stage),limitations=['M1/M2 and G9 reused; G10/G11 trained on identical frozen development folds.','G11 M3/M5 access semantics indirectly via cosine; not pure graph/history ablations.','Undefined cosine encoded as zero; history_event_count retained; audit reports undefined nonempty cases.','Single seed; no held-out testing; retrospective per-step metrics.']))
        c.publish(stage,output)
    finally:
        shutil.rmtree(stage,ignore_errors=True)
    return output
