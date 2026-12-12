"""Stage 27: G10 selective feature experiments on immutable R3 data.
No inference APIs. All fitting is restricted to the current training partition.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import json
import shutil
import tempfile
import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from . import combined_cv_repeat2 as c
from . import ablation_cv_repeat2 as a
from . import branch_ablation_repeat3 as r3

OUT = Path('results/training/stage27_features_medium_g10_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage27_features_medium_g10_seed42_repeat3_v1')
KEYS = r3.KEYS
TOLERANCES = r3.TOLERANCES

@dataclass(frozen=True)
class FeatureConfig:
    parent: str
    graph_log: bool = False
    pca_dim: int | None = None
    weighting: str = 'unweighted'

    def __post_init__(self):
        c.require(self.parent in ('M3_trigger_graph_G10','M4_full_G10','M5_graph_only_G10'), 'Invalid parent')
        c.require(self.pca_dim in (None,64) and (self.pca_dim is None or self.parent!='M5_graph_only_G10'), 'Invalid PCA')
        c.require(self.weighting in ('unweighted','scenario_balanced'), 'Invalid weighting')

    @property
    def branches(self):
        return a.BRANCHES[r3.CONFIGS[self.parent][0]]

CONFIGS = {
    'F12': FeatureConfig('M4_full_G10',True),
    'F13': FeatureConfig('M4_full_G10',True,64),
    'F14': FeatureConfig('M4_full_G10',True,64,'scenario_balanced'),
    'F15': FeatureConfig('M3_trigger_graph_G10',True),
    'F16': FeatureConfig('M3_trigger_graph_G10',True,64),
    'F17': FeatureConfig('M5_graph_only_G10',True),
    'F18': FeatureConfig('M5_graph_only_G10',False,None,'scenario_balanced'),
    'F19': FeatureConfig('M5_graph_only_G10',True,None,'scenario_balanced'),
}
PARENTS = ('M3_trigger_graph_G10','M4_full_G10','M5_graph_only_G10','M2_trigger_history')
# Comparisons isolate each incremental modification when both endpoints are run.
EFFECTS = [('M4_full_G10','F12','graph_log'),('F12','F13','pca64'),('F13','F14','scenario_weighting'),
           ('M3_trigger_graph_G10','F15','graph_log'),('F15','F16','pca64'),
           ('M5_graph_only_G10','F17','graph_log'),('M5_graph_only_G10','F18','scenario_weighting'),
           ('F17','F19','scenario_weighting'),('F18','F19','graph_log')]

class FeaturePreprocessor:
    def __init__(self, config):
        self.config = config
        self.feature_names = c.graph_features(10)

    def graph_input(self, x, columns):
        c.require(tuple(columns)==tuple(c.GRAPH_COLUMNS), 'Unexpected graph order')
        g=c.validate_graph(x).astype(np.float32)
        return np.log1p(g) if self.config.graph_log else g

    def fit(self, arrays, idx, columns, seed):
        idx=np.asarray(idx,dtype=int)
        c.require(idx.ndim==1 and len(idx)>0 and len(np.unique(idx))==len(idx) and idx.min()>=0 and idx.max()<len(arrays['X_graph']), 'Invalid fit indices')
        self.fit_indices_=idx.copy()
        self.graph_scaler_=StandardScaler().fit(self.graph_input(arrays['X_graph'][idx],columns))
        self.constant_mask_=self.graph_scaler_.var_==0
        self.pca_={}
        for b in self.config.branches:
            if b=='graph' or self.config.pca_dim is None: continue
            x=arrays['X_'+b][idx]
            c.require(self.config.pca_dim<=min(x.shape),'Insufficient rows for PCA')
            self.pca_[b]=PCA(n_components=self.config.pca_dim,svd_solver='randomized',random_state=seed,whiten=False).fit(x)
        return self

    def transform(self, arrays, idx, columns):
        idx=np.asarray(idx,dtype=int); out={}
        for b in self.config.branches:
            if b=='graph':
                x=self.graph_scaler_.transform(self.graph_input(arrays['X_graph'][idx],columns))
                x[:,self.constant_mask_]=0
            else:
                x=arrays['X_'+b][idx]
                if b in self.pca_: x=self.pca_[b].transform(x)
            out[b]=x.astype(np.float32,copy=False)
        c.require(all(np.isfinite(x).all() for x in out.values()),'Nonfinite transformed features')
        return out

    def variance_summary(self):
        return {b:float(p.explained_variance_ratio_.sum()) for b,p in self.pca_.items()}


def make_inputs(arrays, tr, va, columns, features, seed):
    c.require(not np.intersect1d(tr,va).size,'Preprocessing fit/apply overlap')
    pre=FeaturePreprocessor(features).fit(arrays,tr,columns,seed)
    return pre.transform(arrays,tr,columns),pre.transform(arrays,va,columns),pre


def build_model(features, mc):
    if features.pca_dim is None:
        with a.graph_only_variant():
            return c.build_model(features.branches,mc,10)
    import keras
    from keras import layers
    inputs={}; outputs=[]
    for b in features.branches:
        inputs[b]=keras.Input(shape=(10 if b=='graph' else features.pca_dim,),name=b)
        x=inputs[b]
        for i,n in enumerate(mc.graph_units if b=='graph' else mc.embedding_units):
            x=layers.Dense(n,activation='relu',name=f'{b}_dense_{i}')(x)
        outputs.append(x)
    x=outputs[0] if len(outputs)==1 else layers.Concatenate(name='fusion')(outputs)
    for i,n in enumerate(mc.shared_units):
        x=layers.Dense(n,activation='relu',name=f'shared_dense_{i}')(x)
        if i==0 and mc.dropout: x=layers.Dropout(mc.dropout,name='shared_dropout')(x)
    y=layers.Dense(1,activation='tanh',name='quality_gap')(x)
    model=keras.Model(inputs=inputs,outputs=y,name='IntelliRouterMLP')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=mc.learning_rate,weight_decay=mc.weight_decay),loss=mc.loss,
                  metrics=[keras.metrics.MeanAbsoluteError(name='mae'),keras.metrics.RootMeanSquaredError(name='rmse')])
    return model


def train_fold(arrays,meta,tr,va,columns,features,mc,cfg):
    import keras
    it,iv=c.inner_indices(meta,tr,va,cfg); y=arrays['y_quality_gap']
    w,vw=(c.subset_weights(meta,i,features.weighting) for i in (it,iv))
    x,z,ip=make_inputs(arrays,it,iv,columns,features,cfg.seed)
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(features,mc)
    h=model.fit(x,y[it],sample_weight=w,validation_data=(z,y[iv]) if vw is None else (z,y[iv],vw),
                epochs=cfg.max_epochs,batch_size=cfg.batch_size,verbose=cfg.verbose,
                callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',patience=cfg.patience,restore_best_weights=False),keras.callbacks.TerminateOnNaN()])
    hist={k:list(map(float,v)) for k,v in h.history.items()}
    c.require(len(hist['val_loss'])>0 and all(np.isfinite(hist[k]).all() for k in ('loss','val_loss')),'Invalid inner history')
    best=int(np.argmin(hist['val_loss']))+1; del model,h
    x,z,pre=make_inputs(arrays,tr,va,columns,features,cfg.seed)
    keras.backend.clear_session(); keras.utils.set_random_seed(cfg.seed)
    model=build_model(features,mc)
    h=model.fit(x,y[tr],sample_weight=c.subset_weights(meta,tr,features.weighting),epochs=best,batch_size=cfg.batch_size,verbose=cfg.verbose,callbacks=[keras.callbacks.TerminateOnNaN()])
    refit={k:list(map(float,v)) for k,v in h.history.items()}
    c.require(len(refit['loss'])==best and np.isfinite(refit['loss']).all(),'Invalid refit')
    tp=model.predict(x,verbose=0).reshape(-1); vp=model.predict(z,verbose=0).reshape(-1)
    c.require(len(tp)==len(tr) and len(vp)==len(va) and np.isfinite(tp).all() and np.isfinite(vp).all(),'Invalid prediction')
    info=dict(best_epochs=best,parameters=int(model.count_params()),inner_train_indices=it.tolist(),inner_val_indices=iv.tolist(),outer_train_indices=tr.tolist(),outer_val_indices=va.tolist(),graph_features=list(pre.feature_names),graph_constant_mask=pre.constant_mask_.tolist(),inner_pca_variance=ip.variance_summary(),outer_pca_variance=pre.variance_summary(),weighting=features.weighting,inner_history=hist,refit_history=refit)
    a.validate_history(info,meta,int(meta.iloc[va[0]].validation_fold),cfg)
    return tp,vp,model,pre,info


def reference(root,data,mc,cfg):
    root=Path(root); _,meta,_,_=data; sig=r3.signature(root,mc,cfg)
    path=root/r3.OUT/'report'; manifest=c.read_json(path/'experiment_manifest.json')
    c.require(manifest['status']=='PASS' and manifest['schema_version']=='branch_ablation_repeat3_report_v1' and manifest['rows']==len(meta) and all(manifest.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==manifest['artifact_sha256'],'Stage 26 report/configuration/environment mismatch')
    p=pd.read_csv(path/'oof_predictions.csv')
    c.require(p[KEYS[:-1]].equals(meta[KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'Stage 26 OOF alignment')
    for parent in PARENTS:
        parent_path=root/r3.OUT/parent
        q=r3.verify_config(parent_path,meta,sig,parent)
        c.require(c.sha(parent_path/'experiment_manifest.json')==manifest['configuration_manifests'][parent] and np.allclose(q.mlp,p['mlp_'+parent],rtol=0,atol=1e-10),'Parent manifest/prediction mismatch')
    return p, pd.read_csv(path/'overfitting_diagnostics.csv'), dict(stage26_manifest_sha256=c.sha(path/'experiment_manifest.json'),stage26_signature=sig,implementation_sha256=c.sha(Path(__file__)))


def config_signature(base,name):
    return json.loads(json.dumps(dict(**base,configuration=name,features=asdict(CONFIGS[name]),branches=list(CONFIGS[name].branches),graph_dim=10)))


def verify_config(path,meta,sig):
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    c.require(m['status']=='PASS' and m['schema_version']=='feature_cv_repeat3_v1' and m['rows']==len(meta) and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Feature run mismatch: '+str(path))
    p=pd.read_csv(path/'oof_predictions.csv')
    c.require(p[KEYS[:-1]].equals(meta[KEYS[:-1]]) and np.allclose(p.quality_gap,meta.quality_gap,rtol=0,atol=1e-10) and np.isfinite(p.mlp).all(),'Invalid OOF predictions')
    return p


def run_config(root,data,name,mc,cfg,base,output=None):
    import keras
    root=Path(root); arrays,meta,m,_=data; f=CONFIGS[name]; sig=config_signature(base,name)
    output=Path(output) if output is not None else root/OUT; target=output/name
    if target.exists():
        verify_config(target,meta,sig); print('Verified existing:',target); return target
    output.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix='.f27_',dir=output))
    y=arrays['y_quality_gap'][:,0]; folds=meta.validation_fold.to_numpy(); pred=np.full(len(meta),np.nan); diag=[]
    try:
        for fold in sorted(set(folds)):
            tr=np.flatnonzero(folds!=fold); va=np.flatnonzero(folds==fold)
            print(f'{name} | {f.parent} | fold {fold} | train {len(tr)} validation {len(va)}',flush=True)
            tp,vp,model,pre,info=train_fold(arrays,meta,tr,va,m['feature_columns'],f,mc,cfg)
            if fold==0: model.summary()
            c.require(not np.isfinite(pred[va]).any(),'Duplicate OOF'); pred[va]=vp
            diag.extend(r3.diagnostic_rows(meta,y,tr,va,tp,vp,info,name,fold))
            dest=stage/f'fold_{fold}'; dest.mkdir(); model.save(dest/'model.keras'); joblib.dump(pre,dest/'feature_preprocessor.joblib'); c.write_json(dest/'training_history.json',info)
            print(f'  Best epoch: {info["best_epochs"]}; outer MAE: {np.abs(y[va]-vp).mean():.5f}',flush=True)
            del model; keras.backend.clear_session()
        c.require(np.isfinite(pred).all(),'Incomplete OOF')
        oof=meta[KEYS].copy(); oof['mlp']=pred; oof.to_csv(stage/'oof_predictions.csv',index=False)
        pd.DataFrame(diag).to_csv(stage/'overfitting_diagnostics.csv',index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='feature_cv_repeat3_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def threshold_sweep(meta,predictions):
    """Descriptive sweep only: actual acceptable gap fixed at 0.05."""
    rows=[]
    for name,p in predictions.items():
        for domain,ix in c._subsets(meta):
            sub=meta.iloc[ix]; gap=sub.quality_gap.to_numpy(float); eligible=gap<=.05+1e-12
            for t in np.round(np.arange(-.15,.151,.01),2):
                off=p[ix]<=t; stats=c.route_stats(sub,p[ix],float(t)); stats.pop('tolerance')
                stats['agreement']=float((off==eligible).mean())
                stats['excess_gap_offload_rate']=float((off&~eligible).sum()/off.sum()) if off.any() else np.nan
                rows.append(dict(model=name,domain=domain,predicted_threshold=float(t),true_tolerance=.05,**stats))
    return pd.DataFrame(rows)


def create_report(root,data,names,ref,output=None):
    root=Path(root); arrays,meta,_,_=data; p,old_diag,base=ref
    names=tuple(k for k in CONFIGS if k in names)
    c.require(bool(names),'No experiments selected')
    output=Path(output) if output is not None else root/OUT
    report=output/('report' if set(names)==set(CONFIGS) else 'report_'+'_'.join(names))
    predictions={k:p['mlp_'+k].to_numpy(float) for k in PARENTS}; predictions['mean']=p['mean'].to_numpy(float)
    diagnostics=[old_diag[old_diag.configuration.isin(PARENTS)]]; hashes={}; arch=[]
    for name in names:
        path=output/name; q=verify_config(path,meta,config_signature(base,name)); predictions[name]=q.mlp.to_numpy(float)
        hashes[name]=c.sha(path/'experiment_manifest.json'); diagnostics.append(pd.read_csv(path/'overfitting_diagnostics.csv'))
    sig=dict(**base,configurations=list(names),configuration_manifests=hashes)
    if report.exists():
        m=c.read_json(report/'experiment_manifest.json'); c.require(m['status']=='PASS' and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(report)==m['artifact_sha256'],'Existing report mismatch'); return report
    y=arrays['y_quality_gap'][:,0]; dm,sr,dr,rr=c.summarize(meta,y,predictions,TOLERANCES)
    folds=meta.validation_fold.to_numpy(); fold_rows=[]; fold_routes=[]; effects=[]
    for fold in sorted(set(folds)):
        for domain,ix in c._subsets(meta):
            ix=ix[folds[ix]==fold]
            for name,pred in predictions.items():
                fold_rows.append(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.regression_metrics(y[ix],pred[ix])))
                fold_routes.extend(dict(model=name,domain=domain,fold=int(fold),rows=len(ix),**c.route_stats(meta.iloc[ix],pred[ix],t)) for t in TOLERANCES)
    for domain in ('combined','travel','mortgage'):
        d=dm[dm.domain.eq(domain)].set_index('model')
        for before,after,change in EFFECTS:
            if before not in d.index or after not in d.index: continue
            b,q=d.loc[before],d.loc[after]
            effects.append(dict(domain=domain,before=before,after=after,change=change,mae_improvement=b.mae-q.mae,macro_mae_improvement=b.scenario_macro_mae-q.scenario_macro_mae,rmse_improvement=b.rmse-q.rmse,r2_change=q.r2-b.r2))
    diag=pd.concat(diagnostics,ignore_index=True)
    for name in (*PARENTS,*names):
        f=CONFIGS.get(name); branches=f.branches if f else a.BRANCHES[r3.CONFIGS[name][0]]
        arch.append(dict(model=name,parent=f.parent if f else name,trigger_dim=(f.pca_dim or 384) if f and 'trigger' in branches else (384 if 'trigger' in branches else 0),history_dim=(f.pca_dim or 384) if f and 'history' in branches else (384 if 'history' in branches else 0),graph_dim=10 if 'graph' in branches else 0,graph_log=f.graph_log if f else False,weighting=f.weighting if f else 'unweighted',parameters=int(diag.loc[diag.configuration.eq(name),'parameters'].iloc[0])))
    oof=meta[KEYS].copy()
    for name,pred in predictions.items(): oof[name]=pred
    tables=dict(oof_predictions=oof,model_summary=dm.query("domain=='combined'"),domain_metrics=dm,scenario_metrics=sr,routing_summary=dr.query("domain=='combined'"),domain_routing_metrics=dr,scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_rows),fold_routing_metrics=pd.DataFrame(fold_routes),overfitting_diagnostics=diag,feature_effects=pd.DataFrame(effects),architecture_summary=pd.DataFrame(arch),threshold_sweep=threshold_sweep(meta,predictions))
    stage=Path(tempfile.mkdtemp(prefix='.f27_report_',dir=output))
    try:
        for name,df in tables.items(): df.to_csv(stage/(name+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='feature_cv_repeat3_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF only; one seed; no final threshold calibration or held-out evaluation.','PCA changes input dimensionality and parameter count. Scenario weighting affects training and inner validation loss only; graph/PCA fitting and reported metrics remain unweighted.','Threshold sweep is descriptive with true tolerance 0.05; cost/latency are recorded step estimates, not workflow measurements.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
