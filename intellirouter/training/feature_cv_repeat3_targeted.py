"""Stage 28: F20 weighted F16 and F21 semantic-only control on frozen R3.
Stage 27 remains immutable. No model APIs or held-out data.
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
from . import feature_cv_repeat3 as f27
from . import combined_cv_repeat2 as c
from . import ablation_cv_repeat2 as a
from . import branch_ablation_repeat3 as r3

OUT = Path('results/training/stage28_targeted_medium_seed42_repeat3_v1')
FIG = Path('results/training_figures/stage28_targeted_medium_seed42_repeat3_v1')
KEYS = r3.KEYS
TOLERANCES = r3.TOLERANCES
PARENTS = (*f27.PARENTS, 'F14','F16','F18','F19')
EFFECTS = [('F16','F20','scenario_weighting'),('F21','F14','add_graph_to_semantics'),
           ('F20','F14','add_history_to_trigger_graph'),('F19','F20','add_trigger_to_graph')]

@dataclass(frozen=True)
class SemanticConfig:
    parent: str = 'M2_trigger_history'
    pca_dim: int = 64
    graph_log: bool = False
    weighting: str = 'scenario_balanced'

    @property
    def branches(self):
        return ('trigger','history')

CONFIGS = {'F20': f27.FeatureConfig('M3_trigger_graph_G10',True,64,'scenario_balanced'),
           'F21': SemanticConfig()}

class SemanticPreprocessor:
    """F21 never reads graph arrays, including during fitting."""
    def __init__(self,config):
        self.config=config
        self.feature_names=()
        self.constant_mask_=np.array([],dtype=bool)

    def fit(self,arrays,idx,columns,seed):
        idx=np.asarray(idx,dtype=int)
        c.require(idx.ndim==1 and len(idx)>0 and len(np.unique(idx))==len(idx) and idx.min()>=0 and idx.max()<len(arrays['X_trigger']), 'Invalid fit indices')
        self.fit_indices_=idx.copy()
        self.pca_={}
        for b in self.config.branches:
            x=arrays['X_'+b][idx]
            c.require(self.config.pca_dim<=min(x.shape),'Insufficient rows for PCA')
            self.pca_[b]=PCA(n_components=self.config.pca_dim,svd_solver='randomized',random_state=seed,whiten=False).fit(x)
        return self

    def transform(self,arrays,idx,columns):
        idx=np.asarray(idx,dtype=int)
        out={b:p.transform(arrays['X_'+b][idx]).astype(np.float32,copy=False) for b,p in self.pca_.items()}
        c.require(all(np.isfinite(x).all() for x in out.values()),'Nonfinite transformed features')
        return out

    def variance_summary(self):
        return {b:float(p.explained_variance_ratio_.sum()) for b,p in self.pca_.items()}


def make_inputs(arrays,tr,va,columns,features,seed):
    if 'graph' in features.branches:
        return f27.make_inputs(arrays,tr,va,columns,features,seed)
    c.require(not np.intersect1d(tr,va).size,'Preprocessing fit/apply overlap')
    pre=SemanticPreprocessor(features).fit(arrays,tr,columns,seed)
    return pre.transform(arrays,tr,columns),pre.transform(arrays,va,columns),pre


def build_model(features,mc):
    # Stage 27 PCA builder already accepts arbitrary branch tuples.
    return f27.build_model(features,mc)

def train_fold(arrays,meta,tr,va,columns,features,mc,cfg):
    if 'graph' in features.branches:
        return f27.train_fold(arrays,meta,tr,va,columns,features,mc,cfg)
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
    root=Path(root); _,meta,_,_=data
    p,diag,oldbase=f27.reference(root,data,mc,cfg)
    path=root/f27.OUT/'report'; m=c.read_json(path/'experiment_manifest.json')
    c.require(m['status']=='PASS' and m['schema_version']=='feature_cv_repeat3_report_v1' and m['rows']==len(meta) and m['fold_count']==5 and all(m.get(k)==v for k,v in oldbase.items()) and c.file_hashes(path)==m['artifact_sha256'],'Stage 27 report mismatch')
    q=pd.read_csv(path/'oof_predictions.csv')
    c.require(q[KEYS[:-1]].equals(meta[KEYS[:-1]]) and np.allclose(q.quality_gap,meta.quality_gap,rtol=0,atol=1e-10),'Stage 27 OOF mismatch')
    for name in (*f27.PARENTS,'mean'):
        k='mlp_'+name if name!='mean' else name
        c.require(np.allclose(p[k],q[name],rtol=0,atol=1e-10),'Stage 26/27 prediction mismatch: '+name)
    hashes={}
    for name in ('F14','F16','F18','F19'):
        d=root/f27.OUT/name
        pred=f27.verify_config(d,meta,f27.config_signature(oldbase,name))
        hashes[name]=c.sha(d/'experiment_manifest.json')
        c.require(hashes[name]==m['configuration_manifests'][name] and np.allclose(pred.mlp,q[name],rtol=0,atol=1e-10),'Stage 27 config mismatch: '+name)
    sig=dict(stage27_manifest_sha256=c.sha(path/'experiment_manifest.json'),stage27_signature=oldbase,
             reference_configuration_manifests=hashes,implementation_sha256=c.sha(Path(__file__)))
    return q,pd.read_csv(path/'overfitting_diagnostics.csv'),sig

def config_signature(base,name):
    return json.loads(json.dumps(dict(**base,configuration=name,features=asdict(CONFIGS[name]),branches=list(CONFIGS[name].branches),graph_dim=10 if 'graph' in CONFIGS[name].branches else 0)))


def verify_config(path,meta,sig):
    path=Path(path); m=c.read_json(path/'experiment_manifest.json')
    c.require(m['status']=='PASS' and m['schema_version']=='feature_cv_repeat3_targeted_v1' and m['rows']==len(meta) and all(m.get(k)==v for k,v in sig.items()) and c.file_hashes(path)==m['artifact_sha256'],'Feature run mismatch: '+str(path))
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
    stage=Path(tempfile.mkdtemp(prefix='.f28_',dir=output))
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
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='feature_cv_repeat3_targeted_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage)))
        verify_config(stage,meta,sig); c.publish(stage,target)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return target


def create_report(root,data,names,ref,output=None):
    root=Path(root); arrays,meta,_,_=data; p,old_diag,base=ref
    names=tuple(k for k in CONFIGS if k in names)
    c.require(bool(names),'No experiments selected')
    output=Path(output) if output is not None else root/OUT
    report=output/('report' if set(names)==set(CONFIGS) else 'report_'+'_'.join(names))
    predictions={k:p[k].to_numpy(float) for k in PARENTS}; predictions['mean']=p['mean'].to_numpy(float)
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
        f=CONFIGS.get(name) or f27.CONFIGS.get(name); branches=f.branches if f else a.BRANCHES[r3.CONFIGS[name][0]]
        arch.append(dict(model=name,parent=f.parent if f else name,trigger_dim=(f.pca_dim or 384) if f and 'trigger' in branches else (384 if 'trigger' in branches else 0),history_dim=(f.pca_dim or 384) if f and 'history' in branches else (384 if 'history' in branches else 0),graph_dim=10 if 'graph' in branches else 0,graph_log=f.graph_log if f else False,weighting=f.weighting if f else 'unweighted',parameters=int(diag.loc[diag.configuration.eq(name),'parameters'].iloc[0])))
    oof=meta[KEYS].copy()
    for name,pred in predictions.items(): oof[name]=pred
    tables=dict(oof_predictions=oof,model_summary=dm.query("domain=='combined'"),domain_metrics=dm,scenario_metrics=sr,routing_summary=dr.query("domain=='combined'"),domain_routing_metrics=dr,scenario_routing_metrics=rr,fold_metrics=pd.DataFrame(fold_rows),fold_routing_metrics=pd.DataFrame(fold_routes),overfitting_diagnostics=diag,feature_effects=pd.DataFrame(effects),architecture_summary=pd.DataFrame(arch),threshold_sweep=f27.threshold_sweep(meta,predictions))
    stage=Path(tempfile.mkdtemp(prefix='.f28_report_',dir=output))
    try:
        for name,df in tables.items(): df.to_csv(stage/(name+'.csv'),index=False)
        c.write_json(stage/'experiment_manifest.json',dict(status='PASS',schema_version='feature_cv_repeat3_targeted_report_v1',rows=len(meta),fold_count=5,**sig,artifact_sha256=c.file_hashes(stage),limitations=['Development OOF only; one seed; no final threshold calibration or held-out evaluation.','F21 omits graph inputs entirely. Branch comparisons also change parameter count. Scenario weighting affects training and inner validation loss only; graph/PCA fitting and reported metrics remain unweighted.','Threshold sweep is descriptive with true tolerance 0.05; cost/latency are recorded step estimates, not workflow measurements.']))
        c.publish(stage,report)
    finally: shutil.rmtree(stage,ignore_errors=True)
    return report
