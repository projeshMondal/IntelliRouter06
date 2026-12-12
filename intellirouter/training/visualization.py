"""Reproducible development-CV figures from saved Stage 16 reports.
No model fitting, scaler fitting, or held-out data access.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

COLORS = {'mean': '#777777', 'ridge': '#D55E00', 'mlp': '#0072B2'}
TRAIN, VALID, REFIT = '#0072B2', '#D55E00', '#009E73'


def _label(name):
    return name.replace('ridge_', 'Ridge ').replace('mlp_', 'MLP ').replace('_', ' ').replace('mean', 'Mean')


def _color(name):
    return COLORS.get(name.split('_')[0], COLORS['mlp'])


def _finish(fig, folder, name, show):
    fig.tight_layout(rect=(0, 0, 1, .96) if fig._suptitle else None)
    for ext in ('png', 'svg'):
        fig.savefig(folder / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    if show:
        plt.show()
    plt.close(fig)


def _load(run):
    run = Path(run)
    config = json.loads((run / 'experiment_manifest.json').read_text(encoding='utf-8'))
    if config['status'] != 'PASS':
        raise ValueError(f'Incomplete experiment: {run}')
    tables = {k: pd.read_csv(run / f'{k}.csv') for k in ('model_summary', 'fold_metrics', 'scenario_metrics', 'oof_predictions', 'routing_summary', 'fold_routing_metrics')}
    oof = tables['oof_predictions']
    models = tables['model_summary'].model.tolist()
    if not oof.sample_index.is_unique or not np.isfinite(oof[['quality_gap'] + models].to_numpy(float)).all():
        raise ValueError('Invalid OOF predictions')
    return config, tables


def plot_experiment(run, output, *, show=True):
    """Export PNG (300 dpi) and SVG figures; never changes training artifacts."""
    run, output = Path(run), Path(output)
    config, t = _load(run)
    output.mkdir(parents=True, exist_ok=True)
    summary, folds, scenarios, oof, routes = (t[k] for k in ('model_summary','fold_metrics','scenario_metrics','oof_predictions','routing_summary'))
    names = summary.model.tolist()
    labels = [_label(m) for m in names]
    colors = [_color(m) for m in names]
    with plt.rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': .18, 'figure.facecolor': 'white', 'svg.fonttype': 'none'}):
        # Inner histories and outer refit curves are separate axes, not one learning curve.
        epochs = []
        for variant in config['variants']:
            fold_ids = sorted(oof.validation_fold.unique())
            fig, ax = plt.subplots(len(fold_ids), 3, figsize=(13, 2.65*len(fold_ids)), squeeze=False)
            refit_fig, refit_ax = plt.subplots(len(fold_ids), 3, figsize=(13, 2.5*len(fold_ids)), squeeze=False)
            for i, fold in enumerate(fold_ids):
                h = json.loads((run / variant / f'fold_{fold}' / 'training_history.json').read_text(encoding='utf-8'))
                best = h['best_epochs']; inner = h['inner_history']; refit = h['refit_history']
                epochs.append({'variant': variant, 'fold': fold, 'best_epoch': best, 'epochs_run': len(inner['loss']), 'parameters': h['parameters'], 'inner_train_rows': h['inner_train_rows'], 'inner_val_rows': h['inner_val_rows']})
                for j, metric in enumerate(('loss','mae','rmse')):
                    a = ax[i,j]
                    a.plot(np.arange(1,len(inner[metric])+1), inner[metric], color=TRAIN, marker='.' if len(inner[metric])==1 else None, label='Inner train')
                    a.plot(np.arange(1,len(inner['val_'+metric])+1), inner['val_'+metric], color=VALID, marker='.' if len(inner['val_'+metric])==1 else None, label='Inner validation')
                    a.axvline(best, color='#555555', ls='--', lw=1, label='Selected epoch (loss)')
                    a.set(title=f'Fold {fold} · {metric.upper()}', xlabel='Epoch', ylabel=metric.upper())
                    b = refit_ax[i,j]
                    b.plot(np.arange(1,len(refit[metric])+1), refit[metric], color=REFIT, marker='.' if len(refit[metric])==1 else None)
                    b.set(title=f'Fold {fold} · {metric.upper()}', xlabel='Epoch', ylabel=metric.upper())
            ax[0,0].legend(fontsize=8)
            fig.suptitle(f'{variant}: inner training and validation (epoch selection)', fontsize=14)
            refit_fig.suptitle(f'{variant}: outer-training refit (no validation used)', fontsize=14)
            _finish(fig, output, variant+'_inner_curves', show)
            _finish(refit_fig, output, variant+'_refit_curves', show)
        ep = pd.DataFrame(epochs)
        ep.to_csv(output/'selected_epochs.csv', index=False)
        fig, a = plt.subplots(figsize=(9,4))
        for name, g in ep.groupby('variant',sort=False):
            a.plot(g.fold,g.best_epoch,marker='o',label=name)
        a.set(xlabel='Outer fold',ylabel='Selected epoch',title='Inner-validation epoch selection'); a.set_xticks(sorted(ep.fold.unique())); a.legend(fontsize=8)
        _finish(fig,output,'selected_epochs',show)
        # Aggregate performance, including negative R² values.
        fig, axes = plt.subplots(2,3,figsize=(14,max(6,len(names)*.85)),squeeze=False)
        for a,metric in zip(axes.flat,('mae','scenario_macro_mae','rmse','r2','pearson','spearman')):
            a.barh(labels,summary[metric],color=colors); a.invert_yaxis(); a.axvline(0,color='gray',lw=.7); a.set_title(metric.replace('_',' ').upper())
        fig.suptitle('Out-of-fold regression metrics — development data')
        _finish(fig,output,'oof_regression_metrics',show)
        fig, axes = plt.subplots(1,2,figsize=(13,5))
        for a, metric in zip(axes,('mae','rmse')):
            for name in names:
                g=folds[folds.model==name].sort_values('fold')
                a.plot(g.fold,g[metric],marker='o',label=_label(name),alpha=.85)
            a.set(xlabel='Outer fold',ylabel=metric.upper(),title=f'Outer-fold {metric.upper()}'); a.set_xticks(sorted(folds.fold.unique()))
        axes[1].legend(fontsize=8,bbox_to_anchor=(1.02,1),loc='upper left')
        _finish(fig,output,'fold_regression_metrics',show)
        # Actual vs predicted, residuals vs predicted and residual distribution for every model.
        y=oof.quality_gap.to_numpy(float)
        fig, axes=plt.subplots(len(names),3,figsize=(12,max(3.1,2.8*len(names))),squeeze=False)
        bins=np.linspace(-2,2,41)
        for i,name in enumerate(names):
            p=oof[name].to_numpy(float); r=p-y; c=_color(name)
            a,b,d=axes[i]
            a.scatter(y,p,s=10,alpha=.35,color=c,edgecolors='none'); a.plot([-1,1],[-1,1],ls='--',color='gray'); a.set(xlim=(-1,1),ylim=(-1,1),xlabel='Observed gap',ylabel='Predicted gap',title=_label(name))
            b.scatter(p,r,s=10,alpha=.35,color=c,edgecolors='none'); b.axhline(0,color='gray',ls='--'); b.set(xlim=(-1,1),ylim=(-2,2),xlabel='Predicted gap',ylabel='Prediction − observed',title='Residuals')
            d.hist(r,bins=bins,color=c,alpha=.8); d.axvline(0,color='gray',ls='--'); d.set(xlabel='Prediction − observed',ylabel='Count',title='Residual distribution',xlim=(-2,2))
        fig.suptitle('Out-of-fold prediction diagnostics')
        _finish(fig,output,'prediction_diagnostics',show)
        fig, axes=plt.subplots(int(np.ceil(len(names)/3)),3,figsize=(13,3*int(np.ceil(len(names)/3))),squeeze=False)
        for a,name in zip(axes.flat,names):
            bins_gap=np.linspace(-1,1,41)
            a.hist(y,bins=bins_gap,histtype='step',lw=1.5,color='#444444',label='Observed')
            a.hist(oof[name],bins=bins_gap,alpha=.55,color=_color(name),label='Predicted')
            a.set(xlabel='Quality gap',ylabel='Count',title=_label(name),xlim=(-1,1)); a.legend(fontsize=8)
        for a in axes.flat[len(names):]: a.set_visible(False)
        fig.suptitle('Observed and predicted quality-gap distributions (OOF)')
        _finish(fig,output,'quality_gap_distributions',show)
        fig,a=plt.subplots(figsize=(10,max(4,.45*len(names)+2)))
        # Compatible with older Matplotlib versions; labels set separately.
        import inspect
        box_kwargs = {'orientation':'horizontal'} if 'orientation' in inspect.signature(a.boxplot).parameters else {'vert':False}
        a.boxplot([np.abs(oof[m].to_numpy()-y) for m in names],showfliers=True,**box_kwargs)
        a.set_yticks(np.arange(1,len(names)+1),labels); a.invert_yaxis(); a.set(xlabel='Absolute quality-gap error',title='Out-of-fold error distribution')
        _finish(fig,output,'absolute_error_boxplot',show)
        matrix=scenarios.pivot(index='model',columns='task_id',values='mae').reindex(names)
        fig,a=plt.subplots(figsize=(max(10,.57*len(matrix.columns)),max(3,.45*len(names)+1.8)))
        im=a.imshow(matrix.to_numpy(),aspect='auto',cmap='viridis',vmin=0)
        a.set_xticks(range(len(matrix.columns)),[str(s).replace('task-','') for s in matrix.columns],rotation=60,ha='right'); a.set_yticks(range(len(names)),labels); a.set(xlabel='Development scenario',title='Scenario-level out-of-fold MAE'); a.grid(False); fig.colorbar(im,ax=a,label='MAE')
        _finish(fig,output,'scenario_mae_heatmap',show)
        # Fixed thresholds: selected quality and regret remain on original scales; rates as percentages.
        for threshold,g in routes.groupby('tolerance',sort=True):
            g=g.set_index('model').reindex(names)
            fig,axes=plt.subplots(2,3,figsize=(14,max(6,len(names)*.85)),squeeze=False)
            for a,metric in zip(axes.flat,('offload_ratio','agreement','selected_quality','regret_vs_best','excess_gap_offload_rate','selected_critical_error_rate')):
                vals=g[metric].to_numpy(float); a.barh(labels,np.nan_to_num(vals,nan=0),color=colors)
                for i,v in enumerate(vals):
                    if not np.isfinite(v): a.text(0,i,' N/A',va='center',fontsize=8)
                a.invert_yaxis(); a.set_title(metric.replace('_',' '))
                if metric not in ('selected_quality','regret_vs_best'): a.xaxis.set_major_formatter(PercentFormatter(1)); a.set_xlim(0,1)
            fig.suptitle(f'Retrospective routing at tolerance {threshold:g} (not live workflow outcomes)')
            _finish(fig,output,f'routing_tolerance_{threshold:g}',show)
            fold_routes=t['fold_routing_metrics']
            fold_routes=fold_routes[np.isclose(fold_routes.tolerance,threshold)]
            fig,axes=plt.subplots(1,3,figsize=(14,4))
            for a,metric in zip(axes,('offload_ratio','regret_vs_best','selected_critical_error_rate')):
                for name in names:
                    rows=fold_routes[fold_routes.model==name].sort_values('fold')
                    a.plot(rows.fold,rows[metric],marker='o',label=_label(name),alpha=.85)
                a.set(xlabel='Outer fold',title=metric.replace('_',' ')); a.set_xticks(sorted(folds.fold.unique()))
                if metric!='regret_vs_best': a.yaxis.set_major_formatter(PercentFormatter(1))
            axes[-1].legend(fontsize=8,bbox_to_anchor=(1.02,1),loc='upper left')
            fig.suptitle(f'Fold-level retrospective routing at tolerance {threshold:g}')
            _finish(fig,output,f'fold_routing_tolerance_{threshold:g}',show)
        fig,a=plt.subplots(figsize=(9,5))
        for name,g in routes.groupby('model',sort=False):
            a.plot(g.offload_ratio,g.regret_vs_best,marker='o',ls='none',color=_color(name),label=_label(name))
            for row in g.itertuples(): a.annotate(f'{row.tolerance:g}',(row.offload_ratio,row.regret_vs_best),xytext=(3,4),textcoords='offset points',fontsize=7)
        a.xaxis.set_major_formatter(PercentFormatter(1)); a.set(xlabel='SLM offload ratio',ylabel='Quality regret vs best observed candidate',title='Offline quality–offload trade-off (labels: tolerance)'); a.legend(fontsize=8,bbox_to_anchor=(1.02,1),loc='upper left')
        _finish(fig,output,'routing_offload_regret',show)
    return output


def compare_capacities(runs, output, *, show=True):
    """Compare M4 across explicitly selected runs on identical data and settings.
    Only architecture widths may differ. These are exploratory comparisons.
    """
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    records=[]; fold_records=[]; reference=None; ref_oof=None
    for label,run in runs.items():
        run=Path(run); cfg,t=_load(run)
        if 'M4_full' not in cfg['variants']: raise ValueError(f'{label}: M4 missing')
        widths={'embedding_units','graph_units','shared_units'}
        signature={k:cfg[k] for k in ('prepared_manifest_sha256','train_config','ridge_alpha','tolerances','backend','keras_version','numpy_version','sklearn_version')}
        signature['model_config']={k:v for k,v in cfg['model_config'].items() if k not in widths}
        ids=t['oof_predictions'][['sample_index','task_id','inference_id','validation_fold','quality_gap']]
        if reference is None: reference,ref_oof=signature,ids
        elif signature!=reference or not ids.equals(ref_oof): raise ValueError('Capacity runs have different data, folds or non-architecture settings')
        s=t['model_summary'].set_index('model').loc['mlp_M4_full'].to_dict()
        histories=[json.loads(p.read_text(encoding='utf-8')) for p in sorted((run/'M4_full').glob('fold_*/training_history.json'))]
        params={h['parameters'] for h in histories}
        if len(params)!=1 or len(histories)!=ids.validation_fold.nunique(): raise ValueError(f'{label}: inconsistent M4 histories')
        records.append({'capacity':label,'parameters':params.pop(),**s})
        g=t['fold_metrics'].query("model == 'mlp_M4_full'").copy(); g['capacity']=label; fold_records.append(g)
    if len(records)<2: raise ValueError('Need at least two completed capacity runs')
    df=pd.DataFrame(records).sort_values('parameters'); f=pd.concat(fold_records,ignore_index=True)
    df.to_csv(output/'capacity_comparison.csv',index=False); f.to_csv(output/'capacity_fold_metrics.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for a,m in zip(axes,('mae','rmse','scenario_macro_mae')):
        a.plot(df.parameters,df[m],marker='o',color=TRAIN)
        for row in df.itertuples(): a.annotate(row.capacity,(row.parameters,getattr(row,m)),xytext=(4,4),textcoords='offset points',fontsize=9)
        a.set(xlabel='Trainable parameters',ylabel=m.replace('_',' ').upper(),title=m.replace('_',' ').upper()); a.grid(alpha=.2)
    fig.suptitle('M4 capacity comparison — identical development folds')
    _finish(fig,output,'capacity_metrics',show)
    fig,a=plt.subplots(figsize=(8,4))
    for label,g in f.groupby('capacity',sort=False):
        g=g.sort_values('fold'); a.plot(g.fold,g.mae,marker='o',label=label)
    a.set(xlabel='Outer fold',ylabel='MAE',title='M4 capacity comparison by fold'); a.set_xticks(sorted(f.fold.unique())); a.legend(); a.grid(alpha=.2)
    _finish(fig,output,'capacity_fold_mae',show)
    return df
