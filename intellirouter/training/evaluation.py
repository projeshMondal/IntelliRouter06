"""Regression and retrospective decision metrics (not workflow performance)."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import spearmanr


def regression_metrics(y, pred):
    y, pred = np.asarray(y).reshape(-1), np.asarray(pred).reshape(-1)
    if y.shape != pred.shape or not np.isfinite(pred).all():
        raise ValueError('Invalid predictions')
    varying = np.ptp(y)>0 and np.ptp(pred)>0
    return dict(mae=float(mean_absolute_error(y,pred)), rmse=float(np.sqrt(mean_squared_error(y,pred))),
                r2=float(r2_score(y,pred)) if np.ptp(y)>0 else np.nan,
                pearson=float(np.corrcoef(y,pred)[0,1]) if varying else np.nan,
                spearman=float(spearmanr(y,pred).statistic) if varying else np.nan,
                bias=float(np.mean(pred-y)))


def routing_metrics(meta, pred, tolerance):
    """Fixed illustrative quality tolerance; no calibration on outer folds."""
    l, s = (meta[f'{b}_judge_quality_score'].to_numpy(float) for b in ('llm','slm'))
    gap = l-s
    off = np.asarray(pred).reshape(-1)<=tolerance
    eligible = gap<=tolerance+1e-12
    q = np.where(off,s,l)
    crit = np.where(off,meta.slm_critical_error.to_numpy(bool),meta.llm_critical_error.to_numpy(bool))
    return dict(tolerance=tolerance, offload_ratio=float(off.mean()),
                agreement=float((off==eligible).mean()), selected_quality=float(q.mean()),
                regret_vs_best=float((np.maximum(l,s)-q).mean()),
                excess_gap_offload_rate=float((off & ~eligible).sum()/off.sum()) if off.any() else np.nan,
                selected_critical_error_rate=float(crit.mean()))
