"""Inner scenario validation for epoch choice; refit on all outer-training rows."""
from dataclasses import dataclass
import numpy as np
import keras
from sklearn.model_selection import GroupShuffleSplit
from .mlp import build_model, ModelConfig
from .preprocessing import GraphPreprocessor

@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 32
    inner_fraction: float = 0.25
    verbose: int = 0


def make_inputs(arrays, branches, fit_idx, apply_idx, feature_columns):
    """No graph fitting if the branch is absent. Only fit_idx determines scaler."""
    pre = None
    if 'graph' in branches:
        pre = GraphPreprocessor().fit(arrays['X_graph'][fit_idx], feature_columns=feature_columns)
    def transform(idx):
        out = {b: arrays['X_'+b][idx] for b in branches if b != 'graph'}
        if pre is not None:
            out['graph'] = pre.transform(arrays['X_graph'][idx], feature_columns=feature_columns)
        return out
    return transform(fit_idx), transform(apply_idx), pre


def train_outer_fold(arrays, groups, train_idx, val_idx, branches, feature_columns,
                     model_config=ModelConfig(), train_config=TrainConfig()):
    cfg = train_config
    groups = np.asarray(groups)
    train_idx, val_idx = np.asarray(train_idx), np.asarray(val_idx)
    if set(groups[train_idx]) & set(groups[val_idx]):
        raise ValueError('Outer scenario leakage')
    split = GroupShuffleSplit(n_splits=1, test_size=cfg.inner_fraction, random_state=cfg.seed)
    it, iv = next(split.split(train_idx, groups=groups[train_idx]))
    inner_train, inner_val = train_idx[it], train_idx[iv]
    assert not set(groups[inner_train]) & set(groups[inner_val])
    y = arrays['y_quality_gap']
    a, b, _ = make_inputs(arrays, branches, inner_train, inner_val, feature_columns)
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)
    model = build_model(branches, model_config)
    history = model.fit(a, y[inner_train], validation_data=(b, y[inner_val]),
                        epochs=cfg.max_epochs, batch_size=cfg.batch_size,
                        callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss',
                            patience=cfg.patience, restore_best_weights=False),
                            keras.callbacks.TerminateOnNaN()], verbose=cfg.verbose)
    losses = np.asarray(history.history['val_loss'])
    if not len(losses) or not np.isfinite(losses).all():
        raise ValueError('Invalid inner validation losses')
    best_epochs = int(np.argmin(losses))+1
    del model
    # Reinitialise; outer validation never used for early stopping or scaling.
    keras.backend.clear_session()
    keras.utils.set_random_seed(cfg.seed)
    model = build_model(branches, model_config)
    a, b, pre = make_inputs(arrays, branches, train_idx, val_idx, feature_columns)
    refit = model.fit(a, y[train_idx], epochs=best_epochs, batch_size=cfg.batch_size,
                      callbacks=[keras.callbacks.TerminateOnNaN()], verbose=cfg.verbose)
    if len(refit.history['loss']) != best_epochs or not np.isfinite(refit.history['loss']).all():
        raise ValueError('Refit failed')
    pred = model.predict(b, verbose=0).reshape(-1)
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite predictions')
    info = dict(best_epochs=best_epochs, inner_train_rows=len(inner_train), inner_val_rows=len(inner_val),
                inner_train_tasks=sorted(set(groups[inner_train])), inner_val_tasks=sorted(set(groups[inner_val])),
                inner_history={k:list(map(float,v)) for k,v in history.history.items()},
                refit_history={k:list(map(float,v)) for k,v in refit.history.items()},
                parameters=model.count_params())
    return pred, model, pre, info
