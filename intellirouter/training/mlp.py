"""Configurable compact Keras quality-gap regressor."""
from dataclasses import dataclass
import keras
from keras import layers
from .preprocessing import ML_GRAPH_FEATURES

ABLATIONS = {
    'M1_trigger': ('trigger',),
    'M2_trigger_history': ('trigger', 'history'),
    'M3_trigger_graph': ('trigger', 'graph'),
    'M4_full': ('trigger', 'history', 'graph'),
}

@dataclass(frozen=True)
class ModelConfig:
    embedding_units: tuple = (16, 8)
    graph_units: tuple = (8, 8)
    shared_units: tuple = (16, 8)
    dropout: float = 0.2
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    loss: str = 'mse'


def build_model(branches, config=ModelConfig()):
    branches = tuple(branches)
    if branches not in ABLATIONS.values():
        raise ValueError('Unknown ablation configuration')
    inputs, outputs = {}, []
    for branch in branches:
        dim = len(ML_GRAPH_FEATURES) if branch == 'graph' else 384
        inputs[branch] = keras.Input(shape=(dim,), name=branch)
        x = inputs[branch]
        units = config.graph_units if branch == 'graph' else config.embedding_units
        for i, n in enumerate(units):
            x = layers.Dense(n, activation='relu', name=f'{branch}_dense_{i}')(x)
        outputs.append(x)
    x = outputs[0] if len(outputs) == 1 else layers.Concatenate(name='fusion')(outputs)
    for i, n in enumerate(config.shared_units):
        x = layers.Dense(n, activation='relu', name=f'shared_dense_{i}')(x)
        if i == 0 and config.dropout:
            x = layers.Dropout(config.dropout, name='shared_dropout')(x)
    y = layers.Dense(1, activation='tanh', name='quality_gap')(x)
    model = keras.Model(inputs=inputs, outputs=y, name='IntelliRouterMLP')
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=config.learning_rate,
                    weight_decay=config.weight_decay), loss=config.loss,
                  metrics=[keras.metrics.MeanAbsoluteError(name='mae'),
                           keras.metrics.RootMeanSquaredError(name='rmse')])
    return model
