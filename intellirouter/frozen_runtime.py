"""Stage 35: causal runtime bridge for the frozen Stage 34 V2 router.

No training, threshold tuning, shadow calls, prompt alteration or API retries.
The existing MACS capture callback registers the exact pre-inference features;
LangChain's matching run_id is the only key used to consume them.
"""
from __future__ import annotations

from pathlib import Path
from threading import RLock
from time import perf_counter
import numpy as np

FREEZE_DIR = Path('results/training/stage34_final_freeze_regret_repeat3_v2')
# Anchored to the report in commit 8ebc583c3d2cec73db4818009aca86552f7bc8bd.
MODEL_MANIFESTS = {
    'C19': '62b557f76059aa8203c97036c4897b6f28d6659d42746523f8a3f5a1d51b8783',
    'C20': '5f15d0c31e1d415da75bd18f51e18734cc83883a3871a2e9611e3f95354051a9',
    'C21': '3f97c2dfc57a6db403fd5f15a792f603747fb6414c2b27cac894ec9be57a46eb',
    'C16': '230d1a18ddfb23804047f8dd8fd372d9609ac645318d9268099f9ddf92760c06',
    'C22': 'd77952075ebd7d273120ca32acc67f54a904d50cbd7684a2eb263438b1f9c59e',
    'C26': '09c18e033cf1642d1f1b3aae0f54c22957980f151c69dc359547ec50cc7b2db4',
    'F19': '821d5da199dda6db39dd2991c6b84006c116e4e88535b2e9800877a376e0e22c',
    'F14': 'ad4a1079da2b9f8db28ccb02b8cacc5952ca0a3d8642062ea31942b9d443af57',
}


def verify_v2(root):
    from .training.final_freeze_regret_repeat3 import verify_freeze
    report = verify_freeze(Path(root) / FREEZE_DIR)
    if report['model_manifests'] != MODEL_MANIFESTS:
        raise ValueError('V2 model manifests differ from the approved freeze')
    return report


def load_frozen(root, name):
    from .training.final_freeze_regret_repeat3 import FrozenRouter
    return FrozenRouter(Path(root) / FREEZE_DIR / name,
                        expected_manifest_sha256=MODEL_MANIFESTS[name])


def raw_features(spec, metadata, capture_dir):
    """Use active branches only, preserving original raw feature column order."""
    branches = tuple(spec['branches'])
    cols = tuple(spec['graph_columns'])
    if ('history' in branches or 'graph' in branches) and metadata.get('history_complete') is not True:
        raise ValueError('Incomplete or ambiguous prompt-visible history')
    result = {}
    if 'trigger' in branches or 'history' in branches:
        root = Path(capture_dir).resolve()
        path = (root / metadata['vectors_file']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Vector path is outside this workflow capture')
        with np.load(path, allow_pickle=False) as data:
            for branch in ('trigger', 'history'):
                if branch in branches:
                    result[branch] = np.asarray(data[branch], dtype=np.float32)
    if 'graph' in branches:
        result['graph'] = np.asarray([metadata['features'][key] for key in cols], dtype=np.float32)
    for branch, value in result.items():
        if value.shape != ((10,) if branch == 'graph' else (384,)) or not np.isfinite(value).all():
            raise ValueError('Invalid live feature: ' + branch)
    return result, cols


class FrozenRuntimePolicy:
    """One per workflow; the frozen model itself may be reused serially."""
    def __init__(self, frozen, capture_dir):
        self.frozen = frozen
        self.capture_dir = Path(capture_dir)
        self._pending = {}
        self._seen = set()
        self._lock = RLock()

    def register(self, metadata, *, capture_callback_ms=None):
        rid = str(metadata['inference_id'])
        with self._lock:
            if rid in self._seen or rid in self._pending:
                raise ValueError('Duplicate pre-inference capture')
            self._pending[rid] = (metadata, capture_callback_ms)

    def choose(self, rid):
        started = perf_counter()
        with self._lock:
            if not rid or rid in self._seen:
                raise ValueError('Missing or reused LangChain inference ID')
            self._seen.add(rid)
            item = self._pending.pop(rid, None)
        row = dict(policy=self.frozen.spec['model'], score=None,
                   threshold=self.frozen.threshold, backend='llm',
                   decision_status='fallback_llm', fallback_reason=None,
                   capture_callback_ms=None, feature_capture_ms=None,
                   history_complete=None, raw_feature_load_ms=None, model_score_ms=None,
                   threshold_decision_ms=None)
        try:
            if item is None:
                raise KeyError('No matching pre-inference capture')
            metadata, callback_ms = item
            row.update(capture_callback_ms=callback_ms,
                       feature_capture_ms=metadata.get('timings_ms', {}).get('capture_total'),
                       history_complete=metadata.get('history_complete'))
            t = perf_counter()
            features, columns = raw_features(self.frozen.spec, metadata, self.capture_dir)
            row['raw_feature_load_ms'] = (perf_counter()-t)*1000
            t = perf_counter()
            score = self.frozen.score(features, graph_columns=columns)
            row['model_score_ms'] = (perf_counter()-t)*1000
            t = perf_counter()
            threshold = self.frozen.threshold
            if not np.isfinite(score):
                raise ValueError('Nonfinite frozen score')
            row.update(model=self.frozen.spec['model'], score=score, threshold=threshold,
                       backend='slm' if threshold is not None and score<=threshold else 'llm')
            row['threshold_decision_ms'] = (perf_counter()-t)*1000
            if row['backend'] not in ('slm', 'llm'):
                raise ValueError('Invalid frozen backend')
            row['decision_status'] = 'frozen'
        except Exception as exc:
            # Explicit safety fallback; never quietly substitute a score/feature.
            row.update(score=None, backend='llm', decision_status='fallback_llm',
                       fallback_reason=type(exc).__name__)
        row['decision_ms'] = (perf_counter() - started) * 1000
        return row

    @property
    def pending_count(self):
        with self._lock:
            return len(self._pending)

