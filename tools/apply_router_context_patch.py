"""Apply IntelliRouter graph-context integration to the EXISTING project modules.

Run from repository root: python tools/apply_router_context_patch.py
Only edits baselines/intellirouter_traced_graph.py and
baselines/macs_langgraph_baseline.py. Makes .bak copies; idempotent.
No edits to MASEval or the original AWS MACS benchmark.
"""
from __future__ import annotations

from pathlib import Path
import ast
import shutil

ROOT = Path(__file__).resolve().parents[1]
TRACE_FILE = ROOT / 'baselines' / 'intellirouter_traced_graph.py'
MACS_FILE = ROOT / 'baselines' / 'macs_langgraph_baseline.py'


def replace_once(src: str, old: str, new: str, label: str) -> str:
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f'{label}: expected one insertion point; found {count}. No files modified.')
    return src.replace(old, new, 1)


def make_trace_patch(src: str) -> str:
    if 'INTELLIROUTER_LIVE_CONTEXT_V1' in src:
        return src

    anchor = 'from uuid import uuid4\n'
    src = replace_once(src, anchor, anchor + '''
# INTELLIROUTER_LIVE_CONTEXT_V1 (project-owned, optional diagnostics)
import warnings
from copy import deepcopy
try:
    from .router_context_projection import current_task_from_context
    from .graph_snapshot_writer import GraphSnapshotWriter
except ImportError:
    from router_context_projection import current_task_from_context
    from graph_snapshot_writer import GraphSnapshotWriter
''', 'project imports')

    src = replace_once(src,
        '    def __init__(self, task_id, *, trace_dir, strict_trace=True):',
        '    def __init__(self, task_id, *, trace_dir, strict_trace=True,\n'
        '                 snapshot_dir=None, capture_router_context=False,\n'
        '                 strict_snapshot=True, context_builder=None):',
        'constructor signature')
    src = replace_once(src, '        self.trace_errors = []\n', '''        self.trace_errors = []
        # No additional work for normal benchmark runs unless opted in.
        self.capture_router_context = bool(capture_router_context or snapshot_dir is not None)
        self.strict_snapshot = bool(strict_snapshot)
        self.router_contexts = {}              # inference_id -> portable pre-decision input
        self.snapshot_errors = []
        if self.capture_router_context and context_builder is None:
            raise ValueError('A framework-specific context_builder is required')
        self._live_context_builder = context_builder
        if snapshot_dir is None:
            self.snapshot_writer = None
            self.snapshot_dir = None
        else:
            # Unique folder prevents trials of the same MACS task from overwriting one another.
            self.snapshot_dir = (Path(snapshot_dir).expanduser().resolve()
                                 / f'{safe_task}-{started}-{uuid4().hex[:8]}')
            self.snapshot_writer = GraphSnapshotWriter(self.snapshot_dir)
''', 'constructor options')

    methods = '''    def _snapshot_failure(self, run_id, exc):
        error = f'{run_id}: {type(exc).__name__}: {exc}'
        self.snapshot_errors.append(error)
        if self.strict_snapshot:
            raise
        warnings.warn('IntelliRouter context/snapshot capture failed: ' + error,
                      RuntimeWarning, stacklevel=2)

    def _on_decision_start(self, run_id):
        if not self.capture_router_context:
            return
        rid = str(run_id)
        # Freeze the graph BEFORE any context extraction / disk writing.
        # A concurrently ending model call cannot leak into this snapshot.
        graph_at_start = deepcopy(self.export()) if self.snapshot_writer else None
        try:
            ctx = self._live_context_builder.build(self, rid)
            task = current_task_from_context(ctx, step_type=self.nodes[rid]['kind'])
            with self._lock:
                self.router_contexts[rid] = ctx
                self.pre_inference[rid]['current_task'] = task
            if self.snapshot_writer is not None:
                self.snapshot_writer.before(
                    self, rid, ctx, captured_graph=graph_at_start
                )
        except Exception as exc:
            self._snapshot_failure(rid, exc)

    def _on_decision_end(self, run_id):
        if self.snapshot_writer is None:
            return
        rid = str(run_id)
        ctx = self.router_contexts.get(rid)
        if ctx is None:
            self._snapshot_failure(rid, ValueError('No pre-inference decision context'))
            return
        try:
            self.snapshot_writer.after(self, rid, ctx)
        except Exception as exc:
            self._snapshot_failure(rid, exc)

'''
    src = replace_once(src, '    def _capture(self, run_id, direction, payload, ref_field):\n',
                       methods + '    def _capture(self, run_id, direction, payload, ref_field):\n',
                       'context lifecycle methods')
    src = replace_once(src, '''            if node is not None and ref is not None:
                node["input_trace_id"] = ref

    def on_llm_end''',
        '''            if node is not None and ref is not None:
                node["input_trace_id"] = ref
        self._on_decision_start(run_id)

    def on_llm_end''', 'model-start hook')
    src = replace_once(src,
       '        self._capture(run_id, "llm_output", payload, "output_trace_id")\n',
       '        self._capture(run_id, "llm_output", payload, "output_trace_id")\n'
       '        self._on_decision_end(run_id)\n', 'model-end hook')
    src = replace_once(src, '''        self._capture(
            run_id, "llm_error", {"error": str(error)}, "output_trace_id"
        )
''', '''        self._capture(
            run_id, "llm_error", {"error": str(error)}, "output_trace_id"
        )
        self._on_decision_end(run_id)
''', 'model-error hook')
    return src


def make_benchmark_patch(src: str) -> str:
    if 'graph_snapshot_dir' in src and 'capture_router_context' in src:
        return src
    old = '''        self.evolving_graph = EvolvingGraphWithTraceRefs(
            task_id=task.id, trace_dir=PROJECT_ROOT / "results" / "traces",)
'''
    new = '''        self.evolving_graph = EvolvingGraphWithTraceRefs(
            task_id=task.id,
            trace_dir=PROJECT_ROOT / "results" / "traces",
            snapshot_dir=getattr(self, "graph_snapshot_dir", None),
            capture_router_context=getattr(self, "capture_router_context", False),
            strict_snapshot=getattr(self, "strict_graph_snapshots", True),
            context_builder=LiveRouterContextBuilder(),
        )
'''
    src = replace_once(src, old, new, 'benchmark graph setup')
    anchor = 'from intellirouter_traced_graph import EvolvingGraphWithTraceRefs\n'
    src = replace_once(src, anchor, anchor + 'from live_router_context import LiveRouterContextBuilder\n', 'MACS context adapter import')
    return src


def main():
    originals = {
        TRACE_FILE: TRACE_FILE.read_text(encoding='utf-8'),
        MACS_FILE: MACS_FILE.read_text(encoding='utf-8'),
    }
    patched = {
        TRACE_FILE: make_trace_patch(originals[TRACE_FILE]),
        MACS_FILE: make_benchmark_patch(originals[MACS_FILE]),
    }
    # Validate BOTH modifications before writing EITHER file.
    for path, content in patched.items():
        ast.parse(content, filename=str(path))
    for path, content in patched.items():
        if content != originals[path] and path.with_suffix(path.suffix + '.bak').exists():
            raise RuntimeError(f'Backup already exists: {path.with_suffix(path.suffix + chr(46) + "bak")}; refusing to overwrite')
    for path, content in patched.items():
        if content == originals[path]:
            print('Already patched:', path.relative_to(ROOT))
            continue
        backup = path.with_suffix(path.suffix + '.bak')
        shutil.copy2(path, backup)
        path.write_text(content, encoding='utf-8')
        print('Patched:', path.relative_to(ROOT), '| backup:', backup.relative_to(ROOT))
    print('Finished. No MASEval or AWS MACS upstream files were changed.')


if __name__ == '__main__':
    main()
