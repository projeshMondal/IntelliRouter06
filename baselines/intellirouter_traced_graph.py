"""EvolvingExecutionGraph with separate JSONL full I/O tracing.

Drop-in recorder replacement; preserves the existing graph/snapshots/dependency
callbacks by calling super(). Only short trace IDs are written to nodes.

Example:
    self.evolving_graph = EvolvingGraphWithTraceRefs(
        task_id=task_id, trace_dir=BASE_DIR / 'results' / 'traces'
    )

Compatible with local patched versions of EvolvingExecutionGraph (Stage 3C).
Unlike EvolvingGraphWithIO, full messages are never stored in graph nodes.
"""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
import re
from uuid import uuid4

# INTELLIROUTER_LIVE_CONTEXT_V1 (project-owned, optional diagnostics)
import warnings
from copy import deepcopy
try:
    from .router_context_projection import current_task_from_context
    from .graph_snapshot_writer import GraphSnapshotWriter
except ImportError:
    from router_context_projection import current_task_from_context
    from graph_snapshot_writer import GraphSnapshotWriter

try:
    from .evolving_execution_graph import EvolvingExecutionGraph
    from .intellirouter_trace_store import JsonlTraceStore, json_safe, record_message
except ImportError:
    from evolving_execution_graph import EvolvingExecutionGraph
    from intellirouter_trace_store import JsonlTraceStore, json_safe, record_message


class EvolvingGraphWithTraceRefs(EvolvingExecutionGraph):
    """Save full data separately, link each inference/tool node to its trace IDs."""

    def __init__(self, task_id, *, trace_dir, strict_trace=True,
                 snapshot_dir=None, capture_router_context=False,
                 strict_snapshot=True, context_builder=None,
                 runtime_capture=None, llm_judge_capture=None, task_goal=None):
        super().__init__(task_id=task_id)
        safe_task = re.sub(r"[^A-Za-z0-9_.-]", "_", str(task_id))[:80] or "task"
        # Unique file per benchmark trial: don't mix different runs with same task ID.
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        filename = f"{safe_task}-{started}-{uuid4().hex[:8]}.jsonl"
        self.trace_path = Path(trace_dir).expanduser().resolve() / filename
        self._trace_store = JsonlTraceStore(self.trace_path)
        self.strict_trace = bool(strict_trace)
        self.trace_errors = []
        # No additional work for normal benchmark runs unless opted in.
        self.capture_router_context = bool(
            capture_router_context or snapshot_dir is not None or runtime_capture is not None
        )
        self.runtime_capture = runtime_capture
        self.llm_judge_capture = llm_judge_capture  # INTELLIROUTER_JUDGE_WIRING_FIX_V1
        self.judge_original_user_request = task_goal  # INTELLIROUTER_V21_PAIRED_V1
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

    def _snapshot_failure(self, run_id, exc):
        error = f'{run_id}: {type(exc).__name__}: {exc}'
        self.snapshot_errors.append(error)
        if self.strict_snapshot:
            raise
        warnings.warn('IntelliRouter context/snapshot capture failed: ' + error,
                      RuntimeWarning, stacklevel=2)

    def _on_decision_start(self, run_id, input_messages=None):
        if not self.capture_router_context:
            return
        rid = str(run_id)
        # Freeze the graph BEFORE any context extraction / disk writing.
        # A concurrently ending model call cannot leak into this snapshot.
        graph_at_start = deepcopy(self.export()) if (self.snapshot_writer or self.runtime_capture) else None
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
            # Capture-only experiment: actual input messages + same frozen graph.
            # Do not route or alter backend/model choice.
            if self.runtime_capture is not None:
                try:
                    if input_messages is None:
                        raise ValueError('Capture requires one non-batched prompt')
                    before_graph = dict(graph_at_start)
                    before_graph['nodes'] = [
                        n for n in before_graph['nodes'] if str(n['run_id']) != rid
                    ]
                    before_graph['edges'] = [
                        e for e in before_graph['edges']
                        if str(e.get('source')) != rid and str(e.get('target')) != rid
                    ]
                    self.runtime_capture.on_inference_start(
                        graph_before=before_graph, context=ctx,
                        input_messages=input_messages, trace_path=self.trace_path,
                    )
                except Exception as capture_exc:
                    self.runtime_capture.log_error('inference_start', rid, capture_exc)
                    warnings.warn('Capture-only feature collection failed: '
                                  + str(capture_exc), RuntimeWarning, stacklevel=2)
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

    def _capture(self, run_id, direction, payload, ref_field):
        rid = str(run_id)
        try:
            ref = self._trace_store.append(
                task_id=self.task_id, run_id=rid,
                direction=direction, payload=payload,
            )
        except Exception as exc:
            error = f"{rid}/{direction}: {type(exc).__name__}: {exc}"
            with self._lock:
                self.trace_errors.append(error)
            if self.strict_trace:
                raise
            return None
        with self._lock:
            node = self.nodes.get(rid)
            if node is not None:
                node[ref_field] = ref
        return ref

    def on_chat_model_start(
        self, serialized, messages, *, run_id,
        parent_run_id=None, metadata=None, **kwargs
    ):
        # Persist BEFORE the base recorder timestamps the model span. This keeps
        # JSON serialization/write time out of the inference latency measurement.
        batches = [
            [record_message(m) for m in group]
            for group in (messages or [])
        ]
        ref = self._capture(
            run_id, "llm_input",
            {"messages": batches[0] if len(batches) == 1 else batches,
             "batched": len(batches) != 1},
            "input_trace_id",
        )
        super().on_chat_model_start(
            serialized, messages, run_id=run_id,
            parent_run_id=parent_run_id, metadata=metadata, **kwargs
        )
        with self._lock:
            node = self.nodes.get(str(run_id))
            if node is not None and ref is not None:
                node["input_trace_id"] = ref
        self._on_decision_start(run_id, input_messages=batches[0] if len(batches) == 1 else None)
        # Evaluate the same inference later; this captures the prompt BEFORE model output.
        if self.llm_judge_capture is not None:
            try:
                if len(batches) != 1:
                    raise ValueError('Judge requires one unbatched prompt')
                ctx = self.router_contexts.get(str(run_id))
                node = self.nodes.get(str(run_id)) or {}
                invocation = kwargs.get('invocation_params') or {}
                options = kwargs.get('options') or {}
                available_tools = (
                    (invocation.get('tools') if isinstance(invocation, dict) else None)
                    or (options.get('tools') if isinstance(options, dict) else None)
                )
                # The original user-visible request is not MACS gold assertions.
                judge_ctx = deepcopy(ctx) if isinstance(ctx, dict) else {}
                work = judge_ctx.setdefault('work_item', {})
                if not work.get('root_goal') and self.judge_original_user_request:
                    work['root_goal'] = self.judge_original_user_request
                self.llm_judge_capture.on_inference_start(
                    inference_id=str(run_id),
                    workflow_id=str(((ctx or {}).get('decision') or {}).get('workflow_id') or self.task_id),
                    agent_id=str(node.get('agent_id') or (metadata or {}).get('agent_id') or 'unknown'),
                    input_messages=batches[0],
                    work_context=judge_ctx,
                    tools=json_safe(available_tools) if available_tools is not None else None,
                )
            except Exception as exc:
                warnings.warn('Judge input capture failed: ' + str(exc), RuntimeWarning, stacklevel=2)

    def on_llm_end(self, response, *, run_id, **kwargs):
        # Retain superclass model, tokens, tool calls and existing exact edges.
        super().on_llm_end(response, run_id=run_id, **kwargs)
        generations = getattr(response, "generations", None) or []
        generation = generations[0][0] if generations and generations[0] else None
        message = getattr(generation, "message", None)
        payload = {
            "message": record_message(message) if message is not None else {
                "type": "generation", "content": json_safe(getattr(generation, "text", None))
            },
            "llm_output": json_safe(getattr(response, "llm_output", None)),
        }
        self._capture(run_id, "llm_output", payload, "output_trace_id")
        if self.runtime_capture is not None:
            try:
                ended_at = (self.nodes.get(str(run_id)) or {}).get('ended_at')
                if ended_at is None:
                    raise ValueError('Missing inference completion timestamp')
                self.runtime_capture.on_inference_end(
                    inference_id=str(run_id), message=payload['message'],
                    available_at=ended_at,
                )
            except Exception as capture_exc:
                self.runtime_capture.log_error('inference_end', str(run_id), capture_exc)
                warnings.warn('Capture-only output registration failed: '
                              + str(capture_exc), RuntimeWarning, stacklevel=2)
        # Optional, post-response confidence capture. This is NOT a routing input.
        if self.runtime_capture is not None and message is not None:
            confidence = (getattr(message, "response_metadata", None) or {}).get(
                "intellirouter_model_confidence"
            )
            if isinstance(confidence, dict):
                try:
                    self.runtime_capture.on_model_confidence(
                        inference_id=str(run_id), confidence=confidence
                    )
                except Exception as capture_exc:
                    self.runtime_capture.log_error("model_confidence", str(run_id), capture_exc)
                    warnings.warn("Confidence capture failed: " + str(capture_exc),
                                  RuntimeWarning, stacklevel=2)
        # A separate worker judges the output; never change the agent's response.
        if self.llm_judge_capture is not None:
            try:
                result_meta = (getattr(message, 'response_metadata', None) or {}) if message is not None else {}
                self.llm_judge_capture.on_inference_end(
                    inference_id=str(run_id),
                    message=payload['message'],
                    backend=result_meta.get('backend'),
                    model=result_meta.get('model_name') or result_meta.get('model'),
                )
            except Exception as exc:
                warnings.warn('Judge submission failed: ' + str(exc), RuntimeWarning, stacklevel=2)
        self._on_decision_end(run_id)

    def on_llm_error(self, error, *, run_id, **kwargs):
        super().on_llm_error(error, run_id=run_id, **kwargs)
        self._capture(
            run_id, "llm_error", {"error": str(error)}, "output_trace_id"
        )
        if self.llm_judge_capture is not None:
            try:
                self.llm_judge_capture.on_inference_error(inference_id=str(run_id))
            except Exception as exc:
                warnings.warn('Judge model-error recording failed: ' + str(exc), RuntimeWarning, stacklevel=2)
        self._on_decision_end(run_id)

    def on_tool_start(self, serialized, input_str, *, run_id,
                      parent_run_id=None, name=None, **kwargs):
        ref = self._capture(run_id, "tool_input", {
            "input_str": input_str,
            "structured_input": json_safe(kwargs.get("inputs")),
        }, "input_trace_id")
        super().on_tool_start(
            serialized, input_str, run_id=run_id,
            parent_run_id=parent_run_id, name=name, **kwargs
        )
        with self._lock:
            node = self.nodes.get(str(run_id))
            if node is not None and ref is not None:
                node["input_trace_id"] = ref

    def on_tool_end(self, output, *, run_id, **kwargs):
        super().on_tool_end(output, run_id=run_id, **kwargs)
        self._capture(run_id, "tool_output", {"output": record_message(output) if hasattr(output, "content") else json_safe(output)}, "output_trace_id")

    def on_tool_error(self, error, *, run_id, **kwargs):
        super().on_tool_error(error, run_id=run_id, **kwargs)
        self._capture(run_id, "tool_error", {"error": str(error)}, "output_trace_id")

    def export(self):
        raw = super().export()
        # Filename only; use explicit trace_path when exporting/moving graph JSON.
        raw["trace_store"] = {"format": "jsonl", "schema_version": 1,
                              "filename": self.trace_path.name}
        return raw

    def close_traces(self):
        self._trace_store.close()

    def trace_summary(self):
        with self._lock:
            return {
                "path": str(self.trace_path),
                "records_written": self._trace_store.records_written,
                "capture_errors": list(self.trace_errors),
            }
