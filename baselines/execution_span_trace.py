import time
from datetime import datetime, timezone
from threading import Lock

from langchain_core.callbacks import BaseCallbackHandler


class ExecutionSpanTrace(BaseCallbackHandler):
    """Capture LangGraph/LangChain chain and tool spans."""

    run_inline = True

    def __init__(self):
        super().__init__()

        self.spans = []
        self._active = {}
        self._lock = Lock()

    def _start(self, kind, run_id, parent_run_id, name):
        span = {
            "run_id": str(run_id),
            "parent_run_id": (
                str(parent_run_id) if parent_run_id else None
            ),
            "kind": kind,
            "name": name,
            "start_time_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "running",
            "_start_perf": time.perf_counter(),
        }

        with self._lock:
            self._active[str(run_id)] = span
            self.spans.append(span)

    def _finish(self, run_id, status, error=None):
        with self._lock:
            span = self._active.pop(str(run_id), None)

            if span is None:
                return

            span["duration_ms"] = round(
                (time.perf_counter() -
                 span.pop("_start_perf")) * 1000,
                2,
            )
            span["status"] = status

            if error is not None:
                span["error"] = str(error)

    def on_chain_start(
        self, serialized, inputs, *,
        run_id, parent_run_id=None,
        name=None, **kwargs
    ):
        chain_name = (
            name
            or (serialized or {}).get("name")
            or "chain"
        )

        self._start(
            "chain", run_id, parent_run_id, chain_name
        )

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._finish(run_id, "success")

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "error", error)

    def on_tool_start(
        self, serialized, input_str, *,
        run_id, parent_run_id=None,
        name=None, **kwargs
    ):
        tool_name = (
            name
            or (serialized or {}).get("name")
            or "tool"
        )

        self._start(
            "tool", run_id, parent_run_id, tool_name
        )

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, "success")

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "error", error)