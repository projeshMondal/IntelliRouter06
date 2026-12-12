import time
from datetime import datetime, timezone
from threading import Lock

from langchain_core.callbacks import BaseCallbackHandler


class InferenceTrace(BaseCallbackHandler):
    """Records individual agent LLM calls."""

    run_inline = True

    def __init__(self):
        super().__init__()
        self.events = []
        self._active = {}
        self._lock = Lock()

    def on_chat_model_start(
        self, serialized, messages, *,
        run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        event = {
            "run_id": str(run_id),
            "parent_run_id": (
                str(parent_run_id) if parent_run_id else None
            ),
            "agent_id": (metadata or {}).get("agent_id", "unknown"),
            "start_time_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "input_messages": len(messages[0]) if messages else 0,
            "_start_perf": time.perf_counter(),
        }

        with self._lock:
            self._active[str(run_id)] = event

    def on_llm_end(self, response, *, run_id, **kwargs):
        with self._lock:
            event = self._active.pop(str(run_id), None)

        if event is None:
            return

        generation = response.generations[0][0]
        message = getattr(generation, "message", None)

        usage = getattr(message, "usage_metadata", None) or {}
        response_meta = getattr(
            message, "response_metadata", None
        ) or {}

        event["latency_ms"] = round(
            (time.perf_counter() - event.pop("_start_perf")) * 1000,
            2
        )
        event["model"] = (
            response_meta.get("model_name")
            or response_meta.get("model")
            or "gemini-2.5-flash"
        )
        event["input_tokens"] = usage.get("input_tokens")
        event["output_tokens"] = usage.get("output_tokens")
        event["total_tokens"] = usage.get("total_tokens")
        event["tool_calls_requested"] = [
            call.get("name")
            for call in (getattr(message, "tool_calls", None) or [])
        ]
        event["status"] = "success"

        with self._lock:
            self.events.append(event)

    def on_llm_error(self, error, *, run_id, **kwargs):
        with self._lock:
            event = self._active.pop(str(run_id), None)

        if event is None:
            return

        event["latency_ms"] = round(
            (time.perf_counter() - event.pop("_start_perf")) * 1000,
            2
        )
        event["status"] = "error"
        event["error"] = str(error)

        with self._lock:
            self.events.append(event)