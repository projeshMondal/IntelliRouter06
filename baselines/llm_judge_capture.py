"""Non-blocking per-inference OpenAI-judge capture for MACS LangGraph callbacks.

The evaluator cannot influence the agent response or per-inference router decision.
Call flush() AFTER the benchmark to persist and collect all completed judgments.
"""
from __future__ import annotations

import csv
import json
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path
from threading import RLock
from typing import Any


CSV_FIELDS = (
    "inference_id", "workflow_id", "agent_id", "backend", "model",
    "judge_model", "judge_prompt_version", "judge_status", "judge_quality_score",
    "requirement_adherence", "action_correctness", "grounding",
    "step_progress", "critical_error", "tool_execution_status", "judge_raw_score",
    "rule_check_status", "rule_issues",
    "judge_reason", "judge_context_truncated", "judge_latency_ms",
    "judge_input_tokens", "judge_cached_input_tokens", "judge_output_tokens",
    "judge_cost_usd", "judge_error_type",
)


class LLMJudgeCapture:
    """A capture instance is shared by all agents of one experiment.

    Output collection runs in a small bounded worker pool, not the LangGraph
    model callback. Future quality scores are never injected into the router.
    """

    def __init__(self, *, judge: Any, output_dir: str | Path, max_workers: int = 2):
        if max_workers < 1:
            raise ValueError("max_workers must be >= 1")
        self.judge = judge
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / "llm_judge.csv"
        self.jsonl_path = self.output_dir / "llm_judge_details.jsonl"
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="llm-judge")
        self._lock = RLock()
        self._prompts: dict[str, dict] = {}
        self._futures: dict[str, Future] = {}
        self._written: set[str] = set()
        self._closed = False
        self._status_counts: dict[str, int] = {}

    def on_inference_start(self, *, inference_id: str, workflow_id: str,
                           agent_id: str, input_messages: list[dict],
                           work_context: dict | None, tools: Any = None) -> None:
        rid = str(inference_id)
        with self._lock:
            if self._closed:
                raise RuntimeError("Judge capture was already flushed/closed")
            if rid in self._prompts or rid in self._futures or rid in self._written:
                raise ValueError(f"Duplicate judge start: {rid}")
            self._prompts[rid] = {
                "workflow_id": str(workflow_id), "agent_id": str(agent_id),
                "input_messages": input_messages, "work_context": work_context,
                "tools": tools,
            }

    # INTELLIROUTER_V21_PAIRED_V1 — safe access by the adapter before the on_llm_end callback.
    def peek(self, *, inference_id: str) -> dict | None:
        from copy import deepcopy
        with self._lock:
            details = self._prompts.get(str(inference_id))
            return deepcopy(details) if details is not None else None

    def update_available_tools(self, *, inference_id: str, tools: Any) -> None:
        """The model adapter sees the *exact* bound schemas sent to the API.

        Called after on_chat_model_start and before on_llm_end. Does not
        replace a known schema with None and does not modify the workflow.
        """
        if tools is None:
            return
        from copy import deepcopy
        with self._lock:
            details = self._prompts.get(str(inference_id))
            if details is not None:
                details["tools"] = deepcopy(tools)

    def on_inference_end(self, *, inference_id: str, message: dict,
                         backend: str | None, model: str | None) -> None:
        rid = str(inference_id)
        with self._lock:
            if rid not in self._prompts:
                raise KeyError(f"Judge end without start: {rid}")
            details = self._prompts.pop(rid)
            if rid in self._futures or self._closed:
                raise ValueError(f"Judge already submitted or closed: {rid}")
            self._futures[rid] = self._pool.submit(
                self._evaluate_and_save, rid, details, message, backend, model,
            )

    def on_inference_error(self, *, inference_id: str) -> None:
        """An agent model error has no output to judge; save a null-score row."""
        rid = str(inference_id)
        with self._lock:
            details = self._prompts.pop(rid, None)
        if details is not None:
            self._write_row({
                "inference_id": rid, "workflow_id": details["workflow_id"],
                "agent_id": details["agent_id"], "judge_status": "model_error",
                "judge_model": self.judge.config.model,
            })

    def _evaluate_and_save(self, rid: str, details: dict, message: dict,
                           backend: str | None, model: str | None) -> None:
        common = {
            "inference_id": rid,
            "workflow_id": details["workflow_id"],
            "agent_id": details["agent_id"],
            "backend": backend, "model": model,
            "judge_model": self.judge.config.model,
        }
        try:
            output = self.judge.evaluate(
                input_messages=details["input_messages"],
                output_message=message,
                work_context=details["work_context"],
                tools=details["tools"],
            )
            row = {**common, **output}
        except Exception as exc:
            row = {
                **common, "judge_status": "error", "judge_quality_score": None,
                "judge_error_type": type(exc).__name__,
            }
        self._write_row(row)

    def _write_row(self, row: dict) -> None:
        rid = str(row["inference_id"])
        with self._lock:
            if rid in self._written:
                raise ValueError(f"Duplicate judge result for {rid}")
            fresh = not self.csv_path.exists()
            with self.csv_path.open("a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
                if fresh:
                    writer.writeheader()
                writer.writerow({key: row.get(key) for key in CSV_FIELDS})
            # No full prompts or tool results here: they are already in I/O traces.
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"schema_version": 1, **row},
                                   ensure_ascii=False, allow_nan=False) + "\n")
            self._written.add(rid)
            status = str(row.get("judge_status", "unknown"))
            self._status_counts[status] = self._status_counts.get(status, 0) + 1

    def flush(self) -> dict:
        """Wait for submitted judgments; close pool; expose accurate counts.

        This must be invoked once after benchmark.run(), including on failures.
        Never use this on the agent's critical path.
        """
        with self._lock:
            if self._closed:
                return self.summary()
            self._closed = True
            futures = list(self._futures.values())
        for future in futures:
            future.result()  # Includes file I/O; unexpected errors must be visible.
        self._pool.shutdown(wait=True)
        return self.summary()

    def summary(self) -> dict:
        with self._lock:
            return {
                "submitted": len(self._futures), "recorded": len(self._written),
                "unmatched_starts": len(self._prompts),
                "status_counts": dict(self._status_counts),
                "csv": str(self.csv_path), "details": str(self.jsonl_path),
            }
