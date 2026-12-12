"""Capture-only incremental IntelliRouter features during LangGraph model callbacks.

No routing policy or model selection. Opt-in. A shared instance lives for ONE task
execution, receives each actual pre-inference prompt and completed LLM output,
and stores feature-only records and two 384-dim vectors.

Uses the same event cleaning, event embedding cache, H2 weights and Stage-A
features as Notebook 07. History visibility comes ONLY from the current prompt,
not the full recorded graph. All prior events must have been registered from an
earlier callback with an availability timestamp STRICTLY earlier than the
current inference boundary. Missing history is reported, never invented.

Intended research-stage runtime instrumentation: graph-feature extraction still
scans a same-trial tool-input trace for exact-repeat features. Measure overhead.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
from threading import RLock
from time import perf_counter_ns
from typing import Any

import numpy as np

try:
    from .branch_conversation_history import build_branch_history
    from .history_identity import message_id, resolve_history_bundle
    from .graph_routing_features import extract_graph_routing_features
    from .intellirouter_incremental_embeddings import EventEmbeddingCache, _l2_normalize
    from .intellirouter_incremental_history import clean_text, format_request_arguments, message_fingerprint, llm_output_events
except ImportError:
    from branch_conversation_history import build_branch_history
    from history_identity import message_id, resolve_history_bundle
    from graph_routing_features import extract_graph_routing_features
    from intellirouter_incremental_embeddings import EventEmbeddingCache, _l2_normalize
    from intellirouter_incremental_history import clean_text, format_request_arguments, message_fingerprint, llm_output_events


FEATURE_COLUMNS = (
    "trigger_type", "history_event_count", "previous_same_scope_inferences",
    "delegation_depth", "active_sibling_delegations",
    "newly_visible_tool_results_in_scope", "distinct_new_producer_branches",
    "distinct_visible_producer_branches", "recent_execution_errors_last_5",
    "failed_visible_dependency_results", "equivalent_repeat_count_in_scope",
)

# Diagnostics only. Never read by the SLM/LLM routing policy.
# The ten columns match the offline Notebook-07 timing vocabulary.
LATENCY_COLUMNS = (
    "trigger_encode_ms", "trigger_event_normalize_ms",
    "preceding_output_encode_ms", "history_lookup_ms",
    "history_similarity_ms", "history_weight_ms", "history_pool_ms",
    "history_normalize_ms", "history_aggregation_ms", "routing_feature_ms",
)


def _ms(t0: int) -> float:
    return (perf_counter_ns() - t0) / 1e6


def _time(value: str) -> datetime:
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("Expected timezone-aware decision/event time")
    return dt


def _parts_for_trigger(message: dict) -> list[tuple[str, str, Any]]:
    """Mirror Notebook-07 trigger semantics; reuse canonical request formatting."""
    role = str(message.get("role") or message.get("type") or "").lower()
    content = clean_text(message.get("content"))
    if role in ("human", "user", "humanmessage"):
        return [("Instruction", "Instruction: " + content, None)] if content else []
    if role in ("tool", "toolmessage"):
        return [("Result", "Result: " + content, None)] if content else [("Result", "Result: [empty]", None)]
    if role in ("ai", "assistant", "aimessage"):
        return llm_output_events({**message, "type": "ai"})
    if role in ("system", "systemmessage"):
        return []
    raise ValueError(f"Unrecognized current-trigger role {role!r}")


class CaptureOnlyRuntime:
    """One stateful recorder per MACS workflow/trial (share across agents)."""

    def __init__(self, *, encoder: Any, output_dir: str | Path,
                 model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
                 model_revision: str | None = None, device: str = "cpu",
                 temperature: float = 0.20, top_k: int | None = None,
                 cache_dir: str | Path | None = None):
        if temperature <= 0 or (top_k is not None and top_k <= 0):
            raise ValueError("temperature must be >0; top_k must be positive or None")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temperature, self.top_k = float(temperature), top_k
        self.cache = EventEmbeddingCache(
            encoder, Path(cache_dir or (self.output_dir / "cache")),
            model_id=model_id, model_revision=model_revision, device=device,
        )
        self._lock = RLock()
        self._registry = defaultdict(list)  # prompt-message fingerprint -> provenance bundles
        self._calls: dict[str, dict] = {}
        self._sequence = 0
        self._workflow_id: str | None = None
        self._csv_path = self.output_dir / "inference_features.csv"
        self._log_path = self.output_dir / "capture_records.jsonl"
        self._event_path = self.output_dir / "registered_events.jsonl"
        self._error_path = self.output_dir / "capture_errors.jsonl"
        self._confidence_path = self.output_dir / "model_confidence.csv"
        self._confidence_logged = set()
        self._timings_path = self.output_dir / "inference_embedding_timings.csv"
        self._timings_headers = (
            "capture_order", "inference_id", "workflow_id", "agent_id", "as_of",
            *LATENCY_COLUMNS,
        )
        # Each completed model output's *neural encode* time is attributed once,
        # to the first subsequent captured inference that could have observed it.
        # Output encoding happens in on_inference_end, not during routing.
        self._pending_output_encodes: list[dict] = []
        self._completed_output_encode_ms = 0.0
        self._headers = ["capture_order", "inference_id", "workflow_id", "agent_id",
                         "as_of", "history_complete", "missing_history_messages",
                         "ambiguous_history_messages", "trigger_event_count",
                         "trigger_ms", "history_ms", "stage_a_ms", "capture_ms",
                         *FEATURE_COLUMNS]

    def _append_json(self, path: Path, item: dict) -> None:
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")

    def log_error(self, stage: str, inference_id: str, exc: Exception) -> None:
        with self._lock:
            self._append_json(self._error_path, {
                "stage": stage, "inference_id": inference_id,
                "error_type": type(exc).__name__, "error": str(exc),
            })

    def _register(self, message: dict, parts: list[tuple[str, str, Any]], *,
                  source: str, inference_id: str, agent: str, scope: str | None,
                  available_at: str, position: int | None) -> tuple[list[str], list[np.ndarray], list[dict]]:
        key = message_fingerprint(message)
        bundle_index = len(self._registry[key]) + 1
        bundle_id = f"{source}:{inference_id}:{position if position is not None else 'output'}:{bundle_index}"
        events: list[str] = []
        vectors: list[np.ndarray] = []
        operations: list[dict] = []
        event_text_hashes: list[str] = []
        for j, (kind, text, tool_call) in enumerate(parts, 1):
            if not text.strip():
                continue
            event_id = f"{bundle_id}:{j}"
            event = {
                "event_id": event_id, "embedding_text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "source": source, "event_type": kind,
            }
            vec, op = self.cache.get(event, phase=source, call=None)
            if op["chunks_if_new"] > 1:
                print(f"[EMBEDDING] {kind} | {op['tokens_if_new']} original tokens | "
                      f"{op['chunks_if_new']} chunks | {op['encode_ms']:.2f} ms", flush=True)
            events.append(event_id)
            event_text_hashes.append(event["text_sha256"])
            vectors.append(vec)
            operations.append(op)
            self._append_json(self._event_path, {
                "event_id": event_id, "inference_id": inference_id,
                "available_at": available_at, "source": source, "event_type": kind,
                "message_key": key, "text_sha256": event["text_sha256"],
                "message_id": message_id(message),
                "cache_status": op["cache_status"],
                "tokens_if_new": op["tokens_if_new"],
                "chunks_if_new": op["chunks_if_new"],
                "tokenize_ms": op["tokenize_ms"],
                "encode_ms": op["encode_ms"], "total_ms": op["total_ms"],
            })
        # An observed empty AI output has provenance but no semantic event.
        empty_ai = (source == "llm_output" and str(message.get("type") or "").lower() == "ai"
                    and not clean_text(message.get("content"))
                    and not message.get("tool_calls") and not message.get("invalid_tool_calls"))
        if events or empty_ai:
            self._registry[key].append({
                "bundle_id": bundle_id, "message_key": key,
                "message_id": message_id(message),
                "event_text_hashes": event_text_hashes,
                "inference_id": inference_id, "agent": agent, "scope": scope,
                "available_at": available_at,
                "event_ids": events, "vectors": vectors,
            })
        return events, vectors, operations

    def on_inference_start(self, *, graph_before: dict, context: dict,
                           input_messages: list[dict], trace_path: str | Path | None = None,
                           input_recorded_at: str | None = None) -> dict:
        """Capture feature vectors/metadata at model-start callback, no backend selection.

        graph_before must NOT contain current inference node. Incoming messages
        must be the exact messages supplied to the model invocation.
        """
        started = perf_counter_ns()
        decision = context["decision"]
        rid = str(decision["inference_id"])
        timestamp = str(decision["as_of"])
        if input_recorded_at and _time(input_recorded_at) > _time(timestamp):
            raise ValueError("Input trace is newer than the decision boundary")
        if not isinstance(input_messages, list) or not all(isinstance(m, dict) for m in input_messages):
            raise ValueError("Expected one list of serialized input messages")
        before = dict(graph_before)
        before["snapshot_metadata"] = {
            "phase": "before", "inference_run_id": rid,
            "router_decision_context": context,
            "call_number": 0,  # diagnostic placeholder; not used for ordering
        }
        input_record = {
            "direction": "llm_input", "trace_id": context["context"]["input_trace_ref"],
            "run_id": rid, "recorded_at": input_recorded_at or timestamp,
            "payload": {"messages": input_messages, "batched": False},
        }
        annotated = build_branch_history(before, input_record)
        # Compute Stage A from a frozen pre-inference graph. Exact-repeat lookup
        # currently scans the same-trial trace; runtime optimization is future work.
        t_stage = perf_counter_ns()
        stage_a = extract_graph_routing_features(before, context, trace_path=trace_path)
        stage_a_ms = _ms(t_stage)
        gs = context.get("graph_state") or {}
        agent = context["work_item"]["agent_id"]
        scope = str(decision.get("work_item_id") or "")

        with self._lock:
            if self._workflow_id is not None and self._workflow_id != str(decision["workflow_id"]):
                raise ValueError("Runtime recorder cannot mix separate workflows; instantiate per trial")
            if rid in self._calls:
                raise ValueError(f"Duplicate capture for inference {rid}")
            self._workflow_id = str(decision["workflow_id"])
            self._sequence += 1
            capture_order = self._sequence
            # Measurement attribution only. Outputs were encoded in earlier
            # on_inference_end callbacks, and MUST be before this decision time.
            # We consume the entries only after both CSV records are saved.
            eligible_output_encodes = [
                op for op in self._pending_output_encodes
                if _time(op["available_at"]) < _time(timestamp)
            ]
            preceding_output_encode_ms = sum(
                op["encode_ms"] for op in eligible_output_encodes
            )
            # Step 1: only exact prior prompt-visible history. Do not use
            # current trigger, unseen siblings, or unregistered raw history.
            selected = set()
            historical_vectors: list[np.ndarray] = []
            hist_event_ids: list[str] = []
            missing: list[int] = []
            ambiguous: list[int] = []
            t_lookup = perf_counter_ns()
            for message in annotated["messages"]:
                if message["section"] != "prior_visible_history":
                    continue
                candidates = [b for b in self._registry.get(message_fingerprint(message), [])
                              if b["bundle_id"] not in selected
                              and b["inference_id"] != rid
                              and _time(b["available_at"]) < _time(timestamp)]
                bundle, match_status = resolve_history_bundle(
                    message, candidates, agent=agent, scope=scope,
                )
                if bundle is None:
                    missing.append(message["position"])
                    continue
                if match_status == "ambiguous":
                    ambiguous.append(message["position"])
                selected.add(bundle["bundle_id"])
                historical_vectors.extend(bundle["vectors"])
                hist_event_ids.extend(bundle["event_ids"])
            history_lookup_ms = _ms(t_lookup)
            # Step 2: embed current triggers exactly once, AFTER resolving history.
            t_trigger = perf_counter_ns()
            current_vectors: list[np.ndarray] = []
            trigger_ids: list[str] = []
            trigger_ops: list[dict] = []
            for message in annotated["messages"]:
                if message["section"] != "current_trigger":
                    continue
                events, vectors, operations = self._register(
                    message, _parts_for_trigger(message), source="trigger",
                    inference_id=rid, agent=agent, scope=scope,
                    available_at=timestamp, position=message["position"],
                )
                trigger_ids.extend(events)
                current_vectors.extend(vectors)
                trigger_ops.extend(operations)
            if not current_vectors:
                raise ValueError(f"No current trigger events for {rid}")
            trigger_vector, _, _ = _l2_normalize(
                np.mean(np.stack(current_vectors).astype(np.float64), axis=0)
            )
            trigger_ms = _ms(t_trigger)
            trigger_encode_ms = sum(op["encode_ms"] for op in trigger_ops)
            trigger_event_normalize_ms = sum(
                op["event_normalize_ms"] for op in trigger_ops
            )
            # Step 3: same H2 similarity-softmax weighting as offline module.
            t_hist = perf_counter_ns()
            relevance = []
            history_similarity_ms = history_weight_ms = 0.0
            history_pool_ms = history_normalize_ms = 0.0
            if historical_vectors:
                hist_mat = np.stack(historical_vectors).astype(np.float64)
                t_similarity = perf_counter_ns()
                sim = hist_mat @ trigger_vector.astype(np.float64)
                history_similarity_ms = _ms(t_similarity)
                t_weight = perf_counter_ns()
                active = np.arange(len(hist_event_ids))
                if self.top_k is not None and len(active) > self.top_k:
                    active = np.sort(np.argsort(-sim, kind="stable")[:self.top_k])
                logits = sim[active] / self.temperature
                logits -= logits.max()
                weights = np.exp(logits)
                weights /= weights.sum()
                history_weight_ms = _ms(t_weight)
                t_pool = perf_counter_ns()
                pooled = weights @ hist_mat[active]
                history_pool_ms = _ms(t_pool)
                history_vector, history_normalize_ms, _ = _l2_normalize(pooled)
                full_weights = np.zeros(len(hist_event_ids), dtype=float)
                full_weights[active] = weights
                relevance = [
                    {"event_id": eid, "similarity": float(sim[i]),
                     "weight": float(full_weights[i])}
                    for i, eid in enumerate(hist_event_ids)
                ]
            else:
                history_vector = np.zeros(self.cache.dimension, dtype=np.float32)
            history_ms = _ms(t_hist)
            history_aggregation_ms = (
                history_lookup_ms + history_similarity_ms + history_weight_ms
                + history_pool_ms + history_normalize_ms
            )
            # Current decision's feature cost, excluding completed-output
            # embedding (which ran earlier in on_inference_end).
            routing_feature_ms = trigger_ms + history_aggregation_ms
            latency_row = {
                "capture_order": capture_order,
                "inference_id": rid,
                "workflow_id": decision["workflow_id"],
                "agent_id": agent,
                "as_of": timestamp,
                "trigger_encode_ms": trigger_encode_ms,
                "trigger_event_normalize_ms": trigger_event_normalize_ms,
                "preceding_output_encode_ms": preceding_output_encode_ms,
                "history_lookup_ms": history_lookup_ms,
                "history_similarity_ms": history_similarity_ms,
                "history_weight_ms": history_weight_ms,
                "history_pool_ms": history_pool_ms,
                "history_normalize_ms": history_normalize_ms,
                "history_aggregation_ms": history_aggregation_ms,
                "routing_feature_ms": routing_feature_ms,
            }
            complete = not missing and not ambiguous
            features = {
                "trigger_type": context["trigger"]["type"],
                "history_event_count": len(hist_event_ids) if complete else None,
                "previous_same_scope_inferences": gs.get("previous_same_scope_inferences"),
                "delegation_depth": gs.get("delegation_depth"),
                "active_sibling_delegations": gs.get("active_sibling_delegations"),
                "newly_visible_tool_results_in_scope": gs.get("newly_visible_tool_results_in_scope"),
                "distinct_new_producer_branches": stage_a.get("distinct_new_producer_branches"),
                "distinct_visible_producer_branches": stage_a.get("distinct_visible_producer_branches"),
                "recent_execution_errors_last_5": stage_a.get("recent_execution_errors_last_5"),
                "failed_visible_dependency_results": stage_a.get("failed_visible_dependency_results"),
                "equivalent_repeat_count_in_scope": stage_a.get("equivalent_repeat_count_in_scope"),
            }
            metadata = {
                "capture_order": capture_order, "inference_id": rid,
                "workflow_id": decision["workflow_id"], "agent_id": agent,
                "as_of": timestamp, "trigger_event_ids": trigger_ids,
                "history_event_ids": hist_event_ids,
                "history_complete": complete, "missing_history_messages": missing,
                "ambiguous_history_messages": ambiguous,
                "history_relevance": relevance, "features": features,
                "stage_a_details": {k: stage_a.get(k) for k in (
                    "exact_input_coverage", "exact_input_expected",
                    "inferred_retry_after_error_count_in_scope", "explicit_retry_count_in_scope")},
                "timings_ms": {"trigger": trigger_ms, "history": history_ms,
                               "stage_a": stage_a_ms, "capture_total": _ms(started)},
            }
            vectors_path = self.output_dir / "vectors" / (rid + ".npz")
            vectors_path.parent.mkdir(exist_ok=True)
            np.savez(vectors_path, trigger=trigger_vector, history=history_vector)
            metadata["vectors_file"] = str(vectors_path.relative_to(self.output_dir))
            self._append_json(self._log_path, metadata)
            row = {
                "capture_order": capture_order, "inference_id": rid,
                "workflow_id": decision["workflow_id"], "agent_id": agent,
                "as_of": timestamp, "history_complete": complete,
                "missing_history_messages": len(missing),
                "ambiguous_history_messages": len(ambiguous),
                "trigger_event_count": len(trigger_ids),
                "trigger_ms": trigger_ms, "history_ms": history_ms,
                "stage_a_ms": stage_a_ms, "capture_ms": _ms(started),
                **features,
            }
            fresh = not self._csv_path.exists()
            with self._csv_path.open("a", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=self._headers)
                if fresh:
                    writer.writeheader()
                writer.writerow(row)
            new_timing_csv = not self._timings_path.exists()
            with self._timings_path.open("a", encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=self._timings_headers)
                if new_timing_csv:
                    writer.writeheader()
                writer.writerow(latency_row)
            # Only consume previously encoded outputs after successful capture.
            eligible_ids = {id(op) for op in eligible_output_encodes}
            self._pending_output_encodes = [
                op for op in self._pending_output_encodes if id(op) not in eligible_ids
            ]
            self._calls[rid] = {"capture_order": capture_order, "agent": agent,
                                "scope": scope, "as_of": timestamp,
                                "features": features, "vectors_file": str(vectors_path)}
            return metadata

    def on_inference_end(self, *, inference_id: str, message: dict,
                         available_at: str) -> list[str]:
        """Register only completed AI output for *future* inference inputs."""
        rid = str(inference_id)
        with self._lock:
            call = self._calls.get(rid)
            if call is None:
                raise KeyError(f"Output with no captured start: {rid}")
            if str(message.get("type") or "").lower() != "ai":
                return []
            event_ids, _, operations = self._register(
                message, llm_output_events(message), source="llm_output",
                inference_id=rid, agent=call["agent"], scope=call["scope"],
                available_at=available_at, position=None,
            )
            for op in operations:
                encode_ms = float(op["encode_ms"])
                self._pending_output_encodes.append({
                    "available_at": available_at,
                    "encode_ms": encode_ms,
                    "event_id": op["event_id"],
                })
                self._completed_output_encode_ms += encode_ms
            return event_ids

    def on_model_confidence(self, *, inference_id: str, confidence: dict) -> None:
        """Capture post-execution token logprobs separately from router inputs."""
        fields = (
            "capture_order", "inference_id", "workflow_id", "agent_id", "as_of",
            "backend", "model", "logprobs_requested", "status", "token_count",
            "mean_logprob", "geometric_mean_token_probability",
            "min_token_probability", "sequence_logprob", "confidence_compute_ms",
            "finish_reason", "note",
        )
        with self._lock:
            call = self._calls.get(str(inference_id))
            if str(inference_id) in self._confidence_logged:
                raise ValueError(f"Duplicate confidence record for {inference_id}")
            if call is None:
                raise KeyError(f"Confidence record without captured start: {inference_id}")
            fresh = not self._confidence_path.exists()
            row = {key: confidence.get(key) for key in fields}
            # Preserve authoritative inference and workflow identifiers.
            row.update({
                "capture_order": call.get("capture_order"),
                "inference_id": str(inference_id),
                "workflow_id": self._workflow_id,
                "agent_id": call.get("agent"),
                "as_of": call.get("as_of"),
            })
            with self._confidence_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                if fresh:
                    writer.writeheader()
                writer.writerow(row)
            self._confidence_logged.add(str(inference_id))

    def summary(self) -> dict:
        with self._lock:
            return {
                "inferences": len(self._calls),
                "registered_messages": sum(map(len, self._registry.values())),
                "unique_cached_embeddings_in_memory": len(self.cache.memory),
                "capture_file": str(self._log_path),
                "features_csv": str(self._csv_path),
                "embedding_timings_csv": str(self._timings_path),
                "completed_output_encode_ms": self._completed_output_encode_ms,
                "unattributed_output_encode_ms": sum(
                    op["encode_ms"] for op in self._pending_output_encodes
                ),
            }
