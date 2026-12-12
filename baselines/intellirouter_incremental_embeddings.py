"""IntelliRouter05 -- offline incremental embeddings of validated event replay.

Input (read-only): routing_text/event_replay/event_store.jsonl and the
call_NNN_history_event_refs.json manifests. No raw-history re-embedding,
no MACS/MASEval reruns, no graph or trace changes.

Default: SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').
A supplied encoder with encode(), tokenizer and max_seq_length is supported
for fast unit tests. The encoder is loaded *outside* the timed run so model
startup is not mistaken for per-event inference latency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from uuid import uuid4
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

try:
    from .embedding_chunking_v2 import POLICY as EMBEDDING_POLICY, chunks_for_model
except ImportError:
    from embedding_chunking_v2 import POLICY as EMBEDDING_POLICY, chunks_for_model

FORMAT_VERSION = "intellirouter-event-h2-v2-220"
MODEL_DEFAULT = "sentence-transformers/all-MiniLM-L6-v2"


def ms(start_ns: int) -> float:
    return (perf_counter_ns() - start_ns) / 1_000_000.0


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _l2_normalize(vector: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return (float32 unit vector, time_ms, pre-normalization norm)."""
    t = perf_counter_ns()
    v = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:
        v = v / norm
    else:
        v = np.zeros_like(v)
    result = v.astype(np.float32)
    return result, ms(t), norm


def _parse_time(value: str) -> datetime:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError(f"Timezone required: {value}")
    return dt


def _chunks_for_model(text: str, encoder: Any) -> tuple[list[str], list[int], float, int]:
    """Use the uniform, verified 220-content-token policy."""
    return chunks_for_model(text, encoder)


class EventEmbeddingCache:
    """Deduplicate by (cleaned text hash, encoder configuration), not event ID."""

    def __init__(self, encoder: Any, root: Path, *, model_id: str,
                 model_revision: str | None, device: str, pooling: str = "token-weighted-chunks-v2-actual"):
        self.encoder = encoder
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.vectors_dir = self.root / "vectors"
        self.vectors_dir.mkdir(parents=True, exist_ok=True)
        dimension_fn = getattr(encoder, "get_embedding_dimension", None)
        if dimension_fn is None:
            dimension_fn = encoder.get_sentence_embedding_dimension
        self.dimension = int(dimension_fn())
        self.max_seq_length = int(getattr(encoder, "max_seq_length"))
        self.signature = {
            "format_version": FORMAT_VERSION,
            "chunking_policy": dict(EMBEDDING_POLICY),
            "model_id": model_id,
            "model_revision": model_revision,
            "device": device,
            "pooling": pooling,
            "max_seq_length": self.max_seq_length,
            "dimension": self.dimension,
            "unit_normalized": True,
        }
        self.namespace = _sha(json.dumps(self.signature, sort_keys=True))[:20]
        self.directory = self.vectors_dir / self.namespace
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "cache_config.json").write_text(
            json.dumps(self.signature, indent=2), encoding="utf-8"
        )
        self.memory: dict[str, np.ndarray] = {}
        self.embedding_operations: list[dict] = []
        self.chunk_operations: list[dict] = []

    def _cache_path(self, text_hash: str) -> Path:
        return self.directory / f"{text_hash}.npy"

    def get(self, event: dict, *, phase: str, call: int | None) -> tuple[np.ndarray, dict]:
        """Encode once, retrieve on subsequent uses, log every registration/lookup."""
        started = perf_counter_ns()
        text = event["embedding_text"]
        event_id = event["event_id"]
        digest = event["text_sha256"]
        if _sha(text) != digest:
            raise ValueError(f"Cleaned text/hash mismatch for {event_id}")
        t = perf_counter_ns()
        vector = self.memory.get(digest)
        lookup_ms = ms(t)
        cache_status = "memory" if vector is not None else "new"
        chunks_count, token_count = 0, 0
        tokenizer_ms = encode_ms = normalization_ms = io_ms = 0.0
        pre_norm = None
        if vector is None:
            path = self._cache_path(digest)
            if path.is_file():
                t = perf_counter_ns()
                vector = np.load(path, allow_pickle=False)
                io_ms = ms(t)
                if vector.shape != (self.dimension,) or not np.all(np.isfinite(vector)):
                    raise ValueError(f"Invalid cached embedding at {path}")
                if not np.isclose(np.linalg.norm(vector), 1.0, atol=1e-3):
                    raise ValueError(f"Non-unit cached embedding at {path}")
                vector = vector.astype(np.float32)
                cache_status = "disk"
            else:
                chunks, lengths, tokenizer_ms, token_count = _chunks_for_model(text, self.encoder)
                chunks_count = len(chunks)
                vectors = []
                for i, chunk in enumerate(chunks, 1):
                    t = perf_counter_ns()
                    arr = np.asarray(self.encoder.encode(
                        chunk, convert_to_numpy=True,
                        normalize_embeddings=False, show_progress_bar=False
                    ), dtype=np.float32).reshape(-1)
                    dt = ms(t)
                    if arr.shape != (self.dimension,) or not np.all(np.isfinite(arr)):
                        raise ValueError(f"Unexpected encoder output for {event_id} chunk {i}")
                    encode_ms += dt
                    vectors.append(arr)
                    self.chunk_operations.append({
                        "call": call, "phase": phase, "event_id": event_id,
                        "text_sha256": digest, "chunk": i,
                        "tokens": lengths[i - 1], "encode_ms": dt,
                    })
                # Token-weighted mean avoids losing the remainder of long events.
                t = perf_counter_ns()
                pooled = np.average(
                    np.stack(vectors, axis=0).astype(np.float64),
                    axis=0, weights=np.asarray(lengths, dtype=np.float64)
                )
                vector, normalization_ms, pre_norm = _l2_normalize(pooled)
                if pre_norm <= 1e-12:
                    raise ValueError(f"Zero vector for event {event_id}")
                t_io = perf_counter_ns()
                np.save(path, vector, allow_pickle=False)
                io_ms = ms(t_io)
                cache_status = "new"
            self.memory[digest] = vector

        record = {
            "call": call, "phase": phase, "event_id": event_id,
            "source": event["source"], "event_type": event["event_type"],
            "text_sha256": digest, "cache_status": cache_status,
            "tokens_if_new": token_count, "chunks_if_new": chunks_count,
            "lookup_ms": lookup_ms, "tokenize_ms": tokenizer_ms,
            "encode_ms": encode_ms, "event_normalize_ms": normalization_ms,
            "disk_io_ms": io_ms, "total_ms": ms(started),
        }
        self.embedding_operations.append(record)
        return vector, record


def generate_incremental_embeddings(
    history_dir: str | Path,
    *,
    encoder: Any,
    model_id: str = MODEL_DEFAULT,
    model_revision: str | None = None,
    device: str = "cpu",
    temperature: float = 0.20,
    top_k: int | None = None,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> tuple[Path, list[dict]]:
    """Generate current-trigger E_t and branch-visible H2 history H_t.

    Original prompt history is NOT read; only the validated event refs are.
    The output/trigger event stream is registered in timestamp order. Each
    unique text is embedded at most once per cache namespace, with persistent
    reuse across notebook reruns.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive or None")
    history_dir = Path(history_dir)
    replay = history_dir / "routing_text" / "event_replay"
    base = history_dir / "routing_text" / "event_embeddings"
    # Preserve every experiment's timing logs while sharing cached vectors.
    if output_dir is None:
        label = datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        output = base / "runs" / f"{label}_{uuid4().hex[:6]}"
    else:
        output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    persistent_cache = Path(cache_dir) if cache_dir else base / "cache"
    store_file = replay / "event_store.jsonl"
    if not store_file.is_file():
        raise FileNotFoundError(f"Run the event replay stage first: {store_file}")
    events = [json.loads(line) for line in store_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {e["event_id"]: e for e in events}
    if len(by_id) != len(events):
        raise ValueError("Duplicate event IDs in replay store")
    calls: dict[int, list[dict]] = {}
    outputs: list[dict] = []
    for e in events:
        if e["source"] == "trigger":
            calls.setdefault(int(e["source_call"]), []).append(e)
        elif e["source"] == "llm_output":
            outputs.append(e)
        else:
            raise ValueError(f"Unknown event source {e['source']}")
    if not calls:
        raise ValueError("No trigger events in replay store")
    outputs.sort(key=lambda e: (_parse_time(e["available_at"]), e["source_call"], e["event_id"]))
    for trigger_list in calls.values():
        trigger_list.sort(key=lambda e: (int(e["message_position"]), e["event_id"]))

    # Call numbers are identifiers, not a causal clock. Parallel LangGraph
    # callbacks can be numbered in a different order from their recorded start
    # timestamps (e.g., Call 20 may start milliseconds before Call 19).
    # Replay in true start-time order; call number breaks *exact* timestamp ties
    # deterministically. Tied starts cannot see each other's new events.
    starts = sorted(
        ((call, _parse_time(evs[0]["available_at"])) for call, evs in calls.items()),
        key=lambda pair: (pair[1], pair[0]),
    )
    cache = EventEmbeddingCache(encoder, persistent_cache, model_id=model_id,
                                model_revision=model_revision, device=device)
    seen: set[str] = set()
    out_pos = 0
    call_rows: list[dict] = []
    weight_rows: list[dict] = []
    triggers_vectors: list[np.ndarray] = []
    history_vectors: list[np.ndarray] = []

    for processing_rank, (call, started_at) in enumerate(starts, start=1):
        t_call = perf_counter_ns()
        newly_available = []
        while out_pos < len(outputs) and _parse_time(outputs[out_pos]["available_at"]) < started_at:
            e = outputs[out_pos]
            if e["event_id"] in seen:
                raise ValueError("Duplicate output-event registration")
            cache.get(e, phase="outgoing_event", call=call)
            seen.add(e["event_id"])
            newly_available.append(e)
            out_pos += 1

        new_events = calls[call]
        t_trigger = perf_counter_ns()
        current_vectors = []
        for e in new_events:
            if _parse_time(e["available_at"]) != started_at:
                raise ValueError(f"Inconsistent trigger timestamps for call {call}")
            if e["event_id"] in seen:
                raise ValueError("Duplicate trigger event registration")
            vector, _ = cache.get(e, phase="current_trigger", call=call)
            seen.add(e["event_id"])
            current_vectors.append(vector)
        trigger_registration_ms = ms(t_trigger)
        t_pool = perf_counter_ns()
        trigger_pooled = np.mean(np.stack(current_vectors).astype(np.float64), axis=0)
        trigger_pool_ms = ms(t_pool)
        trigger_unit, trigger_norm_ms, _ = _l2_normalize(trigger_pooled)
        if not np.any(trigger_unit):
            raise ValueError(f"Empty trigger embedding for call {call}")

        refs_path = replay / f"call_{call:03d}_history_event_refs.json"
        if not refs_path.is_file():
            raise FileNotFoundError(refs_path)
        refs = json.loads(refs_path.read_text(encoding="utf-8"))
        hist_ids = [eid for r in refs for eid in r["event_ids"]]
        t_lookup = perf_counter_ns()
        history = []
        for eid in hist_ids:
            if eid not in seen:
                raise ValueError(f"History event {eid} not registered before call {call}")
            e = by_id[eid]
            # Numeric call order does NOT imply event order under concurrency.
            # Reject own-event references and any event not causally earlier.
            if int(e["source_call"]) == call:
                raise ValueError(f"Current inference event in history of call {call}: {eid}")
            if _parse_time(e["available_at"]) >= started_at:
                raise ValueError(f"Future/tied event time in history for call {call}: {eid}")
            vector = cache.memory.get(e["text_sha256"])
            if vector is None:
                raise ValueError(f"Cached embedding missing for {eid}")
            history.append(vector)
        history_lookup_ms = ms(t_lookup)

        history_similarity_ms = history_weight_ms = history_pool_ms = history_norm_ms = 0.0
        if history:
            hist_matrix = np.stack(history).astype(np.float64)
            t_sim = perf_counter_ns()
            similarities = hist_matrix @ trigger_unit.astype(np.float64)
            history_similarity_ms = ms(t_sim)
            t_weight = perf_counter_ns()
            active = np.arange(len(hist_ids))
            if top_k is not None and top_k < len(active):
                # Stable top-k: prefer earlier event on equal cosine similarity.
                active = np.sort(np.argsort(-similarities, kind="stable")[:top_k])
            logits = similarities[active] / temperature
            logits -= np.max(logits)
            weights = np.exp(logits)
            weights /= weights.sum()
            history_weight_ms = ms(t_weight)
            t_pool = perf_counter_ns()
            pooled = weights @ hist_matrix[active]
            history_pool_ms = ms(t_pool)
            history_unit, history_norm_ms, history_pre_norm = _l2_normalize(pooled)
            weights_full = np.zeros(len(hist_ids), dtype=float)
            weights_full[active] = weights
            for i, eid in enumerate(hist_ids):
                weight_rows.append({
                    "call": call, "event_order": i + 1, "event_id": eid,
                    "similarity": float(similarities[i]),
                    "weight": float(weights_full[i]),
                    "selected": bool(weights_full[i] > 0),
                })
        else:
            history_unit = np.zeros(cache.dimension, dtype=np.float32)
            history_pre_norm = 0.0

        triggers_vectors.append(trigger_unit)
        history_vectors.append(history_unit)
        related_ops = [r for r in cache.embedding_operations if r["call"] == call]
        trigger_ops = [r for r in related_ops if r["phase"] == "current_trigger"]
        output_ops = [r for r in related_ops if r["phase"] == "outgoing_event"]
        call_rows.append({
            "call": call, "start_time_utc": started_at.isoformat(),
            "replay_processing_rank": processing_rank,
            "trigger_events": len(new_events),
            "new_outgoing_events_available": len(newly_available),
            "history_events": len(hist_ids), "has_history": bool(hist_ids),
            "trigger_newly_encoded_events": sum(r["cache_status"] == "new" for r in trigger_ops),
            "trigger_cache_hits": sum(r["cache_status"] != "new" for r in trigger_ops),
            "history_cached_event_vectors": len(hist_ids),
            "trigger_encode_ms": sum(r["encode_ms"] for r in trigger_ops),
            "trigger_tokenize_ms": sum(r["tokenize_ms"] for r in trigger_ops),
            "trigger_event_normalize_ms": sum(r["event_normalize_ms"] for r in trigger_ops),
            "trigger_registration_ms": trigger_registration_ms,
            "trigger_pool_ms": trigger_pool_ms,
            "trigger_normalize_ms": trigger_norm_ms,
            "preceding_output_encode_ms": sum(r["encode_ms"] for r in output_ops),
            "preceding_output_normalize_ms": sum(r["event_normalize_ms"] for r in output_ops),
            "history_lookup_ms": history_lookup_ms,
            "history_similarity_ms": history_similarity_ms,
            "history_weight_ms": history_weight_ms,
            "history_pool_ms": history_pool_ms,
            "history_normalize_ms": history_norm_ms,
            "history_pre_norm": history_pre_norm,
            "history_post_norm": float(np.linalg.norm(history_unit)),
            "trigger_post_norm": float(np.linalg.norm(trigger_unit)),
            "history_aggregation_ms": (history_lookup_ms + history_similarity_ms + history_weight_ms
                                       + history_pool_ms + history_norm_ms),
            # Does not include outgoing event encoding, which belongs to prior
            # model completions. It is only a replay proxy for routing overhead.
            "routing_feature_ms": (trigger_registration_ms + trigger_pool_ms + trigger_norm_ms
                                   + history_lookup_ms + history_similarity_ms + history_weight_ms
                                   + history_pool_ms + history_norm_ms),
            "offline_processing_ms": ms(t_call),
        })

    # Complete the event embedding registry even for trailing outputs that never
    # became visible in a subsequent inference. These do not affect earlier H_t.
    for e in outputs[out_pos:]:
        cache.get(e, phase="trailing_output", call=None)

    # Replay processed in chronological order. Export in numeric call order for
    # compatibility with Notebook 07 and its original inference indexes; keep
    # processing rank/timestamps in inference_timings.csv for diagnostics.
    by_call_order = sorted(range(len(call_rows)), key=lambda i: call_rows[i]["call"])
    call_rows = [call_rows[i] for i in by_call_order]
    triggers_vectors = [triggers_vectors[i] for i in by_call_order]
    history_vectors = [history_vectors[i] for i in by_call_order]

    # Persist aligned per-inference matrices, without mixing trigger and history.
    np.save(output / "trigger_vectors.npy", np.stack(triggers_vectors).astype(np.float32))
    np.save(output / "history_vectors.npy", np.stack(history_vectors).astype(np.float32))
    _write_csv(output / "inference_timings.csv", call_rows, list(call_rows[0]))
    if cache.embedding_operations:
        _write_csv(output / "embedding_operations.csv", cache.embedding_operations,
                   list(cache.embedding_operations[0]))
    _write_csv(output / "chunk_encode_timings.csv", cache.chunk_operations,
               ["call", "phase", "event_id", "text_sha256", "chunk", "tokens", "encode_ms"])
    _write_csv(output / "history_relevance.csv", weight_rows,
               ["call", "event_order", "event_id", "similarity", "weight", "selected"])
    _write_csv(output / "call_vector_index.csv",
               [{"row": i, "call": r["call"]} for i, r in enumerate(call_rows)], ["row", "call"])
    (output / "embedding_config.json").write_text(json.dumps({
        **cache.signature, "cache_namespace": cache.namespace,
        "persistent_cache_dir": str(persistent_cache),
        "h2_temperature": temperature, "h2_top_k": top_k,
        "number_of_calls": len(call_rows), "event_instances": len(events),
        "unique_texts": len({e["text_sha256"] for e in events}),
        "note": "Times are measured locally; first-run model load excluded; no original history embedded",
    }, indent=2), encoding="utf-8")
    return output, call_rows


def load_sentence_transformer(model_id: str = MODEL_DEFAULT, *,
                              device: str = "cpu", revision: str | None = None):
    """Load and warm up encoder; returns (model, startup_ms, warmup_ms)."""
    from sentence_transformers import SentenceTransformer
    t = perf_counter_ns()
    kwargs: dict[str, Any] = {"device": device}
    if revision is not None:
        kwargs["revision"] = revision
    model = SentenceTransformer(model_id, **kwargs)
    load_ms = ms(t)
    t = perf_counter_ns()
    model.encode("warmup", convert_to_numpy=True,
                 normalize_embeddings=False, show_progress_bar=False)
    warmup_ms = ms(t)
    return model, load_ms, warmup_ms
