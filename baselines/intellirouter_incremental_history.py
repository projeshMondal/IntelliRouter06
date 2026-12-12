"""Incremental, text-only IntelliRouter conversation replay (no embeddings).

Registers input trigger events and preceding LLM outputs *once*.
Only registered events supply reconstructed text; the recorded input
provides an exact visibility/order mask for offline validation.

Inputs: Notebook 07 branch-history JSON, clean-trigger event files, trace JSONL.
Does not edit MASEval, graph snapshots, source traces, or prompts.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def clean_text(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, default=str)
    text = value.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ").replace("\u200b", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _canonical_args(args):
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            pass
    return args


def format_request_arguments(args):
    """Create compact, generic, embedding-ready tool-request text.

    Preserve every argument value and its field label, without embedding the
    tool/agent name, call ID or JSON syntax for simple dictionaries.
    The *original* args remain available in recorded traces and metadata.
    """
    args = _canonical_args(args)

    def field_name(value):
        name = str(value).replace("_", " ").replace("-", " ")
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name)
        return re.sub(r"[ \t]+", " ", name).strip().lower()

    def scalar_text(value):
        if isinstance(value, str):
            return clean_text(value)
        return json.dumps(value, ensure_ascii=False, default=str)

    def flatten(value, prefix=""):
        if isinstance(value, dict):
            if not value:
                return [f"{prefix}: {{}}" if prefix else "(no arguments)"]
            parts = []
            for key, item in value.items():
                path = f"{prefix} {field_name(key)}".strip()
                parts.extend(flatten(item, path))
            return parts
        if isinstance(value, list):
            # A JSON array is kept unambiguous, including nesting and order.
            return [f"{prefix}: {scalar_text(value)}" if prefix else scalar_text(value)]
        if prefix:
            return [f"{prefix}: {scalar_text(value)}"]
        return [scalar_text(value)]

    return "; ".join(flatten(args))


def message_fingerprint(m):
    """Matching signature is implementation metadata, NEVER embedding text."""
    role = str(m.get("role") or m.get("type") or "").lower()
    role = {"user": "human", "assistant": "ai"}.get(role, role)
    calls = []
    for call in m.get("tool_calls") or []:
        fn = call.get("function") or {}
        calls.append({
            "id": str(call.get("id") or ""),
            "name": call.get("name") or fn.get("name") or "",
            "args": _canonical_args(call.get("args") if "args" in call else fn.get("arguments")),
        })
    key = {
        "role": role,
        "content": clean_text(m.get("content")),
        "tool_call_id": str(m.get("tool_call_id") or ""),
        "calls": calls,
    }
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def llm_output_events(m):
    """Use only generic labels; tool and agent names remain in metadata."""
    if str(m.get("type") or "").lower() != "ai":
        raise ValueError(f"Expected AI llm_output, got {m.get('type')}")
    items = []
    if content := clean_text(m.get("content")):
        items.append(("Response", "Response: " + content, None))
    for call in m.get("tool_calls") or []:
        fn = call.get("function") or {}
        args = call.get("args") if "args" in call else fn.get("arguments")
        if args is None:
            raise ValueError(f"Tool request has no arguments: {call.get('id')}")
        items.append(("Request", "Request: " + format_request_arguments(args), call))
    return items


def _time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def reconstruct_from_events(history_dir, trace_path, output_dir=None):
    history_dir = Path(history_dir)
    trace_path = Path(trace_path)
    clean_dir = history_dir / "routing_text" / "cleaned_triggers"
    output_dir = Path(output_dir or (history_dir / "routing_text" / "event_replay"))
    output_dir.mkdir(parents=True, exist_ok=True)

    history_paths = sorted(history_dir.glob("call_*_branch_history.json"))
    if not history_paths:
        raise FileNotFoundError(f"No branch-history JSONs: {history_dir}")
    histories = [json.loads(p.read_text(encoding="utf-8")) for p in history_paths]
    by_run = {str(h["inference_id"]): h for h in histories}

    trigger_index = clean_dir / "cleaned_trigger_index.csv"
    if not trigger_index.exists():
        raise FileNotFoundError(f"Run trigger-cleaning cell first: {trigger_index}")
    trigger_events = defaultdict(list)
    with trigger_index.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["call"]), int(row["message_position"]))
            path = clean_dir / row["cleaned_file"]
            text = path.read_text(encoding="utf-8")
            expected = row.get("event_type", "")
            if expected not in {"Instruction", "Response", "Request", "Result"} or not text.startswith(expected + ":"):
                raise ValueError(f"Run the UPDATED trigger-cleaning cell: {path}")
            trigger_events[key].append((int(row["event_number"]), expected, text, row))
    for key in trigger_events:
        trigger_events[key].sort(key=lambda x: x[0])

    traces = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    inputs = {r["run_id"]: r for r in traces if r["direction"] == "llm_input" and r["run_id"] in by_run}
    outputs = sorted(
        [r for r in traces if r["direction"] == "llm_output" and r["run_id"] in by_run],
        key=lambda r: (r["recorded_at"], r["run_id"]),
    )
    if len(inputs) != len(histories):
        raise ValueError(f"Expected {len(histories)} input traces, found {len(inputs)}")
    for h in histories:
        ref = h.get("input_trace_ref")
        if ref != inputs[str(h["inference_id"])]["trace_id"]:
            raise ValueError(f"Input trace mismatch for call {h['call_number']}")
    histories.sort(key=lambda h: (_time(inputs[str(h["inference_id"])]["recorded_at"]), int(h["call_number"])))

    registry = defaultdict(list)  # message fingerprint -> prior source bundles
    event_rows = []
    summary_rows = []
    output_cursor = 0
    def register(message, *, parts, source_type, h, available_at, trace_id, position=None):
        parts = [(typ, text, call) for typ, text, call in parts if text.strip()]
        if not parts:
            return
        bundle_id = f"{source_type}:{h['call_number']}:{position if position is not None else 'output'}"
        bundle = {
            "id": bundle_id,
            "message_key": message_fingerprint(message),
            "source_call": int(h["call_number"]),
            "agent": h["agent_id"],
            "scope": (h.get("branch_scope") or {}).get("work_item_id"),
            "texts": [p[1] for p in parts],
            "time": available_at,
        }
        bundle["event_ids"] = [f"{bundle_id}:{j}" for j in range(1, len(parts) + 1)]
        registry[bundle["message_key"]].append(bundle)
        for subevent, (label, text, tool_call) in enumerate(parts, 1):
            dep = message.get("dependency") or {}
            tc = tool_call or {}
            event_rows.append({
                "event_id": f"{bundle_id}:{subevent}",
                "bundle_id": bundle_id,
                "source": source_type,
                "source_call": int(h["call_number"]),
                "source_inference_id": h["inference_id"],
                "source_trace_id": trace_id,
                "available_at": available_at,
                "agent_id": h["agent_id"],
                "branch_scope_id": bundle["scope"],
                "message_position": position,
                "message_key": bundle["message_key"],
                "event_type": label,
                "role": message.get("role") or message.get("type"),
                "origin": message.get("origin"),
                "embedding_text": text,
                "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "tool_call_id": tc.get("id") or message.get("tool_call_id"),
                "tool_name": tc.get("name") or (tc.get("function") or {}).get("name"),
                "producer_name": dep.get("producer_name"),
            })

    for h in histories:
        call = int(h["call_number"])
        run = str(h["inference_id"])
        started_at = inputs[run]["recorded_at"]
        start_time = _time(started_at)

        # Only model outputs completed strictly BEFORE the current inference.
        while output_cursor < len(outputs) and _time(outputs[output_cursor]["recorded_at"]) < start_time:
            out = outputs[output_cursor]
            oh = by_run[out["run_id"]]
            message = out["payload"].get("message") or {}
            if message.get("type") == "ai":
                register(message, parts=llm_output_events(message), source_type="llm_output",
                         h=oh, available_at=out["recorded_at"], trace_id=out["trace_id"])
            output_cursor += 1

        # RECONSTRUCT: select only already-registered events present in this
        # specific prompt's prior history. Original input is a visibility mask,
        # never used as the source of the replayed TEXT.
        original_prior = sorted(
            (m for m in h["messages"] if m.get("section") == "prior_visible_history"),
            key=lambda m: m["position"],
        )
        used = set()
        reconstructed = []
        missing = []
        ambiguous = 0
        linked = []
        for original in original_prior:
            key = message_fingerprint(original)
            candidates = [
                x for x in registry.get(key, [])
                if x["source_call"] != call and x["id"] not in used
            ]
            if not candidates:
                missing.append({"position": original["position"], "role": original["role"]})
                continue
            if len(candidates) > 1:
                ambiguous += 1
            # Prefer the originating agent/branch, but don't fabricate provenance.
            candidates.sort(key=lambda x: (
                x["agent"] != h["agent_id"],
                x["scope"] != (h.get("branch_scope") or {}).get("work_item_id"),
                _time(x["time"]),
                x["id"],
            ))
            selected = candidates[0]
            used.add(selected["id"])
            reconstructed.extend(selected["texts"])
            linked.append({
                "message_position": original["position"],
                "bundle_id": selected["id"],
                "event_ids": list(selected["event_ids"]),
            })

        # Lightweight, ordered link manifest. Later H2 can resolve these
        # IDs to cached vectors without reconstructing history text.
        (output_dir / f"call_{call:03d}_history_event_refs.json").write_text(
            json.dumps(linked, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        replay_path = output_dir / f"call_{call:03d}_history_replayed.txt"
        replay_path.write_text("\n\n".join(reconstructed), encoding="utf-8")
        summary_rows.append({
            "call": call,
            "agent": h["agent_id"],
            "original_history_messages": len(original_prior),
            "matched_history_messages": len(linked),
            "missing_history_messages": len(missing),
            "ambiguous_matches": ambiguous,
            "replayed_semantic_events": len(reconstructed),
            "replayed_file": replay_path.name,
            "missing": json.dumps(missing),
            "event_links": json.dumps(linked),
            "event_refs_file": f"call_{call:03d}_history_event_refs.json",
        })

        # Only NOW register this inference's incoming trigger events.
        for m in sorted((m for m in h["messages"] if m.get("section") == "current_trigger"),
                        key=lambda m: m["position"]):
            source_events = trigger_events.get((call, int(m["position"])), [])
            if not source_events and clean_text(m.get("content")):
                raise ValueError(f"Missing cleaned trigger: call {call}, position {m['position']}")
            parts = [
                (typ, txt, {"id": row.get("tool_call_id"), "name": row.get("tool_name")}
                 if typ == "Request" else None)
                for _, typ, txt, row in source_events
            ]
            register(m, parts=parts, source_type="trigger", h=h,
                     available_at=started_at, trace_id=h["input_trace_ref"],
                     position=int(m["position"]))

    # Persist trailing model outputs as events as well. They cannot affect any
    # earlier reconstructed history, but complete the recorded event stream.
    while output_cursor < len(outputs):
        out = outputs[output_cursor]
        oh = by_run[out["run_id"]]
        message = out["payload"].get("message") or {}
        if message.get("type") == "ai":
            register(message, parts=llm_output_events(message), source_type="llm_output",
                     h=oh, available_at=out["recorded_at"], trace_id=out["trace_id"])
        output_cursor += 1

    event_rows.sort(key=lambda row: (row["available_at"], row["event_id"]))
    # Persist registries without mutating original graph or traces.
    event_store_path = output_dir / "event_store.jsonl"
    with event_store_path.open("w", encoding="utf-8") as f:
        for row in event_rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    import pandas as pd
    audit = pd.DataFrame(summary_rows).sort_values("call")
    audit.to_csv(output_dir / "history_replay_index.csv", index=False)
    return audit, event_store_path
