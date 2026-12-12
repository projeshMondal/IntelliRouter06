"""Causal, branch-aware conversation-history inspection for IntelliRouter05.

Replays only `call_NNN_before.json` snapshots and their matching `llm_input`
trace records. These files were recorded on_chat_model_start, before the model
response. This module intentionally does NOT select relevance, compress history,
or use current/future model outputs or evaluations.

The scope ID is the existing structural work_item_id. It is not guaranteed to be
a semantic task identity, especially across different supervisor user rounds.
"""
from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "0.1"
ROLES_SYSTEM = {"system", "systemmessage"}
ROLES_HUMAN = {"human", "user", "humanmessage"}
ROLES_TOOL = {"tool", "toolmessage"}


def _datetime(value: str) -> datetime:
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if d.tzinfo is None:
        raise ValueError("Expected timezone-aware timestamp")
    return d


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(filter(None, (_content_text(item) for item in value)))
    if isinstance(value, dict):
        if "text" in value:
            return _content_text(value["text"])
        if "content" in value:
            return _content_text(value["content"])
    return "" if value is None else str(value)


def build_branch_history(before_snapshot: dict, input_record: dict) -> dict:
    """Describe EXACTLY the messages visible before one agent model inference.

    `section` identifies system instructions, current-trigger messages and
    earlier prompt-visible history. A `history` label is not a semantic-relevance
    judgment. AI messages have no verified originating inference ID here.
    """
    meta = before_snapshot["snapshot_metadata"]
    if meta.get("phase") != "before":
        raise ValueError("Only pre-inference BEFORE snapshots are allowed")
    ctx = meta["router_decision_context"]
    decision = ctx["decision"]
    run_id = str(decision["inference_id"])
    if str(meta["inference_run_id"]) != run_id:
        raise ValueError("Snapshot inference ID mismatch")
    if input_record.get("direction") != "llm_input":
        raise ValueError("Must supply an llm_input trace, never a model output")
    if input_record.get("trace_id") != ctx["context"].get("input_trace_ref"):
        raise ValueError("Input trace reference mismatch")
    if str(input_record.get("run_id")) != run_id:
        raise ValueError("Trace run ID mismatch")
    if _datetime(input_record["recorded_at"]) > _datetime(decision["as_of"]):
        raise ValueError("Trace was recorded after the decision timestamp")
    if any(str(n.get("run_id")) == run_id for n in before_snapshot.get("nodes", [])):
        raise ValueError("BEFORE graph contains the current inference node")

    payload = input_record.get("payload") or {}
    if payload.get("batched"):
        raise ValueError("Batched prompts are not supported by this MACS experiment")
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or any(not isinstance(m, dict) for m in raw_messages):
        raise ValueError("Invalid llm_input payload.messages")

    dependencies = {
        str(dep["tool_call_id"]): dep
        for dep in ctx.get("dependencies", []) if dep.get("tool_call_id")
    }
    graph_nodes = {str(n["run_id"]): n for n in before_snapshot.get("nodes", [])}
    trigger = ctx.get("trigger", {})
    trigger_type = trigger.get("type") or "unknown"
    triggered_tool_ids = {
        str(event["tool_call_id"])
        for event in trigger.get("events", [])
        if event.get("type") == "tool_result" and event.get("tool_call_id")
    }

    # A new user message or a new delegation is represented by the LAST
    # human-role message in this callback-visible prompt. A role does not prove
    # whether a real end user or another agent originated it.
    trigger_human_index = None
    if trigger_type in {"message_received", "agent_handoff"}:
        trigger_human_index = next(
            (i for i in range(len(raw_messages) - 1, -1, -1)
             if str(raw_messages[i].get("type", "")).lower() in ROLES_HUMAN),
            None,
        )

    # unknown_single_human_trigger_v1: content fallback, not provenance.
    if trigger_type == "unknown" and trigger_human_index is None:
        non_system = [(i, m) for i, m in enumerate(raw_messages)
                      if str(m.get("type", "")).lower() not in ROLES_SYSTEM]
        if len(non_system) == 1:
            i, m = non_system[0]
            content = m.get("content")
            # Match the semantic cleaner used for trigger embeddings; restrict
            # fallback to observed text instructions, not structured payloads.
            if (str(m.get("type", "")).lower() in ROLES_HUMAN
                    and isinstance(content, str)
                    and content.replace("\u200b", "").strip()):
                trigger_human_index = i

    annotated = []
    for pos, raw in enumerate(raw_messages):
        role = str(raw.get("type") or "unknown").lower()
        call_id = str(raw.get("tool_call_id")) if raw.get("tool_call_id") else None
        dep = dependencies.get(call_id) if role in ROLES_TOOL else None
        node = graph_nodes.get(str(dep.get("source_ref"))) if dep else None
        if role in ROLES_SYSTEM:
            section = "system_instruction"
        elif pos == trigger_human_index or (role in ROLES_TOOL and call_id in triggered_tool_ids and trigger_type == "tool_result"):
            section = "current_trigger"
        else:
            section = "prior_visible_history"

        if role in ROLES_TOOL:
            source_kind = (node or {}).get("tool_type") if node else None
            origin = ("delegation_result" if source_kind == "delegation"
                      else "environment_tool_result" if source_kind == "environment"
                      else "unresolved_tool_result")
        elif role in ROLES_SYSTEM:
            origin = "system_instruction"
        else:
            # This is intentionally NOT an invented mapping to a graph model node.
            origin = "prompt_role_only_origin_unverified"

        entry = {
            "position": pos,
            "message_id": raw.get("id"),
            "role": role,
            "section": section,
            "origin": origin,
            "content": raw.get("content"),
            "content_characters": len(_content_text(raw.get("content"))),
            # Keep full tool calls: an AI tool-request message may have empty content.
            "tool_calls": raw.get("tool_calls") or [],
            "tool_call_id": call_id,
            "dependency": (
                {
                    "producer_run_id": dep.get("source_ref"),
                    "producer_name": dep.get("name"),
                    "producer_tool_type": (node or {}).get("tool_type"),
                    "context_role": dep.get("context_role"),
                    "status_at_decision": dep.get("status_at_decision"),
                    "required": dep.get("required"),
                }
                if dep else None
            ),
        }
        annotated.append(entry)

    ancestor_refs = ctx.get("graph_state", {}).get("ancestor_refs") or []
    groups = {
        "system_instruction": [m["position"] for m in annotated if m["section"] == "system_instruction"],
        "prior_visible_history": [m["position"] for m in annotated if m["section"] == "prior_visible_history"],
        "current_trigger": [m["position"] for m in annotated if m["section"] == "current_trigger"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "workflow_id": decision["workflow_id"],
        "call_number": meta["call_number"],
        "inference_id": run_id,
        "captured_at": decision["as_of"],
        "agent_id": ctx["work_item"]["agent_id"],
        "branch_scope": {
            "work_item_id": decision.get("work_item_id"),
            "root_run_id": ancestor_refs[0] if ancestor_refs else None,
            "delegation_depth": ctx.get("graph_state", {}).get("delegation_depth"),
        },
        "objective": ctx["work_item"].get("objective"),
        "objective_source": ctx["work_item"].get("objective_source"),
        "trigger_type": trigger_type,
        "input_trace_ref": input_record["trace_id"],
        "messages": annotated,
        "message_positions_by_section": groups,
        "summary": {
            "message_count": len(annotated),
            "system_message_count": len(groups["system_instruction"]),
            "prior_visible_history_message_count": len(groups["prior_visible_history"]),
            "current_trigger_message_count": len(groups["current_trigger"]),
            "prior_visible_history_characters": sum(m["content_characters"] for m in annotated if m["section"] == "prior_visible_history"),
            "inherited_tool_message_count": sum(
                bool(m["dependency"] and m["dependency"].get("context_role") == "inherited_from_earlier_scope")
                for m in annotated
            ),
            "delegation_result_message_count": sum(m["origin"] == "delegation_result" for m in annotated),
            "unresolved_tool_message_count": sum(m["origin"] == "unresolved_tool_result" for m in annotated),
        },
    }


def capture_branch_histories(snapshot_dir: str | Path, trace_path: str | Path,
                             output_dir: str | Path) -> list[dict]:
    """Create per-inference JSON records from *already captured* BEFORE inputs.

    Importantly, replays the model inputs captured by the live callback before
    model execution; no post-inference outputs/ground truth are accessed.
    """
    snapshot_dir = Path(snapshot_dir)
    trace_path = Path(trace_path)
    output_dir = Path(output_dir)
    before_paths = sorted(snapshot_dir.glob("call_*_before.json"))
    if not before_paths:
        raise FileNotFoundError(f"No BEFORE snapshots in {snapshot_dir}")

    snapshots = [json.loads(p.read_text(encoding="utf-8")) for p in before_paths]
    needed = {
        s["snapshot_metadata"]["router_decision_context"]["context"]["input_trace_ref"]
        for s in snapshots
    }
    inputs = {}
    # One scan over traces, selecting *only llm_input* references.
    with trace_path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            tid = record.get("trace_id")
            if tid in needed:
                if record.get("direction") != "llm_input":
                    raise ValueError(f"Non-input record in needed trace set at {line_number}")
                if tid in inputs:
                    raise ValueError(f"Duplicate trace ID: {tid}")
                inputs[tid] = record
    if missing := needed - set(inputs):
        raise ValueError(f"Missing pre-inference input traces: {sorted(missing)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for src, before in zip(before_paths, snapshots):
        ref = before["snapshot_metadata"]["router_decision_context"]["context"]["input_trace_ref"]
        record = build_branch_history(before, inputs[ref])
        path = output_dir / src.name.replace("_before.json", "_branch_history.json")
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        summaries.append({
            "call": record["call_number"],
            "agent": record["agent_id"],
            "branch_scope_id": record["branch_scope"]["work_item_id"],
            "trigger": record["trigger_type"],
            "total_messages": record["summary"]["message_count"],
            "history_messages": record["summary"]["prior_visible_history_message_count"],
            "current_trigger_messages": record["summary"]["current_trigger_message_count"],
            "history_chars": record["summary"]["prior_visible_history_characters"],
            "inherited_tool_messages": record["summary"]["inherited_tool_message_count"],
            "delegation_result_messages": record["summary"]["delegation_result_message_count"],
            "history_file": path.name,
        })
    index_path = output_dir / "branch_history_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return summaries
