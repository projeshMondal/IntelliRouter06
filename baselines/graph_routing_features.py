"""Stage A: causal, branch-scoped graph features for offline IntelliRouter analysis.

Framework-neutral; depends only on Python's standard library.

Input is a pre-inference graph snapshot (or compatible graph export) and a
RouterDecisionContext v1.0 for the SAME decision. All events are bounded by
`decision.as_of`. Never use this extractor to infer task success, semantic
necessity of dependencies, or an intention to retry.

Optional trace_path must point to the SAME trial's JSONL trace. It is scanned
once per extract call, so this implementation is for offline analysis, NOT the
future latency-critical pre-dispatch routing path.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

_COMPLETED = {"success", "error"}


def _time(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a timezone-aware ISO-8601 string")
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid timestamp {field}: {value!r}") from exc
    if dt.tzinfo is None:
        raise ValueError(f"{field} must include a timezone")
    return dt.astimezone(timezone.utc)


def _completed_before(node: Mapping[str, Any], as_of: datetime) -> bool:
    """A completed prior event, not merely a future-finalized node."""
    if node.get("status") not in _COMPLETED:
        return False
    if not node.get("ended_at") or not node.get("started_at"):
        return False
    start = _time(node["started_at"], "node.started_at")
    end = _time(node["ended_at"], "node.ended_at")
    if end < start:
        raise ValueError(f"Node {node.get('run_id')} ends before it starts")
    return start <= end <= as_of


def _ancestry(run_id: str, by_id: dict[str, dict]) -> list[dict]:
    chain: list[dict] = []
    cursor = str(run_id)
    visited: set[str] = set()
    while cursor in by_id and cursor not in visited:
        node = by_id[cursor]
        chain.append(node)
        visited.add(cursor)
        parent = node.get("parent_run_id")
        if not parent:
            break
        cursor = str(parent)
    return chain  # nearest to farthest, ending in outer root when present


def _scope(run_id: str, by_id: dict[str, dict]) -> tuple[str | None, str | None]:
    chain = _ancestry(run_id, by_id)
    if not chain:
        return (None, None)
    root = str(chain[-1]["run_id"])
    delegate = next(
        (str(n["run_id"]) for n in chain
         if n.get("kind") == "tool" and n.get("tool_type") == "delegation"),
        None,
    )
    return root, delegate


def _producer(run_id: str, by_id: dict[str, dict]) -> tuple[str | None, str | None]:
    """A branch is a delegation occurrence, or its outer root if none.

    Name is only a diagnostic label, not a stable identity or a proof of agency.
    """
    chain = _ancestry(run_id, by_id)
    if not chain:
        return None, None
    delegate = next(
        (n for n in chain
         if n.get("kind") == "tool" and n.get("tool_type") == "delegation"),
        None,
    )
    if delegate:
        return str(delegate["run_id"]), delegate.get("name")
    # A tool's name alone is not evidence of the producing agent type.
    label = next((n.get("agent_id") for n in chain if n.get("agent_id")), None)
    return str(chain[-1]["run_id"]), label


def _tool_inputs(trace_path: str | Path, needed: set[str]) -> dict[str, tuple[str, str]]:
    """Index ONLY requested tool_input records from a single trial.

    Missing refs are not guessed from truncated input_excerpt fields.
    """
    inputs: dict[str, tuple[str, str]] = {}
    if not needed:
        return inputs
    with Path(trace_path).open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            ref = record.get("trace_id")
            if ref not in needed:
                continue
            if ref in inputs:
                raise ValueError(f"Duplicate tool-input trace reference: {ref}")
            if record.get("direction") != "tool_input":
                raise ValueError(f"Expected tool_input for {ref} on line {lineno}")
            payload = record.get("payload")
            if not isinstance(payload, dict):
                continue
            structured = payload.get("structured_input")
            if structured is not None:
                inputs[ref] = (
                    "structured",
                    json.dumps(structured, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False),
                )
            elif isinstance(payload.get("input_str"), str):
                inputs[ref] = ("string", payload["input_str"])
    return inputs


def _repeat_features(
    tools: list[dict], *, trace_path: str | Path | None,
) -> dict[str, Any]:
    """Count sequential equivalent completed tools, without calling them retries."""
    result: dict[str, Any] = {
        "exact_input_coverage": 0,
        "exact_input_expected": len(tools),
        "equivalent_repeat_count_in_scope": 0 if len(tools) < 2 else None,
        "inferred_retry_after_error_count_in_scope": 0 if len(tools) < 2 else None,
    }
    if len(tools) < 2:
        return result
    if trace_path is None:
        return result
    refs = {str(n["input_trace_id"]) for n in tools if n.get("input_trace_id")}
    indexed = _tool_inputs(trace_path, refs)
    keyed: list[tuple[dict, tuple[str, str, str]]] = []
    for node in tools:
        value = indexed.get(str(node.get("input_trace_id")))
        if value is not None:
            keyed.append((node, (str(node.get("name")), *value)))
    result["exact_input_coverage"] = len(keyed)
    if len(keyed) != len(tools):
        # Partial traces can prove some repeats, but cannot establish a complete count.
        return result

    # Sort by *start*, but require the earlier execution to have already ENDED.
    keyed.sort(key=lambda pair: (_time(pair[0]["started_at"], "started_at"),
                                 str(pair[0]["run_id"])))
    seen: dict[tuple[str, str, str], list[dict]] = {}
    repeats = 0
    after_errors = 0
    for node, key in keyed:
        start = _time(node["started_at"], "started_at")
        earlier = [previous for previous in seen.get(key, [])
                   if _time(previous["ended_at"], "ended_at") <= start]
        if earlier:
            previous = max(earlier, key=lambda n: _time(n["ended_at"], "ended_at"))
            repeats += 1
            if previous["status"] == "error":
                after_errors += 1
        seen.setdefault(key, []).append(node)
    result["equivalent_repeat_count_in_scope"] = repeats
    result["inferred_retry_after_error_count_in_scope"] = after_errors
    return result


def extract_graph_routing_features(
    graph: Mapping[str, Any],
    context: Mapping[str, Any],
    *,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build reproducible *offline* structural features at decision.as_of.

    Use a *_before.json snapshot or an explicitly time-bounded graph export.
    An *_after.json snapshot is rejected, even though events are time-filtered,
    to avoid an accidental future-information leak during offline research.
    """
    decision = context["decision"]
    cutoff = _time(decision["as_of"], "decision.as_of")
    inference_id = str(decision["inference_id"])
    work_item_id = decision.get("work_item_id")
    if not work_item_id:
        raise ValueError("Missing decision.work_item_id; scope cannot be verified")

    metadata = graph.get("snapshot_metadata") or {}
    if metadata.get("phase") == "after":
        raise ValueError("Use a BEFORE snapshot; AFTER snapshots are not valid routing inputs")
    if metadata.get("inference_run_id") and str(metadata["inference_run_id"]) != inference_id:
        raise ValueError("Graph snapshot and decision inference IDs differ")
    frozen = metadata.get("router_decision_context") or {}
    if frozen and (frozen.get("decision") or {}).get("as_of") != decision["as_of"]:
        raise ValueError("Snapshot and supplied context have different decision timestamps")

    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("graph.nodes must be a list")
    by_id = {str(n["run_id"]): n for n in nodes}
    if len(by_id) != len(nodes):
        raise ValueError("Duplicate graph node run_id")
    if str(work_item_id) not in by_id:
        raise ValueError("Work-item scope node absent from graph snapshot")
    current_scope = _scope(str(work_item_id), by_id)
    if current_scope[0] is None:
        raise ValueError("Cannot determine root scope")

    historical = [n for n in nodes
                  if str(n["run_id"]) != inference_id
                  and n.get("kind") in ("tool", "llm_inference")
                  and _completed_before(n, cutoff)]
    scoped = [n for n in historical
              if _scope(str(n["run_id"]), by_id) == current_scope]
    errors = [n for n in scoped if n["status"] == "error"]
    operations = sorted(scoped, key=lambda n: (
        _time(n["ended_at"], "ended_at"), str(n["run_id"])))
    recent = operations[-5:]

    visible: dict[str, tuple[dict, dict]] = {}
    unresolved: set[str] = set()
    dependencies = context.get("dependencies") or []
    for i, dep in enumerate(dependencies):
        # Only explicitly observed results in the decision input are counted.
        if dep.get("relation") == "unresolved_context_reference" or dep.get("context_role") == "unresolved":
            unresolved.add(str(dep.get("source_ref") or dep.get("tool_call_id") or i))
            continue
        if dep.get("relation") != "result_in_context" or dep.get("evidence") != "observed_in_context":
            continue
        rid = str(dep.get("source_ref"))
        node = by_id.get(rid)
        if not node or node.get("kind") != "tool" or not _completed_before(node, cutoff):
            unresolved.add(rid)
            continue
        if dep.get("tool_call_id") and str(node.get("tool_call_id")) != str(dep["tool_call_id"]):
            unresolved.add(rid)
            continue
        visible[rid] = (node, dep)  # Deduplicate repeated references.

    producer_branches: set[str] = set()
    new_branches: set[str] = set()
    producer_labels: set[str] = set()
    failed_refs: list[str] = []
    role_counts: Counter[str] = Counter()
    for rid, (node, dep) in visible.items():
        role = dep.get("context_role", "unknown")
        role_counts[role] += 1
        branch, label = _producer(rid, by_id)
        if branch:
            producer_branches.add(branch)
            if role == "newly_visible_in_scope":
                new_branches.add(branch)
        if label:
            producer_labels.add(str(label))
        if node["status"] == "error":
            failed_refs.append(rid)

    scoped_tools = [n for n in scoped if n["kind"] == "tool"]
    with_retry_field = [n for n in scoped if "retry_of_run_id" in n]
    explicit_count: int | None = None
    if with_retry_field:
        explicit_count = 0
        for n in with_retry_field:
            previous_id = n.get("retry_of_run_id")
            if not previous_id:
                continue
            previous = by_id.get(str(previous_id))
            if (previous and previous.get("kind") == n.get("kind")
                    and _completed_before(previous, cutoff)
                    and _scope(str(previous["run_id"]), by_id) == current_scope
                    and _time(previous["ended_at"], "ended_at") <= _time(n["started_at"], "started_at")):
                explicit_count += 1

    output: dict[str, Any] = {
        "feature_schema_version": "stage-a-1.0",
        "inference_id": inference_id,
        "as_of": decision["as_of"],
        "scope_root_run_id": current_scope[0],
        "scope_delegation_run_id": current_scope[1],
        "execution_error_count_in_scope": len(errors),
        "tool_execution_error_count_in_scope": sum(n["kind"] == "tool" for n in errors),
        "model_execution_error_count_in_scope": sum(n["kind"] == "llm_inference" for n in errors),
        "recent_execution_errors_last_5": sum(n["status"] == "error" for n in recent),
        "failed_visible_dependency_results": len(failed_refs),
        "failed_visible_dependency_refs": sorted(failed_refs),
        "visible_dependency_results": len(visible),
        "distinct_visible_producer_branches": len(producer_branches),
        "distinct_new_producer_branches": len(new_branches),
        "distinct_visible_producer_agent_types": len(producer_labels),
        "unresolved_dependency_source_count": len(unresolved),
        "newly_visible_dependency_results": role_counts["newly_visible_in_scope"],
        "retained_dependency_results": role_counts["retained_in_scope"],
        "inherited_dependency_results": role_counts["inherited_from_earlier_scope"],
        "explicit_retry_count_in_scope": explicit_count,
        "explicit_retry_metadata_coverage": len(with_retry_field),
        "semantic_task_failure_count": None,
        "required_dependency_fan_in": None,
        "producer_branch_refs": sorted(producer_branches),
    }
    output.update(_repeat_features(scoped_tools, trace_path=trace_path))
    return output
