"""IntelliRouter Stage 4 (restart): framework-independent routing input contract.

One record describes ONE candidate LLM inference at the decision boundary.
Inputs are observations or explicitly unknown; no current inference outcome belongs here.
The companion adapter is for MACS/LangGraph, but this module imports no frameworks.

v1 is intentionally a JSON-serializable contract, not a routing algorithm.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from typing import Any, Mapping

SCHEMA_VERSION = "1.0"
TRIGGER_TYPES = {
    "agent_handoff", "message_received", "tool_result", "workflow_transition",
    "scheduled_event", "retry", "error_recovery", "parallel_join", "resume",
    "human_feedback", "unknown",
}
EVIDENCE_TYPES = {"observed", "observed_in_context", "derived", "unknown"}


def _nonnull_str(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def _valid_time(value: str) -> None:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError("decision.as_of must be ISO-8601") from exc
    if dt.tzinfo is None:
        raise ValueError("decision.as_of must include an explicit time zone")


def validate_router_context(context: Mapping[str, Any]) -> None:
    """Validate a pre-dispatch router input, never a post-execution record."""
    if context.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version: {context.get('schema_version')}")
    for key in ("decision", "work_item", "trigger", "context", "dependencies",
                "graph_state", "requirements", "resources"):
        if key not in context or not isinstance(context[key], dict if key != 'dependencies' else list):
            raise ValueError(f"Missing/invalid top-level field: {key}")
    decision = context["decision"]
    for k in ("workflow_id", "inference_id", "as_of", "source_mode"):
        _nonnull_str(decision.get(k), f"decision.{k}")
    _valid_time(decision["as_of"])
    _nonnull_str(context["work_item"].get("agent_id"), "work_item.agent_id")
    trigger = context["trigger"]
    if trigger.get("type") not in TRIGGER_TYPES:
        raise ValueError(f"Unknown trigger type: {trigger.get('type')}")
    if trigger.get("evidence") not in EVIDENCE_TYPES:
        raise ValueError(f"Unknown trigger evidence: {trigger.get('evidence')}")
    if "events" in trigger:
        if not isinstance(trigger["events"], list):
            raise ValueError("trigger.events must be a list")
        for event in trigger["events"]:
            if not isinstance(event, dict):
                raise ValueError("trigger events must be dictionaries")
            _nonnull_str(event.get("type"), "trigger.events.type")
            if event.get("evidence") not in EVIDENCE_TYPES:
                raise ValueError("Unknown trigger event evidence")
    purpose = context["work_item"].get("inference_purpose")
    if purpose is not None and (not isinstance(purpose, dict) or not isinstance(purpose.get("kind"), str)):
        raise ValueError("work_item.inference_purpose must be a dictionary with kind")
    deps = context["dependencies"]
    for item in deps:
        if not isinstance(item, dict):
            raise ValueError("Every dependency must be a dictionary")
        for k in ("source_ref", "relation", "evidence"):
            _nonnull_str(item.get(k), f"dependencies.{k}")
        if item["evidence"] not in EVIDENCE_TYPES:
            raise ValueError(f"Unrecognized dependency evidence: {item['evidence']}")
        if "required" in item and item["required"] not in (True, False, None):
            raise ValueError("dependency.required must be true, false, or null")
    # Deliberately ban the CURRENT inference's ground-truth outcome. Previous
    # execution timing in graph_state is allowed because it is historical.
    banned = {"post_execution_reference", "actual_model", "actual_input_tokens",
              "actual_output_tokens", "actual_latency_ms", "current_output",
              "chosen_model", "current_response"}
    for label, section in context.items():
        if isinstance(section, dict) and banned.intersection(section):
            raise ValueError(f"Post-execution-only field found inside {label}")
        if label in banned:
            raise ValueError(f"Post-execution-only top-level field: {label}")


def make_router_context(*, workflow_id: str, inference_id: str, as_of: str,
                        agent_id: str, objective: str | None = None,
                        objective_source: str = "unknown",
                        root_goal: str | None = None,
                        trigger: Mapping[str, Any] | None = None,
                        inputs: Mapping[str, Any] | None = None,
                        dependencies: list[dict] | None = None,
                        graph_state: Mapping[str, Any] | None = None,
                        requirements: Mapping[str, Any] | None = None,
                        resources: Mapping[str, Any] | None = None,
                        source_mode: str = "live",
                        work_item_id: str | None = None,
                        expected_output: str | None = None,
                        inference_purpose: Mapping[str, Any] | None = None) -> dict:
    """Create a JSON-serializable decision context from normalized observations.

    Caller/adapter supplies the actual evidence. This function does NOT guess
    source actor, user intent, missing dependencies, confidence, or costs.
    None means unknown, not zero or false.
    """
    context = {
        "schema_version": SCHEMA_VERSION,
        "decision": {
            "workflow_id": workflow_id,
            "inference_id": inference_id,
            "work_item_id": work_item_id,
            "as_of": as_of,
            "source_mode": source_mode,
        },
        "work_item": {
            "agent_id": agent_id,
            "objective": objective,
            "objective_source": objective_source,
            "root_goal": root_goal,
            "expected_output": expected_output,
            "inference_purpose": deepcopy(dict(inference_purpose)) if inference_purpose else None,
        },
        "trigger": deepcopy(dict(trigger or {
            "type": "unknown", "evidence": "unknown", "source_ref": None,
            "source_actor": None,
        })),
        "context": deepcopy(dict(inputs or {
            "input_trace_ref": None, "direct_instruction": None,
            "latest_human_role_message": None, "message_profile": None,
            "conversation_state_ref": None,
        })),
        "dependencies": deepcopy(dependencies or []),
        "graph_state": deepcopy(dict(graph_state or {})),
        "requirements": deepcopy(dict(requirements or {
            "required_capabilities": [], "output_format": None,
            "modality": None, "privacy_restriction": None,
        })),
        "resources": deepcopy(dict(resources or {
            "model_registry_ref": None, "latency_budget_ms": None,
            "cost_budget_usd": None, "cache_state_ref": None,
            "confidence_estimates_ref": None,
        })),
    }
    validate_router_context(context)
    return context
