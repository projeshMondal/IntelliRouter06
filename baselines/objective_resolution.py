
"""Stage 4.2A: framework-independent objective and purpose resolution."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Mapping, Sequence


def _timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    try:
        dt = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
    except (TypeError, ValueError):
        return None

    return dt if dt.tzinfo is not None else None


def resolve_objective(
    candidates: Sequence[Mapping[str, Any]],
    *,
    as_of: str,
) -> dict:
    """Choose the first time-valid, explicitly sourced objective.

    Candidates are ordered by the adapter, highest priority first.
    No objective is inferred from generic HumanMessage content.
    """
    cutoff = _timestamp(as_of)
    if cutoff is None:
        raise ValueError("as_of must be timezone-aware ISO-8601")

    for candidate in candidates:
        text = candidate.get("text")
        source = candidate.get("source")
        ref = candidate.get("source_ref")
        evidence = candidate.get("evidence")
        available = _timestamp(candidate.get("available_at"))

        if not isinstance(text, str) or not text.strip():
            continue
        if not isinstance(source, str) or not source.strip():
            continue
        if not isinstance(ref, str) or not ref.strip():
            continue
        if evidence not in ("observed", "derived"):
            continue
        if available is None or available > cutoff:
            continue

        return {
            "objective": text.strip(),
            "objective_source": source,
            "objective_provenance": {
                "evidence": evidence,
                "source_ref": ref,
                "source_field": candidate.get("source_field"),
                "available_at": available.isoformat(),
                "text_complete": candidate.get("text_complete") is True,
            },
        }

    return {
        "objective": None,
        "objective_source": "unknown",
        "objective_provenance": {
            "evidence": "unknown",
            "source_ref": None,
            "source_field": None,
            "available_at": None,
            "text_complete": False,
        },
    }


def resolve_inference_purpose(
    trigger_type: str,
    *,
    source_ref: str | None = None,
    events: list[dict] | None = None,
) -> dict:
    """Classify immediate purpose without inventing semantic intent."""
    mapping = {
        "agent_handoff": "begin_delegated_work",
        "tool_result": "process_new_tool_results",
        "message_received": "process_received_message",
    }

    kind = mapping.get(trigger_type, "unknown")
    refs = [source_ref] if source_ref else []
    refs.extend(
        event["source_ref"]
        for event in (events or [])
        if event.get("source_ref")
    )

    return {
        "kind": kind,
        "description": None,
        "evidence": "derived" if kind != "unknown" else "unknown",
        "derived_from_trigger": trigger_type,
        "source_refs": list(dict.fromkeys(refs)),
    }
