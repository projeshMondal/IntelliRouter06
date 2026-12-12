"""Conservative, schema-based checks for tool calls produced by an agent.

Only validate an actual supplied tool schema. Missing schema => unverified,
not valid and not invalid. This is NOT task-semantic verification.
"""
from __future__ import annotations

from typing import Any


def _type_matches(value: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True  # Unknown JSON Schema type is not proof of invalidity.


def _schemas(tools: Any) -> dict[str, dict]:
    result = {}
    if not isinstance(tools, list):
        return result
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        f = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        if not isinstance(f, dict):
            continue
        name, parameters = f.get("name"), f.get("parameters")
        if isinstance(name, str) and isinstance(parameters, dict):
            result[name] = parameters
    return result


def validate_tool_calls(agent_response: dict, available_tools: Any) -> dict:
    """Return deterministic syntax/schema status; no invented semantics.

    Status: not_applicable | unverified | valid | invalid.
    `valid` means structural match only, not correct task/argument values.
    """
    calls = agent_response.get("tool_calls") or []
    invalid_calls = agent_response.get("invalid_tool_calls") or []
    if not calls and not invalid_calls:
        return {"status": "not_applicable", "issues": [], "warnings": [], "checked_calls": 0}
    issues = []
    warnings = []
    if invalid_calls:
        issues.append("Unparseable/invalid generated tool call(s)")
    schemas = _schemas(available_tools)
    if not schemas:
        return {"status": "invalid" if issues else "unverified",
                "issues": issues, "warnings": warnings, "checked_calls": 0}
    checked = 0
    for idx, call in enumerate(calls):
        if not isinstance(call, dict):
            issues.append(f"call[{idx}]: not an object")
            continue
        name = call.get("name")
        if name not in schemas:
            issues.append(f"call[{idx}]: unknown tool {name!r}")
            continue
        parameters = schemas[name]
        # Do not mistake an incomplete schema for a complete argument contract.
        if not isinstance(parameters.get("properties"), dict):
            continue
        args = call.get("args")
        if not isinstance(args, dict):
            issues.append(f"call[{idx}] {name}: arguments are not an object")
            continue
        checked += 1
        properties = parameters.get("properties") or {}
        if not isinstance(properties, dict):
            properties = {}
        required = parameters.get("required") or []
        for field in required:
            if field not in args:
                issues.append(f"{name}: missing required argument {field!r}")
        for field, value in args.items():
            if field not in properties:
                # A permissive additionalProperties schema explicitly allows extras.
                if parameters.get("additionalProperties") is not True:
                    issues.append(f"{name}: unsupported argument {field!r}")
                continue
            spec = properties[field]
            if not isinstance(spec, dict):
                continue
            expected = spec.get("type")
            if expected is not None:
                allowed = [expected] if isinstance(expected, str) else expected
                if isinstance(allowed, list) and not any(
                    isinstance(t, str) and _type_matches(value, t) for t in allowed
                ):
                    problem = f"{name}: {field!r} has wrong type (expected {expected})"
                    (issues if field in required else warnings).append(problem)
            if isinstance(spec.get("enum"), list) and value not in spec["enum"]:
                problem = f"{name}: {field!r} not in allowed enum"
                (issues if field in required else warnings).append(problem)
    if issues:
        status = "invalid"
    elif checked < len(calls):
        status = "unverified"
    elif warnings:
        status = "warning"
    else:
        status = "valid"
    return {"status": status, "issues": issues, "warnings": warnings,
            "checked_calls": checked}
