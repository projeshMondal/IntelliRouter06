"""AWS MACS original-style assertion evaluator for IntelliRouter/MASEval runs.

Reproduces the original AWS benchmark's user/system prompts, assertion partitioning,
LiteLLM judge parameters and GSR formulas. Converts recorded MASEval + LangGraph
trace data to AWS's `trajectories` structure without inferring tool actions.

Source (MIT-0): https://github.com/aws-samples/multiagent-collab-scenario-benchmark
  src/benchmark.py, src/utils.py, src/prompt_templates.py

Important: reconstructed trajectories are NOT byte-identical to native AWS Bedrock
conversations. This adapter is a comparative evaluator, not a perfect reproduction
of the original AWS execution environment.
"""
from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping


# Verbatim AWS MACS evaluation prompts (src/prompt_templates.py).
USER_GSR_PROMPT = """Determine whether the conversation between the user and agent satisfies a list of assertions. 
Pay attention to dates, time, location, and other relevant information about the user.
The judgement should be based on the given user scenario and the conversation history.
The user scenario provides the background information of the conversation.
The conversation history shows the interaction between user and agent.
 
Scenario:
{scenario}
 
Conversation History:
{history}
 
Assertions:
{assertions}
 
Answer TRUE or FALSE for each assertion. Provide answers in JSON array format with keys "assertion", "answer", and "evidence".
Please address every assertion. 
"""

SYSTEM_GSR_PROMPT = """Determine whether the conversation between the user and agent satisfies a list of assertions. 
Pay attention to dates, time, location, and other relevant information about the user.
The judgement should be based on the given user scenario, the conversation history, and the tool invocations.
The user scenario provides the background information of the conversation.
The conversation history shows the interaction between user and agent.
The tool invocations shows tool actions and observations from the agents during the conversation.
 
Scenario:
{scenario}
 
Conversation History:
{history}

Tool Invocations:
{invocations}
 
Assertions:
{assertions}
 
Answer TRUE or FALSE for each assertion. Provide answers in JSON array format with keys "assertion", "answer", and "evidence".
Please address every assertion.
"""

_SOURCE = "https://github.com/aws-samples/multiagent-collab-scenario-benchmark"


def parse_assertions(assertions: list[str], gsr_type: str) -> list[str]:
    """Same user:/agent: assertion selection as AWS src/utils.py."""
    if gsr_type not in {"user", "system"}:
        raise ValueError("gsr_type must be 'user' or 'system'")
    clean = []
    for assertion in assertions:
        assertion = assertion.lstrip()
        low = assertion.lower()
        if gsr_type == "user" and low.startswith("user:"):
            clean.append(assertion[5:].strip())
        elif gsr_type == "system" and low.startswith("agent:"):
            clean.append(assertion[6:].strip())
        elif gsr_type == "user" and not low.startswith("agent:"):
            clean.append(assertion)
    return clean


def compute_gsr(report: list[dict[str, Any]]) -> tuple[float, float]:
    """AWS scoring: binary 1 iff no false judgments, partial = fraction true.

    Unlike the source, reject malformed/empty responses before scoring; the AWS
    source can incorrectly pass an empty list or divide by zero.
    """
    if not report:
        raise ValueError("Judge returned no assertion judgments")
    answers = [str(item.get("answer", "")).lower() for item in report]
    if any(answer not in {"true", "false"} for answer in answers):
        raise ValueError(f"Non-boolean judge answer(s): {answers}")
    n_true = answers.count("true")
    n_false = answers.count("false")
    return float(n_false == 0), n_true / (n_true + n_false)


def parse_judge_response(value: str | dict | list) -> list[dict[str, Any]]:
    """Accept AWS's JSON list or LiteLLM json_object wrappers, validate results."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.startswith("```"):
            raw = raw.removeprefix("```json").removeprefix("```")
            raw = raw.removesuffix("```").strip()
        value = json.loads(raw)
    if isinstance(value, dict):
        for key in ("assertions", "results", "duplicate_or_irrelevant_messages"):
            if key in value:
                value = value[key]
                break
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise ValueError("Expected a list of assertion judgments")
    items = []
    for x in value:
        y = dict(x)
        for k, v in y.items():
            if isinstance(v, list):
                y[k] = " ".join(str(p) for p in v)
            elif not isinstance(v, str):
                y[k] = str(v)
        items.append(y)
    return items



def _normalized_assertion(text: Any) -> str:
    """Canonicalize a judge-reported assertion for *exact*, order-independent matching.

    Do not accept semantic paraphrases: selecting the wrong assertion would corrupt
    comparative benchmark scores. Normalize only whitespace, case and user:/agent:
    prefixes (judges sometimes repeat them despite the cleaned expected list).
    """
    value = str(text or "").strip()
    value = re.sub(r"^(user|agent)\s*:\s*", "", value, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", value).strip().casefold()


def align_judge_assertions(report: list[dict[str, Any]],
                           expected_assertions: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Validate and order one judge judgment per expected assertion.

    Certain judge models evaluate all assertions included in the *scenario* dict,
    rather than only the selected `Assertions` subsection. Discard extra rows
    only if every expected assertion is present exactly once. Fail closed if an
    assertion is missing, duplicated or paraphrased beyond safe normalization.

    Returns (judgments_in_expected_order, excluded_extra_rows).
    """
    expected_keys = [_normalized_assertion(s) for s in expected_assertions]
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("Selected AWS assertions are not unique after normalization")
    expected = dict(zip(expected_keys, expected_assertions))
    matched: dict[str, dict[str, Any]] = {}
    extras: list[dict[str, Any]] = []
    for item in report:
        key = _normalized_assertion(item.get("assertion"))
        if key not in expected:
            extras.append(item)
        elif key in matched:
            raise ValueError(f"AWS judge returned a duplicate judgment for assertion: {expected[key]}")
        else:
            matched[key] = item
    missing = [expected[k] for k in expected_keys if k not in matched]
    if missing:
        sample = "; ".join(missing[:2])
        raise ValueError(
            f"AWS judge returned {len(report)} judgments, but {len(missing)} of "
            f"{len(expected_keys)} expected assertions could not be matched exactly. "
            f"Missing example(s): {sample}. "
            "Re-evaluate with a more constrained prompt; do not silently score the wrong assertions."
        )
    return [matched[k] for k in expected_keys], len(extras)


def _message(role: str | None, src: str, dst: str, content: Any,
             *, actions: Any = None, observation: Any = None) -> dict[str, Any]:
    return {
        "role": role, "source": src, "destination": dst,
        "content": "" if content is None else str(content),
        "actions": actions, "observation": observation,
    }


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return "" if value is None else str(value)


def _get_timestamp(text: str) -> datetime:
    if not text:
        raise ValueError("Graph node is missing timestamp required for round alignment")
    value = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("Graph timestamp is not timezone-aware")
    return value


def _read_trace_index(trace_path: str | Path) -> dict[str, dict[str, Any]]:
    """Read recorded full tool input/output evidence from IntelliRouter JSONL."""
    path = Path(trace_path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing IntelliRouter JSONL trace: {path}")
    index = {}
    for line_num, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        trace_id = record.get("trace_id")
        if not trace_id or trace_id in index:
            raise ValueError(f"Invalid/duplicate trace_id at line {line_num}")
        index[trace_id] = record
    return index


def _payload(index: dict, node: Mapping[str, Any], suffix: str) -> dict[str, Any]:
    ref = node.get(f"{suffix}_trace_id")
    if not ref or ref not in index:
        raise ValueError(
            f"Missing {suffix} trace for tool {node.get('name')} "
            f"({node.get('run_id')}). Cannot reconstruct original AWS evidence."
        )
    return index[ref].get("payload") or {}


def _tool_args(payload: Mapping[str, Any]) -> Any:
    structured = payload.get("structured_input")
    if structured is not None:
        return structured
    text = payload.get("input_str")
    if isinstance(text, (list, dict)):
        return text
    if isinstance(text, str):
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(text)
                if isinstance(parsed, (dict, list)):
                    return parsed
            except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
                pass
    # Never guess an argument object. Preserve the raw request transparently.
    return {"raw_input": _as_text(text)}


def _tool_output(payload: Mapping[str, Any]) -> str:
    if "output" in payload:
        value = payload["output"]
        if isinstance(value, dict) and "content" in value:
            value = value["content"]
        return _as_text(value)
    if "error" in payload:
        return f"ERROR: {_as_text(payload['error'])}"
    return _as_text(payload)


def build_aws_trajectories(
    *,
    result: Mapping[str, Any],
    graph: Any,
    agent_config: Mapping[str, Any],
    trace_path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reconstruct an AWS-compatible trajectory using only observed trace events.

    User-facing messages come from `result['traces']['user']['messages']`.
    True tool calls and responses come from the execution graph and JSONL.
    Each reconstructed row is backed by source evidence; no model/tool call is
    created from assistant text alone. Requires one sequential benchmark task.
    """
    primary_id = agent_config["primary_agent_id"]
    human_id = agent_config.get("human_id", "User")
    nodes = graph.export()["nodes"] if hasattr(graph, "export") else graph["nodes"]
    edges = graph.export()["edges"] if hasattr(graph, "export") else graph["edges"]
    node_by_id = {n["run_id"]: n for n in nodes}
    if len(node_by_id) != len(nodes):
        raise ValueError("Duplicate execution graph node IDs")
    roots = sorted(
        (n for n in nodes if n["kind"] == "chain" and not n.get("parent_run_id")),
        key=lambda n: n.get("started_at", ""),
    )
    if not roots:
        raise ValueError("No root execution rounds found")

    user_trace = (result.get("traces") or {}).get("user") or {}
    messages = [m for m in user_trace.get("messages", []) if str(m.get("role", "")).lower() in {"user", "assistant"}]
    users = [m for m in messages if str(m["role"]).lower() == "user"]
    assistants = [m for m in messages if str(m["role"]).lower() == "assistant"]
    if len(assistants) != len(roots) or len(users) not in (len(roots), len(roots) + 1):
        raise ValueError(
            f"Cannot align {len(roots)} observed graph rounds to user trace: "
            f"{len(users)} user and {len(assistants)} assistant messages"
        )
    if any(str(m["role"]).lower() != ("user" if i % 2 == 0 else "assistant")
           for i, m in enumerate(messages)):
        raise ValueError("User trace does not alternate user/assistant")

    agents = {a["agent_id"]: a for a in agent_config["agents"]}
    name_to_id = {a.get("agent_name", "").casefold(): a["agent_id"] for a in agents.values()}
    trajectories = {a: [] for a in agents}
    traj_events: dict[str, list[tuple[datetime, int, dict]]] = defaultdict(list)
    summary = {"rounds": len(roots), "delegations": 0, "environment_tools": 0,
               "missing_source_links": [], "notes": [
                 "AWS trajectories reconstructed from MASEval user transcript + IntelliRouter graph/JSONL; "
                 "not native AWS Bedrock trajectory capture.",
                 "Only recorded tool invocations are emitted; text describing calls is not treated as a tool call.",
               ]}

    # Place each genuine MASEval user message at the actual observed root round.
    micros = timedelta(microseconds=1)
    for i, root in enumerate(roots):
        start = _get_timestamp(root["started_at"])
        finish = _get_timestamp(root.get("ended_at") or root["started_at"])
        traj_events[primary_id].append((start - micros, 0, _message(
            "User", human_id, primary_id, _as_text(users[i]["content"]))))
        traj_events[primary_id].append((finish + micros, 9, _message(
            None, primary_id, human_id, _as_text(assistants[i]["content"]))))
    if len(users) == len(roots) + 1:
        end = max(_get_timestamp(n.get("ended_at") or n["started_at"]) for n in roots)
        traj_events[primary_id].append((end + 2 * micros, 10, _message(
            "User", human_id, primary_id, _as_text(users[-1]["content"]))))

    invokers = {}
    for edge in edges:
        if edge.get("relation") != "invokes_tool":
            continue
        model_node = node_by_id.get(edge["source"])
        target = edge["target"]
        if model_node is None or model_node.get("kind") != "llm_inference":
            raise ValueError(f"Bad invokes_tool edge: {edge}")
        if target in invokers and invokers[target] != model_node.get("agent_id"):
            raise ValueError(f"Ambiguous invoker for tool {target}")
        invokers[target] = model_node.get("agent_id")

    index = _read_trace_index(trace_path)
    for node in sorted((n for n in nodes if n.get("kind") == "tool"),
                       key=lambda n: n.get("started_at", "")):
        run_id = node["run_id"]
        caller = invokers.get(run_id)
        if caller not in agents:
            summary["missing_source_links"].append(run_id)
            continue
        start = _get_timestamp(node["started_at"])
        finish = _get_timestamp(node.get("ended_at") or node["started_at"])
        name = node["name"]
        args = _tool_args(_payload(index, node, "input"))
        output = _tool_output(_payload(index, node, "output"))
        specialist_id = name_to_id.get(str(name).casefold())
        if specialist_id is not None and specialist_id != caller:
            summary["delegations"] += 1
            # The original AWS primary trajectory explicitly includes inter-agent
            # messages, not just the final reply to the human.
            sent = _message(None, caller, specialist_id, _as_text(args))
            returned = _message(None, specialist_id, caller, output)
            if caller == primary_id:
                traj_events[primary_id].extend([(start, 1, sent), (finish, 2, returned)])
            # For nested specialist-to-specialist delegations, the primary
            # trajectory must not invent that it observed the exchange.
            else:
                traj_events[caller].extend([(start, 1, sent), (finish, 2, returned)])
        else:
            summary["environment_tools"] += 1
            action = _message(
                "Action", caller, caller, f"Called {name} with {_as_text(args)}",
                actions=[{
                    "tool_name": name,
                    "action_name": None,
                    "parameters": {"mock_fn_input": {
                        "tool_name": name, "tool_parameters": args,
                    }},
                }],
            )
            observation = _message("Observation", caller, caller, output, observation=output)
            traj_events[caller].extend([(start, 3, action), (finish, 4, observation)])

    if summary["missing_source_links"]:
        raise ValueError(
            "Cannot attribute tool(s) to requesting agent; missing exact invokes_tool edges: "
            + ", ".join(summary["missing_source_links"])
        )
    for agent_id, events in traj_events.items():
        trajectories.setdefault(agent_id, [])
        trajectories[agent_id].extend(row for _, _, row in sorted(events, key=lambda x: (x[0], x[1])))
    return {"trajectories": trajectories}, summary


def parse_conversation(conversation: Mapping[str, Any], primary_agent_id: str,
                       human_id: str) -> tuple[str, str]:
    """Matches AWS src/utils.py's primary trajectory and subagent Action/Observation parser."""
    primary_traj = conversation["trajectories"][primary_agent_id]
    primary_string = "\n".join(
        "[{} -> {}]: {}".format(row["source"], row["destination"], row["content"])
        for row in primary_traj
    )
    subagent_strings = []
    for agent_id, trace in conversation["trajectories"].items():
        if agent_id in (primary_agent_id, human_id):
            continue
        for row in trace:
            chunk = ""
            if row["role"] == "Action":
                for action in row.get("actions") or []:
                    args = action["parameters"]["mock_fn_input"]
                    chunk += f"[{row['source']} {row['role']}]: {args}\n"
            if row["role"] == "Observation":
                chunk = f"[{row['source']} {row['role']}]: {row['observation']}\n"
            subagent_strings.append(chunk.rstrip("\n"))
    return primary_string, "\n".join(subagent_strings)


def _judge_litellm(prompt: str, judge_model: str) -> str:
    try:
        from litellm import completion
    except ImportError as exc:
        raise ImportError("LiteLLM is required. Install with: uv add litellm") from exc
    response = completion(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    content = response.choices[0].message.content
    if not content:
        raise ValueError("AWS MACS LLM judge returned an empty response")
    return content


def evaluate_gsr(*, conversation: Mapping[str, Any], scenario: dict[str, Any],
                 primary_agent_id: str, human_id: str, gsr_type: str,
                 judge_model: str = "gpt-4o",
                 judge_fn: Callable[[str, str], Any] | None = None,
                 strict_report: bool = True) -> dict[str, Any]:
    """AWS MACS src/benchmark.py `evaluate_gsr` with verified judge output.

    `judge_fn(prompt, gsr_type)` is an injectable offline-test hook.
    """
    history, invocations = parse_conversation(conversation, primary_agent_id, human_id)
    assertions = parse_assertions(scenario["assertions"], gsr_type)
    if not assertions:
        # Original AWS fallback, which differs from MASEval's no-assertions=pass.
        assertions = ["User goals are achieved with help from the agent."]
    if gsr_type == "user":
        prompt = USER_GSR_PROMPT.format(
            scenario=scenario, history=history, assertions="\n".join(assertions)
        )
    elif gsr_type == "system":
        prompt = SYSTEM_GSR_PROMPT.format(
            scenario=scenario, history=history, assertions="\n".join(assertions),
            invocations=invocations,
        )
    else:
        raise ValueError("gsr_type must be 'user' or 'system'")
    value = judge_fn(prompt, gsr_type) if judge_fn is not None else _judge_litellm(prompt, judge_model)
    original_report = parse_judge_response(value)
    if strict_report:
        report, excluded_count = align_judge_assertions(original_report, assertions)
    else:
        # Retained for API compatibility; comparative scoring should ALWAYS
        # use strict_report=True (the default).
        report, excluded_count = original_report, 0
    gsr, partial_gsr = compute_gsr(report)
    for row in report:
        row["assertion_type"] = gsr_type
    return {"gsr": gsr, "partial_gsr": partial_gsr, "report": report,
            "assertion_count": len(assertions),
            "judge_returned_count": len(original_report),
            "excluded_extra_judgments": excluded_count}


def evaluate_conversation(*, task: Any, result: Mapping[str, Any], graph: Any,
                          agent_config: Mapping[str, Any], trace_path: str | Path,
                          judge_model: str = "gpt-4o",
                          judge_fn: Callable[[str, str], Any] | None = None) -> dict[str, Any]:
    """Apply AWS MACS's two judge prompts and GSR to an IntelliRouter run.

    Reconstructed observable trajectories are returned for auditability. Unlike
    AWS's original `evaluate_conversation`, which references undeclared global
    `i`, this implementation records the provided task ID explicitly.
    """
    scenario = {**dict(task.metadata),
                "input_problem": task.query,
                "assertions": list(task.evaluation_data.get("assertions", []))}
    if not scenario.get("scenario"):
        raise ValueError("Task metadata missing original MACS scenario text")
    conversation, conversion = build_aws_trajectories(
        result=result, graph=graph, agent_config=agent_config, trace_path=trace_path)
    user = evaluate_gsr(
        conversation=conversation, scenario=scenario,
        primary_agent_id=agent_config["primary_agent_id"],
        human_id=agent_config.get("human_id", "User"),
        gsr_type="user", judge_model=judge_model, judge_fn=judge_fn)
    system = evaluate_gsr(
        conversation=conversation, scenario=scenario,
        primary_agent_id=agent_config["primary_agent_id"],
        human_id=agent_config.get("human_id", "User"),
        gsr_type="system", judge_model=judge_model, judge_fn=judge_fn)
    combined = user["report"] + system["report"]
    overall_gsr, partial_gsr = compute_gsr(combined)
    return {
        "task_id": str(task.id), "judge_model": judge_model,
        "evaluator": "AWS MACS original-style (reconstructed trajectories)",
        "source": _SOURCE, "conversion": conversion,
        "user_gsr": user["gsr"], "user_partial_gsr": user["partial_gsr"],
        "system_gsr": system["gsr"], "system_partial_gsr": system["partial_gsr"],
        "overall_gsr": overall_gsr, "partial_gsr": partial_gsr,
        "judge_output_diagnostics": {
            "user_returned": user["judge_returned_count"],
            "user_selected": user["assertion_count"],
            "user_extras_excluded": user["excluded_extra_judgments"],
            "system_returned": system["judge_returned_count"],
            "system_selected": system["assertion_count"],
            "system_extras_excluded": system["excluded_extra_judgments"],
        },
        "report": combined, "trajectory": conversation,
    }
