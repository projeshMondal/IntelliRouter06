"""Live execution graph for an IntelliRouter / MASEval LangGraph task.

Records execution nesting and cross-turn sequencing from LangChain callbacks.
A pre-inference snapshot is recorded before each model call starts; snapshots
contain no data from that call or future calls. Structural edges are not
assertions that one model output semantically depends on another.
"""

from collections import Counter
from datetime import datetime, timezone
from threading import RLock
from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler


def _now():
    return datetime.now(timezone.utc).isoformat()


def _preview(value, limit=350):
    """Compact summary for debugging; avoid saving full prompts or tool results."""
    if isinstance(value, list):
        value = " ".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part)
            for part in value
        )
    return str(value).replace("\n", " ")[:limit]


class EvolvingExecutionGraph(BaseCallbackHandler):
    """Incrementally record one task's chains, tools, model calls and lineage."""

    run_inline = True

    def __init__(self, task_id):
        super().__init__()
        self.task_id = str(task_id)
        self.nodes = {}               # run_id -> JSON-safe node data
        self.edges = []               # structural edges plus cross-turn links
        self.pre_inference = {}        # run_id -> graph snapshot at model start
        self._start_times = {}        # monotonic clock, not exported
        self._previous_root = None
        self._lock = RLock()

    def _add(self, kind, run_id, parent_run_id=None, name=None, **fields):
        rid = str(run_id)
        parent = str(parent_run_id) if parent_run_id else None
        with self._lock:
            if rid in self.nodes:
                return
            self.nodes[rid] = {
                "run_id": rid,
                "parent_run_id": parent,
                "kind": kind,
                "name": name or kind,
                "status": "running",
                "started_at": _now(),
                **fields,
            }
            self._start_times[rid] = perf_counter()
            if parent is not None:
                self.edges.append({
                    "source": parent, "target": rid, "relation": "contains"
                })
            elif kind == "chain":
                # The MASEval task invokes root LangGraph rounds sequentially.
                # Link only separate top-level execution rounds; do not connect
                # parallel branches by their start times.
                if self._previous_root is not None:
                    self.edges.append({
                        "source": self._previous_root,
                        "target": rid,
                        "relation": "next_user_round",
                    })
                self._previous_root = rid

    def _end(self, run_id, status="success", error=None, **fields):
        rid = str(run_id)
        with self._lock:
            node = self.nodes.get(rid)
            if node is None:
                return
            start = self._start_times.pop(rid, None)
            node.update(fields)
            node["status"] = status
            node["ended_at"] = _now()
            if start is not None:
                node["latency_ms"] = round(1000 * (perf_counter() - start), 2)
            if error is not None:
                node["error"] = _preview(error)

    def _ancestors(self, parent_run_id):
        path = []
        rid = str(parent_run_id) if parent_run_id else None
        seen = set()
        while rid is not None and rid in self.nodes and rid not in seen:
            seen.add(rid)
            node = self.nodes[rid]
            path.append({
                "run_id": rid, "kind": node["kind"], "name": node["name"]
            })
            rid = node["parent_run_id"]
        return list(reversed(path))

    def _snapshot(self, agent_id, parent_run_id, messages):
        """Called BEFORE inserting the current inference node."""
        conversation = messages[0] if messages else []
        human_messages = [
            m for m in conversation if getattr(m, "type", "") == "human"
        ]
        recent = sorted(
            (node for node in self.nodes.values()
             if node["status"] in {"success", "error"}
             and node["kind"] in {"llm_inference", "tool"}),
            key=lambda node: node["ended_at"],
        )[-5:]
        return {
            "task_id": self.task_id,
            "observed_at": _now(),
            "agent_id": agent_id,
            "ancestor_path": self._ancestors(parent_run_id),
            "input_message_count": len(conversation),
            "latest_human_message": (
                _preview(human_messages[-1].content)
                if human_messages else None
            ),
            "completed_inferences": sum(
                node["kind"] == "llm_inference" and node["status"] == "success"
                for node in self.nodes.values()
            ),
            "completed_tools": sum(
                node["kind"] == "tool" and node["status"] == "success"
                for node in self.nodes.values()
            ),
            "recent_completed": [
                {
                    "run_id": node["run_id"],
                    "kind": node["kind"],
                    "name": node["name"],
                    "status": node["status"],
                    "latency_ms": node.get("latency_ms"),
                    "output_excerpt": node.get("output_excerpt"),
                }
                for node in recent
            ],
        }

    # Graph / runnable spans
    def on_chain_start(self, serialized, inputs, *, run_id,
                       parent_run_id=None, name=None, **kwargs):
        self._add("chain", run_id, parent_run_id,
                  name=name or (serialized or {}).get("name") or "chain")

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        self._end(run_id)

    def on_chain_error(self, error, *, run_id, **kwargs):
        self._end(run_id, status="error", error=error)

    # Delegation and environment tool spans
    def on_tool_start(self, serialized, input_str, *, run_id,
                      parent_run_id=None, name=None, **kwargs):
        tool_name = name or (serialized or {}).get("name") or "tool"
        # Some integrations pass an exact tool_call_id at start. Never infer it
        # from the name or input; on_tool_end may supply it instead.
        metadata = kwargs.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        tool_call_id = kwargs.get("tool_call_id") or metadata.get("tool_call_id")
        self._add("tool", run_id, parent_run_id, name=tool_name,
                  tool_type=("delegation" if tool_name.endswith("Agent") else "environment"),
                  tool_call_id=str(tool_call_id) if tool_call_id else None,
                  input_excerpt=_preview(input_str))

    def on_tool_end(self, output, *, run_id, **kwargs):
        if isinstance(output, dict):
            tool_call_id = output.get("tool_call_id")
            content = output.get("content", output)
        else:
            tool_call_id = getattr(output, "tool_call_id", None)
            content = getattr(output, "content", output)

        fields = {"output_excerpt": _preview(content)}
        # Preserve the start-time ID if the completed output has no ID.
        if tool_call_id:
            fields["tool_call_id"] = str(tool_call_id)
        self._end(run_id, status="success", **fields)
        self.link_tool_invocations()

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._end(run_id, status="error", error=error)
        self.link_tool_invocations()

    # Agent reasoning model spans
    def on_chat_model_start(
        self, serialized, messages, *,
        run_id, parent_run_id=None, metadata=None, **kwargs
    ):
        rid = str(run_id)
        agent_id = (metadata or {}).get("agent_id", "unknown")

        conversation = messages[0] if messages else []

        # Extract actual tool-result IDs from the LLM input.
        input_tool_call_ids = list(dict.fromkeys(
            str(message.tool_call_id)
            for message in conversation
            if getattr(message, "type", None) == "tool"
            and getattr(message, "tool_call_id", None)
        ))

        with self._lock:
            snapshot = self._snapshot(
                agent_id, parent_run_id, messages
            )

            snapshot["input_tool_call_ids"] = input_tool_call_ids

            self.pre_inference[rid] = snapshot

            self._add(
                "llm_inference",
                run_id,
                parent_run_id,
                name=agent_id,
                agent_id=agent_id,
                input_tool_call_ids=input_tool_call_ids,
            )

            self.link_tool_results(rid, input_tool_call_ids)

    def on_llm_end(self, response, *, run_id, **kwargs):
        generations = getattr(response, "generations", []) or []
        generation = generations[0][0] if generations and generations[0] else None
        message = getattr(generation, "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        meta = getattr(message, "response_metadata", None) or {}
        llm_output = getattr(response, "llm_output", None) or {}
        calls = getattr(message, "tool_calls", None) or []
        self._end(
            run_id,
            model=meta.get("model_name") or meta.get("model")
                  or llm_output.get("model_name"),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            tool_calls=[
                {"id": call.get("id"), "name": call.get("name")}
                for call in calls
            ],
        )
        self.link_tool_invocations()

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._end(run_id, status="error", error=error)

    def link_tool_invocations(self):
        """Connect each tool execution to its requesting LLM inference."""

        with self._lock:

            # Index tool requests by their unique tool_call_id
            request_index = {}

            for node in self.nodes.values():
                if node["kind"] != "llm_inference":
                    continue

                for call in node.get("tool_calls", []):
                    call_id = call.get("id")
                    if call_id:
                        request_index[call_id] = node["run_id"]

            existing_edges = {
                (e["source"], e["target"], e["relation"])
                for e in self.edges
            }

            added = 0

            for node in self.nodes.values():
                if node["kind"] != "tool":
                    continue

                call_id = node.get("tool_call_id")
                source = request_index.get(call_id)

                if not source:
                    continue

                target = node["run_id"]
                key = (source, target, "invokes_tool")

                if key not in existing_edges:
                    self.edges.append({
                        "source": source,
                        "target": target,
                        "relation": "invokes_tool",
                        "tool_call_id": call_id,
                    })

                    existing_edges.add(key)
                    added += 1

            return added

    def link_tool_results(self, inference_run_id, input_tool_call_ids):
        """Link completed tool results to the inference receiving them."""

        with self._lock:
            target = self.nodes[str(inference_run_id)]

            completed_tools = {
                node["tool_call_id"]: node
                for node in self.nodes.values()
                if node["kind"] == "tool"
                and node.get("tool_call_id")
                and node["status"] in {"success", "error"}
                and node.get("ended_at")
            }

            existing = {
                (e["source"], e["target"], e["relation"])
                for e in self.edges
            }

            added = 0

            for call_id in set(input_tool_call_ids):
                tool = completed_tools.get(call_id)

                if tool is None:
                    continue

                # Avoid linking a result that was not yet available.
                if tool["ended_at"] > target["started_at"]:
                    continue

                key = (
                    tool["run_id"],
                    target["run_id"],
                    "result_in_context",
                )

                if key in existing:
                    continue

                self.edges.append({
                    "source": tool["run_id"],
                    "target": target["run_id"],
                    "relation": "result_in_context",
                    "tool_call_id": call_id,
                })

                existing.add(key)
                added += 1

            return added

    def summary(self):
        with self._lock:
            parents_missing = sum(
                bool(node["parent_run_id"])
                and node["parent_run_id"] not in self.nodes
                for node in self.nodes.values()
            )
            return {
                "nodes": len(self.nodes),
                "edges": len(self.edges),
                "node_types": dict(Counter(n["kind"] for n in self.nodes.values())),
                "edge_types": dict(Counter(e["relation"] for e in self.edges)),
                "unresolved_parents": parents_missing,
                "inference_snapshots": len(self.pre_inference),
                "running_nodes": sum(n["status"] == "running" for n in self.nodes.values()),
            }

    def export(self):
        """Call after a run completes, or to observe a live point-in-time state."""
        with self._lock:
            return {
                "task_id": self.task_id,
                "nodes": list(self.nodes.values()),
                "edges": list(self.edges),
                "pre_inference": dict(self.pre_inference),
            }
