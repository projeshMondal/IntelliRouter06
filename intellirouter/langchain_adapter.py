"""LangChain chat-model adapter for IntelliRouter's existing RandomRouter.

The router (intellirouter/router.py) chooses a backend and calls an
OpenAI-compatible Chat Completions endpoint. This adapter only translates
LangChain messages/tools to/from that interface so LangGraph can invoke it.

Stage 0: synchronous, text-only (plus function/tool calling). No graph
integration, context rewriting, retries, automatic fallback or streaming.
"""

from __future__ import annotations

import json
import warnings
from copy import deepcopy
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    ChatMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import PrivateAttr

from .router import RandomRouter
from .model_confidence import summarize_logprobs
from .generation_guard import OutputLimitReached


def _text(content: Any) -> str:
    """Convert ordinary text (including LangChain text blocks) to a string.

    Reject image/audio and other unsupported blocks instead of dropping them.
    MACS currently uses text and tool messages; multimodal is out of scope.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if not (isinstance(block, dict)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)):
                raise ValueError("Only text content blocks are supported in this adapter")
            parts.append(block["text"])
        return "\n".join(parts)
    raise TypeError(f"Unsupported LangChain message content: {type(content).__name__}")


def _to_openai_messages(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain message history, keeping tool-call IDs intact."""
    converted: list[dict[str, Any]] = []
    for message in messages:
        content = _text(message.content)

        if isinstance(message, SystemMessage):
            converted.append({"role": "system", "content": content})
        elif isinstance(message, HumanMessage):
            converted.append({"role": "user", "content": content})
        elif isinstance(message, ToolMessage):
            converted.append({
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": content,
            })
        elif isinstance(message, AIMessage):
            item: dict[str, Any] = {"role": "assistant", "content": content}
            if message.tool_calls:
                # Gemini's OpenAI-compatible endpoint attaches an opaque
                # thought_signature to tool_calls[].extra_content. LangChain's
                # normalized tool_calls do not carry provider-specific fields,
                # so our adapter saved them in additional_kwargs when reading
                # the original completion. Restore them by tool-call ID.
                extras_by_id = message.additional_kwargs.get(
                    "intellirouter_tool_call_extras", {}
                )
                item["tool_calls"] = []
                for call in message.tool_calls:
                    api_call = {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["args"], ensure_ascii=False),
                        },
                    }
                    extra = extras_by_id.get(call["id"])
                    if isinstance(extra, dict):
                        api_call["extra_content"] = deepcopy(extra)
                    item["tool_calls"].append(api_call)
                if not content:
                    item["content"] = None
            converted.append(item)
        elif isinstance(message, ChatMessage) and message.role in {
            "system", "developer", "user", "assistant"
        }:
            converted.append({"role": message.role, "content": content})
        else:
            raise ValueError(f"Unsupported LangChain message type: {type(message).__name__}")
    return converted


def _from_openai_result(result: Any, *, confidence_enabled: bool = False) -> ChatResult:
    """Turn one Router RouteResult into a standard LangChain ChatResult."""
    response_msg = result.raw_response.choices[0].message
    parsed_calls: list[dict[str, Any]] = []
    invalid_calls: list[dict[str, Any]] = []
    tool_call_extras: dict[str, dict[str, Any]] = {}

    for call in getattr(response_msg, "tool_calls", None) or []:
        function = getattr(call, "function", None)
        call_id = getattr(call, "id", None)
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)

        if not call_id or not name or not isinstance(arguments, str):
            invalid_calls.append({
                "id": call_id, "name": name, "args": str(arguments),
                "error": "Missing tool id, name, or argument string",
            })
            continue
        try:
            args = json.loads(arguments)
            if not isinstance(args, dict):
                raise ValueError("Function arguments must be a JSON object")
        except (ValueError, TypeError) as exc:
            invalid_calls.append({
                "id": call_id, "name": name, "args": arguments, "error": str(exc),
            })
            continue
        parsed_calls.append({"id": call_id, "name": name, "args": args})

        # The OpenAI SDK typically preserves extra_content as an unknown
        # Pydantic field (model_extra). Plain test doubles may expose it as
        # a regular attribute instead. Never fabricate a signature.
        extra = getattr(call, "extra_content", None)
        if extra is None:
            model_extra = getattr(call, "model_extra", None)
            if isinstance(model_extra, dict):
                extra = model_extra.get("extra_content")
        if isinstance(extra, dict):
            tool_call_extras[call_id] = deepcopy(extra)

    usage = None
    if result.prompt_tokens is not None and result.completion_tokens is not None:
        usage = {
            "input_tokens": result.prompt_tokens,
            "output_tokens": result.completion_tokens,
            "total_tokens": result.prompt_tokens + result.completion_tokens,
        }

    response_metadata = {
        "model_name": result.model,
        "backend": result.backend,
        "finish_reason": result.finish_reason,
        "latency_ms": result.latency_ms,
    }
    if confidence_enabled:
        response_metadata["intellirouter_model_confidence"] = summarize_logprobs(
            result.raw_response.choices[0],
            requested=result.logprobs_requested,
            unavailable_reason=result.logprobs_note,
            backend=result.backend,
            model=result.model,
        )
    ai = AIMessage(
        content=result.content or "",
        tool_calls=parsed_calls,
        invalid_tool_calls=invalid_calls,
        additional_kwargs=(
            {"intellirouter_tool_call_extras": tool_call_extras}
            if tool_call_extras else {}
        ),
        response_metadata=response_metadata,
        usage_metadata=usage,
    )
    return ChatResult(
        generations=[ChatGeneration(message=ai)],
        llm_output={
            "model_name": result.model,
            "backend": result.backend,
            "finish_reason": result.finish_reason,
            "latency_ms": result.latency_ms,
        },
    )


class RandomRouterChatModel(BaseChatModel):
    """A LangChain BaseChatModel backed by the existing RandomRouter.

    Pass forced_backend='slm' or 'llm' only while testing. Leave it None
    for a fresh random choice at every model inference.
    """

    _router: RandomRouter = PrivateAttr()
    _forced_backend: str | None = PrivateAttr(default=None)
    _judge_capture: Any = PrivateAttr(default=None)  # INTELLIROUTER_V21_PAIRED_V1
    _paired_capture: Any = PrivateAttr(default=None)
    _max_output_tokens: int | None = PrivateAttr(default=None)

    def __init__(
        self,
        router: RandomRouter,
        *,
        forced_backend: str | None = None,
        max_output_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        if forced_backend not in (None, "slm", "llm"):
            raise ValueError("forced_backend must be None, 'slm', or 'llm'")
        super().__init__(**kwargs)
        self._router = router
        self._forced_backend = forced_backend
        if max_output_tokens is not None and (isinstance(max_output_tokens, bool) or not isinstance(max_output_tokens, int) or max_output_tokens < 1):
            raise ValueError("max_output_tokens must be a positive integer")
        self._max_output_tokens = max_output_tokens

    def configure_evaluation_capture(self, *, judge_capture: Any = None,
                                     paired_capture: Any = None) -> None:
        """Attach optional observers only; they never select an agent backend."""
        if paired_capture is not None and self._forced_backend not in ("slm", "llm"):
            raise ValueError("Paired experiment requires a fixed primary backend")
        self._judge_capture = judge_capture
        self._paired_capture = paired_capture

    @property
    def _llm_type(self) -> str:
        return "intellirouter-random-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"routing": "random", "forced_backend": self._forced_backend}

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Any = None,
        strict: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Provide OpenAI-compatible function schemas to either backend."""
        formatted = [convert_to_openai_tool(tool, strict=strict) for tool in tools]
        if tool_choice == "any":
            tool_choice = "required"
        elif isinstance(tool_choice, str) and tool_choice not in {
            "auto", "none", "required"
        }:
            tool_choice = {
                "type": "function",
                "function": {"name": tool_choice},
            }
        options: dict[str, Any] = {"tools": formatted, **kwargs}
        if tool_choice is not None:
            options["tool_choice"] = tool_choice
        return self.bind(**options)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """One inference => one router decision => one API call."""
        options = dict(kwargs)
        if stop is not None:
            options["stop"] = stop
        # Streaming is intentionally not implemented in this first adapter.
        if options.pop("stream", False):
            raise NotImplementedError("Streaming is not implemented")

        # In paired mode use identical, explicit sampling settings for both models.
        if self._paired_capture is not None:
            temperature = getattr(self._paired_capture, "temperature", None)
            if temperature is not None:
                options.setdefault("temperature", temperature)
        if self._max_output_tokens is not None:
            if "max_completion_tokens" in options or options.get("max_tokens", self._max_output_tokens) != self._max_output_tokens:
                raise ValueError("Conflicting configured output token budget")
            options["max_tokens"] = self._max_output_tokens
        api_messages = _to_openai_messages(messages)
        rid = str(getattr(run_manager, "run_id", "")) if run_manager is not None else ""
        if self._judge_capture is not None and rid and "tools" in options:
            self._judge_capture.update_available_tools(
                inference_id=rid, tools=options["tools"]
            )
        result = self._router.route(
            api_messages,
            backend=self._forced_backend,
            **options,
        )
        primary = _from_openai_result(
            result, confidence_enabled=self._router.capture_logprobs
        )
        # INTELLIROUTER_V21_PAIRED_V1 — same model prompt/options, separate shadow response.
        if self._paired_capture is not None:
            try:
                if not rid:
                    raise ValueError("Missing LangChain run_id for paired comparison")
                ai = primary.generations[0].message
                self._paired_capture.submit(
                    inference_id=rid,
                    router=self._router,
                    messages=api_messages,
                    completion_options=options,
                    primary_result=result,
                    primary_message={
                        "type": "ai", "content": ai.content,
                        "tool_calls": ai.tool_calls,
                        "invalid_tool_calls": ai.invalid_tool_calls,
                        **({"finish_reason": result.finish_reason} if self._max_output_tokens is not None else {}),
                    },
                )
            except Exception as exc:
                # The primary model must remain authoritative even if shadow fails.
                warnings.warn("Shadow submission failed: " + str(exc),
                              RuntimeWarning, stacklevel=2)
        # Capture the actual candidate first, then fail closed before LangGraph
        # can execute any truncated tool calls or accept incomplete text.
        if self._max_output_tokens is not None and result.finish_reason == "length":
            raise OutputLimitReached(rid, result.backend, self._max_output_tokens)
        return primary
