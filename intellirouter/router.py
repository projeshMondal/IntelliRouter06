"""Minimal random SLM/LLM router using OpenAI-compatible Chat Completions.

This module is deliberately independent of MACS, LangGraph, and the
RouterDecisionContext. All provider connection details come from callers.
"""

from __future__ import annotations

import random
from urllib.parse import urlsplit
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Mapping, Sequence

from openai import OpenAI


@dataclass(frozen=True)
class ModelConfig:
    """One OpenAI-compatible endpoint (local Ollama or cloud)."""

    model: str
    base_url: str
    api_key: str = field(repr=False)
    timeout: float = 120.0
    max_retries: int = 0

    def __post_init__(self) -> None:
        for name in ("model", "base_url", "api_key"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"ModelConfig.{name} must be provided")
        if self.timeout <= 0:
            raise ValueError("ModelConfig.timeout must be positive")
        if self.max_retries < 0:
            raise ValueError("ModelConfig.max_retries cannot be negative")


@dataclass
class RouteResult:
    """A completed request, with useful details for later evaluation."""

    backend: str                    # "slm" or "llm"
    model: str
    content: str | None
    latency_ms: float               # Wall-clock API call time, not model-only time
    prompt_tokens: int | None       # Depends on the provider returning usage
    completion_tokens: int | None
    finish_reason: str | None
    raw_response: Any = field(repr=False)  # Includes full message/tool calls
    logprobs_requested: bool = False
    logprobs_note: str | None = None


class RandomRouter:
    """Randomly choose one of two configured Chat Completions backends.

    This is NOT yet an intelligent router. There is no fallback, retry-based
    escalation, prompt compression, or graph context selection.
    """

    def __init__(
        self,
        slm: ModelConfig,
        llm: ModelConfig,
        *,
        seed: int | None = None,
        capture_logprobs: bool = False,
    ) -> None:
        self.models = {"slm": slm, "llm": llm}
        self.capture_logprobs = bool(capture_logprobs)
        self._rng = random.Random(seed)
        self._clients: dict[str, OpenAI] = {}

    def choose_backend(self) -> str:
        """Make a 50/50 random decision without calling either model."""
        return self._rng.choice(("slm", "llm"))

    def _client(self, backend: str) -> OpenAI:
        if backend not in self._clients:
            cfg = self.models[backend]
            self._clients[backend] = OpenAI(
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                timeout=cfg.timeout,
                max_retries=cfg.max_retries,
            )
        return self._clients[backend]

    def route(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        backend: str | None = None,
        **completion_options: Any,
    ) -> RouteResult:
        """Forward messages to a randomly chosen or explicitly tested backend.

        backend=None   -> choose randomly (normal operation)
        backend='slm'  -> force local model for independent connection testing
        backend='llm'  -> force cloud model for independent connection testing

        Any additional parameters are passed to chat.completions.create,
        e.g. temperature or tools, if supported by the chosen provider.
        """
        if not messages:
            raise ValueError("messages must contain at least one message")
        if backend is None:
            backend = self.choose_backend()
        if backend not in self.models:
            raise ValueError("backend must be 'slm', 'llm', or None")

        cfg = self.models[backend]
        # Logprob requests are controlled only by capture_logprobs. Never
        # silently change the model's reasoning mode or retry a failed request.
        if "logprobs" in completion_options or "top_logprobs" in completion_options:
            raise ValueError("logprobs options are managed by capture_logprobs")
        logprobs_requested = False
        logprobs_note = None
        if self.capture_logprobs:
            host = urlsplit(cfg.base_url).hostname or ""
            model = cfg.model.lower()
            known_text_models = model.startswith(("gpt-4.1", "gpt-4o"))
            # GPT-5.4 requires explicit reasoning_effort='none' for logprobs;
            # do NOT change the user's model settings automatically.
            allowed_gpt54 = (model.startswith("gpt-5.4")
                             and completion_options.get("reasoning_effort") == "none")
            # Verified with the user's local OpenAI-compatible Ollama endpoint.
            # Do not generalize to other Ollama models/hosts without a probe.
            parsed_url = urlsplit(cfg.base_url)
            verified_ollama = (
                host in {"localhost", "127.0.0.1", "::1"}
                and parsed_url.port == 11434
                and parsed_url.path.rstrip("/") == "/v1"
                and model == "qwen2.5:7b"
            )
            if (host == "api.openai.com" and (known_text_models or allowed_gpt54)) or verified_ollama:
                completion_options["logprobs"] = True
                logprobs_requested = True
            elif host != "api.openai.com":
                logprobs_note = "Endpoint not verified for Chat Completions logprobs"
            else:
                logprobs_note = (
                    "Model/settings not verified for logprobs; use GPT-4.1-mini, "
                    "or explicitly configure compatible reasoning_effort='none'"
                )
        start = perf_counter()
        response = self._client(backend).chat.completions.create(
            model=cfg.model,
            messages=list(messages),
            **completion_options,
        )
        latency_ms = (perf_counter() - start) * 1000

        choice = response.choices[0]
        usage = response.usage
        return RouteResult(
            backend=backend,
            model=cfg.model,
            content=choice.message.content,
            latency_ms=round(latency_ms, 2),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=choice.finish_reason,
            raw_response=response,
            logprobs_requested=logprobs_requested,
            logprobs_note=logprobs_note,
        )

    def close(self) -> None:
        """Close any HTTP clients created by this router."""
        for client in self._clients.values():
            client.close()
        self._clients.clear()
