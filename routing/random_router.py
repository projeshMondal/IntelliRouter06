"""Standalone 50/50 SLM/LLM random router; no MACS or graph dependency."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class RouteResult:
    target: str
    model: str
    response: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None


class RouterCallError(RuntimeError):
    """Selected model failed; there was no automatic fallback."""

    def __init__(self, target: str, model: str, cause: Exception):
        self.target = target
        self.model = model
        super().__init__(f"{target.upper()} ({model}) request failed: {cause}")


class RandomRouter:
    """Select exactly one OpenAI-compatible Chat Completions endpoint per call.

    Clients can be injected for offline tests. No model scoring, graph access,
    auto-retries, fallback, context rewriting or workflow integration.
    """

    def __init__(
        self,
        *,
        slm_model: str = "mistral:7b",
        llm_model: str = "gpt-4.1-mini",
        slm_base_url: str = "http://localhost:11434/v1",
        llm_base_url: str | None = None,
        slm_api_key: str = "ollama",
        llm_api_key: str | None = None,
        slm_probability: float = 0.5,
        seed: int | None = None,
        slm_timeout_s: float = 180,
        llm_timeout_s: float = 90,
        slm_client: Any = None,
        llm_client: Any = None,
    ) -> None:
        if not 0.0 <= slm_probability <= 1.0:
            raise ValueError("slm_probability must be between 0 and 1")
        if not slm_model or not llm_model:
            raise ValueError("slm_model and llm_model are required")
        self.slm_model = slm_model
        self.llm_model = llm_model
        self.slm_base_url = slm_base_url
        self.llm_base_url = llm_base_url
        self.slm_api_key = slm_api_key
        self.llm_api_key = llm_api_key
        self.slm_probability = slm_probability
        self.slm_timeout_s = slm_timeout_s
        self.llm_timeout_s = llm_timeout_s
        self._rng = random.Random(seed)
        self._slm_client = slm_client
        self._llm_client = llm_client

    @classmethod
    def from_env(
        cls, *, seed: int | None = None, slm_probability: float = 0.5
    ) -> "RandomRouter":
        """Use environment variables rather than embedding credentials in code."""
        cloud_base_url = os.getenv("CLOUD_LLM_BASE_URL") or None
        cloud_key = os.getenv("CLOUD_LLM_API_KEY")
        if not cloud_key and cloud_base_url and "generativelanguage.googleapis.com" in cloud_base_url:
            cloud_key = os.getenv("GOOGLE_API_KEY")
        cloud_key = cloud_key or os.getenv("OPENAI_API_KEY")
        return cls(
            slm_model=os.getenv("SLM_MODEL", "mistral:7b"),
            slm_base_url=os.getenv("SLM_BASE_URL", "http://localhost:11434/v1"),
            llm_model=os.getenv("CLOUD_LLM_MODEL", "gpt-4.1-mini"),
            llm_base_url=cloud_base_url,
            llm_api_key=cloud_key,
            seed=seed,
            slm_probability=slm_probability,
        )

    def choose_target(self, *, force: str | None = None) -> str:
        """Random choice is made once per inference; force supports smoke tests."""
        if force is not None:
            if force not in ("slm", "llm"):
                raise ValueError("force must be 'slm', 'llm', or None")
            return force
        return "slm" if self._rng.random() < self.slm_probability else "llm"

    def _client(self, target: str) -> Any:
        if target == "slm":
            if self._slm_client is None:
                from openai import OpenAI
                self._slm_client = OpenAI(
                    base_url=self.slm_base_url,
                    api_key=self.slm_api_key,
                    timeout=self.slm_timeout_s,
                    max_retries=0,
                )
            return self._slm_client

        if self._llm_client is None:
            if not self.llm_api_key:
                raise ValueError(
                    "Cloud API key missing: set CLOUD_LLM_API_KEY "
                    "(or OPENAI_API_KEY, or GOOGLE_API_KEY for Gemini)."
                )
            from openai import OpenAI
            options = {
                "api_key": self.llm_api_key,
                "timeout": self.llm_timeout_s,
                "max_retries": 0,
            }
            if self.llm_base_url:
                options["base_url"] = self.llm_base_url
            self._llm_client = OpenAI(**options)
        return self._llm_client

    def route(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        *,
        force: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> RouteResult:
        """Invoke one text-only chat request. Keep message content/order unchanged.

        Pass a string for a single user message, or a list of system/user/assistant
        role-content dictionaries. Tool calls and streaming are out of scope.
        """
        if isinstance(prompt, str):
            if not prompt.strip():
                raise ValueError("prompt cannot be empty")
            messages = [{"role": "user", "content": prompt}]
        else:
            messages = []
            for message in prompt:
                if not isinstance(message, Mapping):
                    raise ValueError("messages must be role/content dictionaries")
                role, content = message.get("role"), message.get("content")
                if role not in ("system", "user", "assistant") or not isinstance(content, str):
                    raise ValueError("Each message needs a supported role and text content")
                messages.append({"role": role, "content": content})
            if not messages:
                raise ValueError("messages cannot be empty")
        if max_tokens is not None and max_tokens <= 0:
            raise ValueError("max_tokens must be positive")

        target = self.choose_target(force=force)
        model = self.slm_model if target == "slm" else self.llm_model
        client = self._client(target)
        kwargs = {"model": model, "messages": messages}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        start = perf_counter()
        try:
            result = client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise RouterCallError(target, model, exc) from exc
        elapsed_ms = (perf_counter() - start) * 1000

        choice = result.choices[0] if getattr(result, "choices", None) else None
        usage = getattr(result, "usage", None)
        return RouteResult(
            target=target,
            model=model,
            response=getattr(getattr(choice, "message", None), "content", None),
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            finish_reason=getattr(choice, "finish_reason", None),
        )
