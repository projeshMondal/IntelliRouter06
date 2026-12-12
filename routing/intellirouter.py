"""IntelliRouter: provider-neutral, inference-level model dispatch.

Stage 1: random SLM/LLM selection through OpenAI-compatible Chat Completions.

Design boundaries:
- Model IDs, API base URLs, credentials env names, and policies are configured
  by the caller (typically a Jupyter notebook).
- Only the API-key *environment-variable names* for known providers are mapped
  here; secrets are read only when the selected model is invoked.
- No dependency on MACS, LangGraph, execution graphs, or their input contracts.
- The routing policy is interchangeable, so later work can add graph-aware
  routing without rewriting the model gateway or IntelliRouter interface.
- No implicit fallback: a failure of the selected model stays a failure.

Requires Python >= 3.10 and the 'openai' Python package for live inference.
"""

from __future__ import annotations

import os
import random
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock
from time import perf_counter
from typing import Any, Callable, Mapping, Protocol, Sequence
from uuid import uuid4


# Names are the only provider-specific values built into the implementation.
# Actual model IDs and endpoints belong in the notebook/configuration.
DEFAULT_CREDENTIAL_ENV: Mapping[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GOOGLE_API_KEY",
}
SUPPORTED_PROVIDERS = frozenset(
    ("openai", "gemini", "ollama", "openai_compatible")
)
SUPPORTED_MESSAGE_ROLES = frozenset(
    ("system", "developer", "user", "assistant", "tool")
)


class RouterError(Exception):
    """Base exception for IntelliRouter."""


class RouterConfigurationError(RouterError, ValueError):
    """An endpoint, request, or routing configuration is invalid."""


class ModelInvocationError(RouterError, RuntimeError):
    """The selected model failed. No automatic rerouting took place."""

    def __init__(self, target: str, model_id: str, cause: Exception):
        self.target = target
        self.model_id = model_id
        super().__init__(f"Selected {target} model '{model_id}' failed: {cause}")


@dataclass(frozen=True)
class ModelConfig:
    """All provider/model details come from the caller, not from router code.

    provider='openai': default OpenAI endpoint; uses OPENAI_API_KEY.
    provider='gemini': caller supplies Google's compatible base_url; uses
                       GOOGLE_API_KEY.
    provider='ollama': caller supplies local base_url; no key required locally.
    provider='openai_compatible': custom endpoint and api_key_env are required.

    api_key_env optionally overrides the provider's standard env variable.
    """

    provider: str
    model_id: str
    base_url: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 120.0
    max_retries: int = 0

    def __post_init__(self) -> None:
        if self.provider not in SUPPORTED_PROVIDERS:
            raise RouterConfigurationError(
                f"Unsupported provider '{self.provider}'; "
                f"choose from {sorted(SUPPORTED_PROVIDERS)}"
            )
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise RouterConfigurationError("model_id must be a nonempty string")
        if self.provider != "openai" and not self.base_url:
            raise RouterConfigurationError(
                f"base_url is required for provider '{self.provider}'"
            )
        if self.base_url is not None and not self.base_url.startswith(("http://", "https://")):
            raise RouterConfigurationError("base_url must be an HTTP(S) URL")
        if self.provider == "openai_compatible" and not self.api_key_env:
            raise RouterConfigurationError(
                "api_key_env is required for openai_compatible providers"
            )
        if self.api_key_env is not None and not self.api_key_env.strip():
            raise RouterConfigurationError("api_key_env cannot be blank")
        if not isinstance(self.timeout_seconds, (int, float)) or self.timeout_seconds <= 0:
            raise RouterConfigurationError("timeout_seconds must be positive")
        if not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise RouterConfigurationError("max_retries must be a nonnegative integer")


@dataclass(frozen=True)
class InferenceRequest:
    """One candidate inference. metadata is router-only, not sent to the model.

    messages use OpenAI Chat Completions role/content dictionaries.
    parameters contains provider-supported Chat Completions options, e.g.
    temperature, max_tokens, tools or tool_choice.
    """

    messages: Sequence[Mapping[str, Any]]
    parameters: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=lambda: uuid4().hex)

    def __post_init__(self) -> None:
        if not isinstance(self.messages, (list, tuple)) or not self.messages:
            raise RouterConfigurationError("messages must be a nonempty list or tuple")
        for index, message in enumerate(self.messages):
            if not isinstance(message, Mapping):
                raise RouterConfigurationError(f"messages[{index}] must be a dictionary")
            if message.get("role") not in SUPPORTED_MESSAGE_ROLES:
                raise RouterConfigurationError(f"messages[{index}] has an invalid role")
            if "content" not in message and "tool_calls" not in message:
                raise RouterConfigurationError(
                    f"messages[{index}] needs content or tool_calls"
                )
        if not isinstance(self.parameters, Mapping):
            raise RouterConfigurationError("parameters must be a mapping")
        if not isinstance(self.metadata, Mapping):
            raise RouterConfigurationError("metadata must be a mapping")
        forbidden = {"model", "messages", "stream", "n", "api_key", "base_url"}
        overlap = forbidden.intersection(self.parameters)
        if overlap:
            raise RouterConfigurationError(
                f"parameters cannot override router-controlled fields: {sorted(overlap)}"
            )
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise RouterConfigurationError("request_id must be a nonempty string")

    @classmethod
    def from_text(cls, prompt: str, **kwargs: Any) -> "InferenceRequest":
        """Convenience for a one-message notebook smoke test."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise RouterConfigurationError("prompt must be a nonempty string")
        return cls(messages=[{"role": "user", "content": prompt}], **kwargs)


@dataclass(frozen=True)
class RoutingDecision:
    target: str                        # 'slm' or 'llm'
    policy_name: str                   # 'random', 'manual', or future policy
    reason: str                        # descriptive explanation, not a claim of quality


class RoutingPolicy(Protocol):
    """Replace this policy later with graph-aware or confidence-aware routing."""

    def select(self, request: InferenceRequest) -> RoutingDecision: ...


class RandomRoutingPolicy:
    """Independent Bernoulli choice for each inference (reproducible with seed)."""

    def __init__(self, *, slm_probability: float = 0.5, seed: int | None = None):
        if not isinstance(slm_probability, (int, float)) or not 0 <= slm_probability <= 1:
            raise RouterConfigurationError("slm_probability must lie in [0, 1]")
        self.slm_probability = float(slm_probability)
        self._rng = random.Random(seed)
        self._lock = Lock()

    def select(self, request: InferenceRequest) -> RoutingDecision:
        with self._lock:
            draw = self._rng.random()
        target = "slm" if draw < self.slm_probability else "llm"
        return RoutingDecision(
            target=target,
            policy_name="random",
            reason=f"Random selection; P(SLM)={self.slm_probability:.2f}",
        )


@dataclass(frozen=True)
class ModelResponse:
    """Provider-normalized model response (no API credentials)."""

    text: str | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None
    finish_reason: str | None
    response_model_id: str | None
    tool_calls: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class InferenceResult:
    request_id: str
    decision: RoutingDecision
    provider: str
    model_id: str
    response: ModelResponse


class OpenAIChatCompletionsGateway:
    """Invokes any configured OpenAI-compatible Chat Completions endpoint.

    client_factory can be injected for unit tests (no API or Ollama needed).
    Clients are created lazily: selecting SLM does not require the cloud key.
    """

    def __init__(self, *, client_factory: Callable[..., Any] | None = None):
        self._client_factory = client_factory
        self._clients: dict[str, Any] = {}
        self._lock = Lock()

    @staticmethod
    def _api_key(config: ModelConfig) -> str:
        env_name = config.api_key_env or DEFAULT_CREDENTIAL_ENV.get(config.provider)
        if env_name:
            value = os.environ.get(env_name)
            if not value:
                raise RouterConfigurationError(
                    f"Missing {env_name} environment variable for {config.provider}"
                )
            return value
        # The OpenAI SDK requires a nonempty token string; local Ollama ignores it.
        if config.provider == "ollama":
            return "ollama"
        raise RouterConfigurationError(
            f"No API key environment variable configured for {config.provider}"
        )

    def _get_client(self, target: str, config: ModelConfig) -> Any:
        with self._lock:
            if target in self._clients:
                return self._clients[target]
            if self._client_factory is None:
                try:
                    from openai import OpenAI
                except ImportError as exc:
                    raise RouterConfigurationError(
                        "Install the OpenAI SDK in the project with: uv add openai"
                    ) from exc
                factory = OpenAI
            else:
                factory = self._client_factory
            settings: dict[str, Any] = {
                "api_key": self._api_key(config),
                "timeout": config.timeout_seconds,
                "max_retries": config.max_retries,
            }
            if config.base_url is not None:
                settings["base_url"] = config.base_url
            client = factory(**settings)
            self._clients[target] = client
            return client

    def complete(self, target: str, config: ModelConfig, request: InferenceRequest) -> ModelResponse:
        client = self._get_client(target, config)
        payload = {
            "model": config.model_id,
            "messages": deepcopy([dict(message) for message in request.messages]),
            **deepcopy(dict(request.parameters)),
        }
        start = perf_counter()
        completion = client.chat.completions.create(**payload)
        elapsed_ms = round((perf_counter() - start) * 1000.0, 2)
        if not getattr(completion, "choices", None):
            raise RuntimeError("Provider returned a completion with no choices")
        choice = completion.choices[0]
        message = choice.message
        usage = getattr(completion, "usage", None)
        tool_calls = []
        for call in (getattr(message, "tool_calls", None) or []):
            if isinstance(call, Mapping):
                tool_calls.append(dict(call))
            elif hasattr(call, "model_dump"):
                tool_calls.append(call.model_dump(exclude_none=True))
            else:
                tool_calls.append({"value": str(call)})
        return ModelResponse(
            text=getattr(message, "content", None),
            latency_ms=elapsed_ms,
            input_tokens=getattr(usage, "prompt_tokens", None),
            output_tokens=getattr(usage, "completion_tokens", None),
            total_tokens=getattr(usage, "total_tokens", None),
            finish_reason=getattr(choice, "finish_reason", None),
            response_model_id=getattr(completion, "model", None),
            tool_calls=tuple(tool_calls),
        )


class IntelliRouter:
    """Stable entry point: policy selects model; gateway invokes that model."""

    def __init__(
        self,
        *,
        slm: ModelConfig,
        llm: ModelConfig,
        policy: RoutingPolicy,
        gateway: OpenAIChatCompletionsGateway | None = None,
    ):
        if not isinstance(slm, ModelConfig) or not isinstance(llm, ModelConfig):
            raise RouterConfigurationError("slm and llm must both be ModelConfig")
        self.models = {"slm": slm, "llm": llm}
        self.policy = policy
        self.gateway = gateway or OpenAIChatCompletionsGateway()

    def route(
        self,
        request: InferenceRequest,
        *,
        force_target: str | None = None,
    ) -> InferenceResult:
        """Select one model and make exactly one gateway call; no fallback."""
        if not isinstance(request, InferenceRequest):
            raise RouterConfigurationError("route expects an InferenceRequest")
        if force_target is not None:
            if force_target not in self.models:
                raise RouterConfigurationError("force_target must be 'slm' or 'llm'")
            decision = RoutingDecision(
                target=force_target,
                policy_name="manual",
                reason="Explicit smoke-test override",
            )
        else:
            decision = self.policy.select(request)
            if not isinstance(decision, RoutingDecision):
                raise RouterConfigurationError("Routing policy must return RoutingDecision")
            if decision.target not in self.models:
                raise RouterConfigurationError(
                    f"Routing policy selected unknown target: {decision.target}"
                )
        config = self.models[decision.target]
        try:
            response = self.gateway.complete(decision.target, config, request)
        except RouterConfigurationError:
            raise
        except Exception as exc:
            raise ModelInvocationError(decision.target, config.model_id, exc) from exc
        return InferenceResult(
            request_id=request.request_id,
            decision=decision,
            provider=config.provider,
            model_id=config.model_id,
            response=response,
        )
