"""Post-response token-logprob metrics for IntelliRouter05.

A confidence score here is the geometric mean of probabilities of tokens
returned by the provider. It is NOT task correctness probability,
not a pre-execution prediction. Token coverage is provider-specific; Ollama
may include serialized tool calls in logprobs.content.

No additional model call is made. Availability is provider/model/response dependent.
"""
from __future__ import annotations

import math
from time import perf_counter_ns
from typing import Any


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def summarize_logprobs(
    choice: Any,
    *,
    requested: bool,
    unavailable_reason: str | None = None,
    backend: str,
    model: str,
) -> dict[str, Any]:
    """Summarize *observed* selected response-token logprobs; never invent data.

    Important: Use the provider-returned logprobs.content tokens. Ollama may
    include serialized tool calls even when message.content is empty. Missing
    data yields None and a status; coverage is not assumed comparable.
    """
    start = perf_counter_ns()
    result: dict[str, Any] = {
        "backend": backend,
        "model": model,
        "logprobs_requested": requested,
        "status": "unavailable",
        "token_count": 0,
        "mean_logprob": None,
        "geometric_mean_token_probability": None,
        "min_token_probability": None,
        "sequence_logprob": None,
        "finish_reason": _get(choice, "finish_reason"),
        "note": None,
    }
    if not requested:
        result["status"] = "not_requested_unsupported" if unavailable_reason else "not_requested"
        result["note"] = unavailable_reason or "Logprobs were not requested"
    else:
        logprobs = _get(choice, "logprobs")
        content = _get(logprobs, "content")
        if not content:
            result["status"] = "unavailable"
            result["note"] = (
                "No content-token logprobs returned. A tool-call-only response "
                "may have no observable content tokens."
            )
        else:
            numbers: list[float] = []
            for token in content:
                value = _get(token, "logprob")
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    numbers = []
                    break
                fvalue = float(value)
                if not math.isfinite(fvalue) or fvalue > 0 or fvalue <= -9999:
                    numbers = []
                    break
                numbers.append(fvalue)
            if numbers and len(numbers) == len(content):
                total = math.fsum(numbers)
                mean = total / len(numbers)
                result.update({
                    "status": "available",
                    "token_count": len(numbers),
                    "mean_logprob": mean,
                    "geometric_mean_token_probability": math.exp(mean),
                    "min_token_probability": math.exp(min(numbers)),
                    "sequence_logprob": total,
                })
            else:
                result["status"] = "invalid_logprob_data"
                result["note"] = "Provider returned missing, nonfinite, positive, or sentinel logprob values"
    result["confidence_compute_ms"] = (perf_counter_ns() - start) / 1_000_000.0
    return result
