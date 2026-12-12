"""LangChain integration for the frozen runtime policy."""
from __future__ import annotations
from pathlib import Path
from threading import RLock
from time import perf_counter
import json
from pydantic import PrivateAttr
from .frozen_runtime import FrozenRuntimePolicy
from .langchain_adapter import (RandomRouterChatModel, _to_openai_messages,
                                _from_openai_result)
from .generation_guard import OutputLimitReached

class RuntimeRouterChatModel(RandomRouterChatModel):
    """Preserve the existing message/tool adapter; use one backend per inference."""
    _policy: FrozenRuntimePolicy | None = PrivateAttr(default=None)
    _decision_log: Path = PrivateAttr()
    _log_lock: RLock = PrivateAttr(default_factory=RLock)
    _temperature: float = PrivateAttr(default=0.0)

    def __init__(self, router, *, decision_log, policy=None, forced_backend=None,
                 max_output_tokens=1024, temperature=0.0, **kwargs):
        if (policy is None) == (forced_backend is None):
            raise ValueError('Choose exactly one of frozen policy or forced backend')
        super().__init__(router, forced_backend=forced_backend,
                         max_output_tokens=max_output_tokens, cache=False, **kwargs)
        self._policy = policy
        self._decision_log = Path(decision_log)
        self._decision_log.parent.mkdir(parents=True, exist_ok=True)
        self._temperature = float(temperature)

    @property
    def _llm_type(self):
        return 'intellirouter-frozen-v2-chat'

    @property
    def _identifying_params(self):
        return {'routing': self._policy.frozen.spec['model'] if self._policy else 'fixed',
                'forced_backend': self._forced_backend}

    def configure_evaluation_capture(self, **kwargs):
        raise RuntimeError('Training observers are disabled in Stage 35')

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        options = dict(kwargs)
        if stop is not None:
            options['stop'] = stop
        if options.pop('stream', False):
            raise NotImplementedError('Streaming is not implemented')
        if 'max_completion_tokens' in options or options.get('max_tokens', self._max_output_tokens) != self._max_output_tokens:
            raise ValueError('Conflicting output budget')
        options['max_tokens'] = self._max_output_tokens
        if options.get('temperature', self._temperature) != self._temperature:
            raise ValueError('Conflicting temperature')
        options['temperature'] = self._temperature
        rid = str(getattr(run_manager, 'run_id', '') or '')
        if not rid:
            raise ValueError('Missing LangChain inference ID')
        if self._policy is not None:
            row = self._policy.choose(rid)
        else:
            row = dict(policy='always_' + self._forced_backend, backend=self._forced_backend,
                       decision_status='fixed', score=None, threshold=None,
                       fallback_reason=None, decision_ms=0.0)
        row['inference_id'] = rid
        row['api_status'] = 'not_dispatched'
        start = perf_counter()
        try:
            t = perf_counter()
            api_messages = _to_openai_messages(messages)
            row['request_prepare_ms'] = (perf_counter()-t)*1000
            result = self._router.route(api_messages, backend=row['backend'], **options)
            usage = getattr(result.raw_response, 'usage', None)
            details = getattr(usage, 'prompt_tokens_details', None)
            row.update(api_status='ok', actual_backend=result.backend, actual_model=result.model,
                       api_latency_ms=result.latency_ms, prompt_tokens=result.prompt_tokens,
                       completion_tokens=result.completion_tokens,
                       cached_input_tokens=getattr(details, 'cached_tokens', None),
                       finish_reason=result.finish_reason)
            if result.backend != row['backend']:
                raise RuntimeError('Backend dispatch mismatch')
            t = perf_counter()
            primary = _from_openai_result(result, confidence_enabled=self._router.capture_logprobs)
            row['response_conversion_ms'] = (perf_counter()-t)*1000
            if result.finish_reason == 'length':
                row['api_status'] = 'output_limit'
                raise OutputLimitReached(rid, result.backend, self._max_output_tokens)
            return primary
        except Exception as exc:
            if row['api_status'] != 'output_limit':
                row['api_status'] = 'error'
            row['error_type'] = type(exc).__name__
            raise
        finally:
            row['dispatch_adapter_ms'] = (perf_counter() - start) * 1000
            with self._log_lock, self._decision_log.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
