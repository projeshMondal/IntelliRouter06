"""Notebook 11 observer: record post-response telemetry for both candidates.
Reuses the V2.2 paired evaluator; no changes to graph, routing, or scoring.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from threading import RLock
from .model_confidence import summarize_logprobs
from .paired_shadow import PairedShadowCapture, _safe_json


def _get(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


def input_hash(messages, options):
    return hashlib.sha256(_safe_json({'messages': messages, 'options': options}).encode()).hexdigest()


def telemetry(result, rates):
    confidence = summarize_logprobs(
        result.raw_response.choices[0], requested=result.logprobs_requested,
        unavailable_reason=result.logprobs_note, backend=result.backend, model=result.model)
    usage = _get(result.raw_response, 'usage')
    cached = _get(_get(usage, 'prompt_tokens_details'), 'cached_tokens')
    prompt, completion = result.prompt_tokens, result.completion_tokens
    rate = rates.get(result.model)
    cost = None
    cost_status = 'unavailable'
    if result.backend == 'slm':
        cost, cost_status = 0.0, 'local_no_external_api_charge'
    elif rate is not None and prompt is not None and completion is not None:
        if cached is None:
            cached_used = 0
            cost_status = 'estimated_no_cache_detail'
        else:
            cached_used = int(cached)
            cost_status = 'estimated'
        if 0 <= cached_used <= prompt:
            cost = ((prompt-cached_used)*rate['input'] + cached_used*rate['cached_input']
                    + completion*rate['output'])/1_000_000
        else:
            cost_status = 'invalid_token_usage'
    finish = getattr(result, 'finish_reason', None)
    generation = {'finish_reason':finish, 'generation_status':(
        'output_limit_reached' if finish == 'length' else
        'completed' if finish in ('stop', 'tool_calls') else 'other_or_unknown')}
    if finish == 'length':
        dump = getattr(result.raw_response, 'model_dump', None)
        if callable(dump):
            generation['raw_capped_response'] = dump(mode='json')
    return {**generation, 'backend':result.backend, 'model':result.model, 'latency_ms':result.latency_ms,
            'input_tokens':prompt, 'output_tokens':completion, 'cached_input_tokens':cached,
            'cost_usd':cost, 'cost_status':cost_status, 'confidence':confidence}


class _ShadowRouterObserver:
    def __init__(self, router, record):
        self.router, self.record = router, record
        self.models = router.models

    def route(self, messages, *, backend=None, **options):
        result = self.router.route(messages, backend=backend, **options)
        self.record(result, input_hash(messages, options))
        return result


class TrainingPairedCapture(PairedShadowCapture):
    """V2.2 shadow capture plus independent, model-specific telemetry.
    Shadow calls still execute only at flush, and never invoke tools.
    """
    def __init__(self, *, price_rates, **kwargs):
        super().__init__(**kwargs)
        self.price_rates = price_rates
        self.telemetry_path = Path(self.output_dir) / 'paired_telemetry.jsonl'
        self.evidence_path = Path(self.output_dir) / 'paired_inputs.jsonl'
        self._training_lock = RLock()

    def _write(self, path, row):
        with self._training_lock, path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str, allow_nan=False)+'\n')

    def _record(self, rid, result, digest):
        self._write(self.telemetry_path, {'inference_id':str(rid), 'input_sha256':digest,
                                          **telemetry(result, self.price_rates)})

    def submit(self, *, inference_id, router, messages, completion_options, primary_result, primary_message):
        digest = input_hash(messages, completion_options)
        self._record(inference_id, primary_result, digest)
        # Save the exact paired input/evidence for audit or later rejudging.
        context = self.judge_capture.peek(inference_id=str(inference_id))
        self._write(self.evidence_path, {'inference_id':str(inference_id), 'input_sha256':digest,
                                        'messages':messages, 'options':completion_options,
                                        'judge_context':context})
        return super().submit(inference_id=inference_id, router=router, messages=messages,
                              completion_options=completion_options, primary_result=primary_result,
                              primary_message=primary_message)

    def _run_shadow(self, rid, router, msgs, opts, context, primary_backend, primary_model, primary_message, digest):
        observer = _ShadowRouterObserver(router, lambda result, actual: self._record(rid, result, actual))
        return super()._run_shadow(rid, observer, msgs, opts, context, primary_backend,
                                   primary_model, primary_message, digest)
