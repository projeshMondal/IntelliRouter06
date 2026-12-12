"""Deferred paired generation + one V3.1 joint verdict. No V2.2 judge calls.

The existing graph/adapter use a context observer with the same callback
interface. The inherited paired capture queues the exact serialized input.
Compatibility CSVs contain projections of ONE joint evaluation, not separate
judge calls. Joint usage/cost is recorded only once, in joint_evaluations.jsonl.
"""
from __future__ import annotations
import csv
import json
from copy import deepcopy
from threading import RLock
from pathlib import Path
from time import perf_counter, sleep
from openai import APITimeoutError, APIConnectionError
from .training_data_capture import TrainingPairedCapture, input_hash
from .paired_shadow import FIELDS
from .joint_judge_v31 import PROMPT_VERSION

PRIMARY_FIELDS = (
    'inference_id','workflow_id','agent_id','backend','model','judge_model',
    'judge_prompt_version','judge_status','judge_quality_score','requirement_adherence',
    'action_correctness','grounding','step_progress','critical_error','tool_execution_status',
    'judge_raw_score','rule_check_status','rule_issues','judge_reason',
    'judge_context_truncated','judge_latency_ms','judge_input_tokens',
    'judge_cached_input_tokens','judge_output_tokens','judge_cost_usd','judge_error_type',
)


class JointContextCapture:
    """Callback-compatible context buffer: no API client, no judge executor."""
    def __init__(self):
        self._prompts = {}
        self._lock = RLock()
        self.started = self.completed = self.errors = 0
        self._closed = False

    def on_inference_start(self, *, inference_id, workflow_id, agent_id,
                           input_messages, work_context, tools=None):
        rid = str(inference_id)
        with self._lock:
            if self._closed or rid in self._prompts:
                raise ValueError(f'Closed/duplicate context {rid}')
            self._prompts[rid] = deepcopy(dict(workflow_id=str(workflow_id),
                agent_id=str(agent_id), input_messages=input_messages,
                work_context=work_context, tools=tools))
            self.started += 1

    def peek(self, *, inference_id):
        with self._lock:
            return deepcopy(self._prompts.get(str(inference_id)))

    def update_available_tools(self, *, inference_id, tools):
        with self._lock:
            ctx = self._prompts.get(str(inference_id))
            if ctx is not None and tools is not None:
                ctx['tools'] = deepcopy(tools)

    def on_inference_end(self, *, inference_id, message, backend, model):
        with self._lock:
            if self._prompts.pop(str(inference_id), None) is None:
                raise KeyError(f'End without context {inference_id}')
            self.completed += 1

    def on_inference_error(self, *, inference_id):
        with self._lock:
            if self._prompts.pop(str(inference_id), None) is not None:
                self.errors += 1

    def flush(self):
        with self._lock:
            self._closed = True
            return dict(started=self.started, completed=self.completed,
                        model_errors=self.errors, unmatched_starts=len(self._prompts),
                        independent_judge_calls=0)


def _shadow_message(result):
    """Preserve parsed tool calls and invalid arguments as in paired_shadow.py."""
    message = result.raw_response.choices[0].message
    calls, invalid = [], []
    for call in getattr(message, 'tool_calls', None) or []:
        f = getattr(call, 'function', None)
        name, cid = getattr(f, 'name', None), getattr(call, 'id', None)
        args = getattr(f, 'arguments', None)
        try:
            parsed = json.loads(args)
            if not isinstance(parsed, dict) or not name or not cid:
                raise ValueError('Missing name/ID or non-object arguments')
            calls.append(dict(name=name,id=cid,args=parsed))
        except (TypeError, ValueError) as exc:
            invalid.append(dict(name=name,id=cid,args=args,error=str(exc)))
    return dict(type='ai',content=result.content or '',tool_calls=calls,invalid_tool_calls=invalid)


def _csv_append(path, fields, row):
    with Path(path).open('a', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)


def _projection(r, backend, status):
    v = r.get(backend) or {}
    return {**v, 'judge_status':v.get('judge_status', status),
            'rule_issues':'; '.join(v.get('rule_issues') or [])}


class JointTrainingCapture(TrainingPairedCapture):
    """Use existing submit/flush and telemetry, but replace the worker entirely.

    No inherited independent evaluation or pairwise preference request is run.
    Deferred shadow execution cannot affect the primary workflow.
    """
    def __init__(self, *, judge, judge_capture, output_dir, price_rates,
                 max_workers=1, temperature=0.0, order_seed=42):
        super().__init__(judge=judge, judge_capture=judge_capture, output_dir=output_dir,
                         price_rates=price_rates, max_workers=max_workers,
                         enable_pairwise=False, defer_until_flush=True, temperature=temperature)
        self.order_seed = order_seed
        self.joint_path = self.output_dir/'joint_evaluations.jsonl'
        self.candidate_path = self.output_dir/'joint_candidates.jsonl'
        self.primary_path = self.output_dir/'llm_judge.csv'
        self.primary_details_path = self.output_dir/'llm_judge_details.jsonl'

    def _run_shadow(self, rid, router, msgs, opts, context, primary_backend,
                    primary_model, primary_message, digest):
        other = 'slm' if primary_backend == 'llm' else 'llm'
        base = dict(inference_id=rid, workflow_id=context['workflow_id'],
                    agent_id=context['agent_id'], primary_backend=primary_backend,
                    primary_model=primary_model, shadow_backend=other,
                    shadow_model=router.models[other].model, input_sha256=digest)
        
        with self._lock:
            current = len(self._written) + 1
            total = len(self._futures) + len(self._pending)

        progress = f"{current:03d}/{total:03d}"

        print(
            f"[SHADOW {progress}] "
            f"{base['agent_id']} | "
            f"Backend: {other.upper()} | "
            f"Model: {base['shadow_model']} | Started",
            flush=True
        )
        shadow_message = None
        shadow_meta = {}
        shadow_attempts = []
        # Distinguish a failed generation from a failed judge; never give zero
        # scores to absent candidates or fabricate API usage on errors.
        try:
            if input_hash(msgs, opts) != digest:
                raise ValueError('Frozen pair hash mismatch')
            for shadow_attempt in range(1, 3):
                attempt_started = perf_counter()
                try:
                    result = router.route(msgs, backend=other, **opts)
                except Exception as exc:
                    shadow_attempts.append(dict(attempt=shadow_attempt, status='error',
                        error_type=type(exc).__name__, error_message=str(exc)[:1000],
                        elapsed_ms=(perf_counter()-attempt_started)*1000))
                    if shadow_attempt == 2 or not isinstance(exc, (APITimeoutError, APIConnectionError)):
                        raise
                    print(f"[SHADOW {progress}] Retry after {type(exc).__name__}", flush=True)
                    sleep(2)
                else:
                    shadow_attempts.append(dict(attempt=shadow_attempt, status='completed',
                        elapsed_ms=(perf_counter()-attempt_started)*1000))
                    break
            if result.backend != other or result.model != base['shadow_model']:
                raise ValueError('Shadow backend/model mismatch')
            self._record(rid, result, input_hash(msgs, opts))
            shadow_message = _shadow_message(result)
            shadow_meta = dict(shadow_model_latency_ms=result.latency_ms,
                               shadow_prompt_tokens=result.prompt_tokens,
                               shadow_completion_tokens=result.completion_tokens)
        except Exception as exc:
            joint = dict(joint_status='shadow_error', judge_api_calls=0,
                         judge_error_type=type(exc).__name__, judge_error_message=str(exc)[:1000])
        else:
            print(
                f"[SHADOW {progress}] Completed | "
                f"Latency: {result.latency_ms / 1000:.2f}s | "
                f"Input tokens: {result.prompt_tokens} | "
                f"Output tokens: {result.completion_tokens}",
                flush=True
            )

            print(
                f"[JUDGE  {progress}] "
                f"Model: {self.judge.config.model} | Started",
                flush=True
            )

            candidates = {primary_backend:primary_message, other:shadow_message}
            # Save both outputs BEFORE the joint API request for offline recovery.
            self._write(self.candidate_path,{**base, 'primary_message':primary_message,
                                             'shadow_message':shadow_message})
            try:
                # joint = self.judge.evaluate_pair(inference_id=rid,
                #     input_messages=context['input_messages'], work_context=context.get('work_context'),
                #     tools=context.get('tools'), llm_response=candidates['llm'],
                #     slm_response=candidates['slm'], order_seed=self.order_seed)
                judge_failures = []

                for attempt in range(1, 3):
                    try:
                        joint = self.judge.evaluate_pair(
                            inference_id=rid,
                            input_messages=context['input_messages'],
                            work_context=context.get('work_context'),
                            tools=context.get('tools'),
                            llm_response=candidates['llm'],
                            slm_response=candidates['slm'],
                            order_seed=self.order_seed
                        )

                        joint["judge_evaluation_attempts"] = attempt
                        joint["judge_failed_attempts"] = judge_failures

                        break

                    except ValueError as exc:
                        judge_failures.append(str(exc))

                        retryable = str(exc) in {
                            "Identical candidates require one shared verdict",
                            "Non-identical candidates require two verdicts",
                            "Joint judge returned no parsed verdict"
                        }

                        if not retryable or attempt == 2:
                            raise

                        print(
                            f"[JUDGE {progress}] "
                            f"Retrying after invalid judge response | {exc}",
                            flush=True
                        )


                if joint.get('judge_prompt_version') != PROMPT_VERSION:
                    raise ValueError('Unexpected joint judge version')
            except Exception as exc:
                # joint = dict(joint_status='error', judge_api_calls=None,
                #              judge_error_type=type(exc).__name__)
                joint = dict(
                    joint_status='error',
                    judge_api_calls=None,
                    judge_error_type=type(exc).__name__,
                    judge_error_message=str(exc)
                )

                print(
                    f"[JUDGE {progress}] ERROR | "
                    f"{type(exc).__name__}: {exc}",
                    flush=True
                )
        joint['shadow_generation_attempts'] = shadow_attempts
        joint.update(judge_model=self.judge.config.model, judge_prompt_version=PROMPT_VERSION)
        status = joint['joint_status']
        p = _projection(joint, primary_backend, status)
        s = _projection(joint, other, status)
        primary = dict(inference_id=rid,workflow_id=base['workflow_id'],agent_id=base['agent_id'],
                       backend=primary_backend,model=primary_model,judge_model=self.judge.config.model,
                       judge_prompt_version=PROMPT_VERSION,judge_context_truncated=joint.get('judge_context_truncated'),
                       judge_error_type=joint.get('judge_error_type'), **p)
        shadow = {**base, **shadow_meta, 'shadow_status':s['judge_status'],
                  'shadow_error_type':joint.get('judge_error_type')}
        for k in ('judge_quality_score','judge_raw_score','requirement_adherence','action_correctness',
                  'grounding','step_progress','critical_error','rule_check_status','rule_issues',
                  'tool_execution_status','judge_reason'):
            dest = 'shadow_'+(k.removeprefix('judge_') if k in ('judge_quality_score','judge_raw_score') else k)
            shadow[dest] = s.get(k)
        # Preserve the same assembler's input format, but joint cost/latency
        # are NOT duplicated across the projections; read joint_path instead.
        with self._lock:
            self._write(self.joint_path,{**base,**joint})
            _csv_append(self.primary_path, PRIMARY_FIELDS, primary)
            self._write(self.primary_details_path,{'schema_version':3,**primary})
            _csv_append(self.csv_path, FIELDS, shadow)
            self._write(self.jsonl_path,{'schema_version':3,**shadow,
                        'primary_message':primary_message,'shadow_message':shadow_message,
                        'judge_prompt_version':PROMPT_VERSION,'joint_status':status})
            self._written.add(rid)

        llm_score = (joint.get("llm") or {}).get("judge_quality_score")
        slm_score = (joint.get("slm") or {}).get("judge_quality_score")
        judge_ms = joint.get("judge_latency_ms")

        llm_display = (
            f"{llm_score:.4f}" if llm_score is not None else "N/A"
        )
        slm_display = (
            f"{slm_score:.4f}" if slm_score is not None else "N/A"
        )
        latency_display = (
            f"{judge_ms / 1000:.2f}s" if judge_ms is not None else "N/A"
        )

        print(
            f"[PAIR   {progress}] "
            f"Status: {status} | "
            f"LLM Score: {llm_display} | "
            f"SLM Score: {slm_display} | "
            f"Judge Latency: {latency_display}",
            flush=True
        )

        print("-" * 100, flush=True)
