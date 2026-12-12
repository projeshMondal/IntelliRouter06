"""Offline experiment on already captured paired responses; never writes V2 data."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from .joint_judge import PROMPT_VERSION, JOINT_PROMPT, canonical_json, canonical_candidate


def _digest(value):
    return hashlib.sha256(canonical_json(value).encode('utf-8')).hexdigest()


def _read_jsonl(path):
    rows = {}
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            rid = r['inference_id']
            if rid in rows:
                raise ValueError(f'Duplicate inference ID {rid} in {path}')
            rows[rid] = r
    return rows


def _read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        rows = {}
        for r in csv.DictReader(f):
            rid = r['inference_id']
            if rid in rows:
                raise ValueError(f'Duplicate inference ID {rid} in {path}')
            rows[rid] = r
    return rows


def _number(value):
    return float(value) if value not in ('', None) else None


def _bool(value):
    if value in (True, 'True', 'true', '1'):
        return True
    if value in (False, 'False', 'false', '0'):
        return False
    return None


def _old_record(row, shadow=False):
    prefix = 'shadow_' if shadow else ''
    return dict(score=_number(row.get('shadow_quality_score' if shadow else 'judge_quality_score')),
                status=row.get('shadow_status' if shadow else 'judge_status'),
                critical_error=_bool(row.get(prefix+'critical_error')),
                reason=row.get('shadow_judge_reason' if shadow else 'judge_reason'),
                rule_check_status=row.get(prefix+'rule_check_status'),
                cost_usd=_number(row.get(prefix+'judge_cost_usd')),
                latency_ms=_number(row.get(prefix+'judge_latency_ms')))


def load_trial(trial_dir):
    """Strict join by raw inference ID, validate pair input hash, task, backend, versions."""
    p = Path(trial_dir)
    manifest = json.loads((p/'trial_manifest.json').read_text(encoding='utf-8'))
    if manifest['judge_prompt_version'] != 'step_quality_v2.2':
        raise ValueError(f'Expected V2.2 baseline: {p}')
    if manifest['run_status'] != 'completed':
        raise ValueError(f'Expected completed source trial: {p}')
    inputs = _read_jsonl(p/'paired_inputs.jsonl')
    pairs = _read_jsonl(p/'paired_shadow_details.jsonl')
    primary = _read_csv(p/'llm_judge.csv')
    features = _read_csv(p/'inference_features.csv')
    if not (set(inputs)==set(pairs)==set(primary)==set(features)):
        raise ValueError(f'Input, pair, feature or judge IDs disagree in {p}')
    records = []
    for rid in sorted(inputs, key=lambda k:int(features[k]['capture_order'])):
        i, s, old, f = inputs[rid], pairs[rid], primary[rid], features[rid]
        ctx = i['judge_context']
        if not isinstance(ctx, dict) or not isinstance(ctx.get('input_messages'),list):
            raise ValueError(f'Missing frozen judge context {rid}')
        digest = hashlib.sha256(json.dumps({'messages':i['messages'],'options':i['options']},
                              ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
        if digest != i['input_sha256'] or digest != s['input_sha256']:
            raise ValueError(f'Pair input hash mismatch {rid}')
        mode = manifest['primary_backend']
        other = 'slm' if mode=='llm' else 'llm'
        if mode not in ('slm','llm') or s['primary_backend']!=mode or s['shadow_backend']!=other or old['backend']!=mode:
            raise ValueError(f'Backend mismatch {rid}')
        if any(str(x)!=str(manifest['task_id']) for x in (ctx['workflow_id'],s['workflow_id'],old['workflow_id'],f['workflow_id'])):
            raise ValueError(f'Task mismatch {rid}')
        if len({ctx['agent_id'],s['agent_id'],old['agent_id'],f['agent_id']})!=1:
            raise ValueError(f'Agent mismatch {rid}')
        if old['judge_prompt_version']!=manifest['judge_prompt_version'] or old['judge_model']!=manifest['judge_model']:
            raise ValueError(f'V2 judge config mismatch {rid}')
        if s['primary_message'] is None or s['shadow_message'] is None:
            raise ValueError(f'Missing candidate {rid}')
        candidates = {mode:s['primary_message'],other:s['shadow_message']}
        # Exactly the frozen context V2 used, not later workflow results.
        tools = i['options'].get('tools')
        if tools is None:
            tools = ctx.get('tools')
        args = dict(inference_id=rid,input_messages=ctx['input_messages'],
                    work_context=ctx.get('work_context'),tools=tools,
                    llm_response=candidates['llm'],slm_response=candidates['slm'])
        records.append(dict(dataset=manifest['dataset'],domain=manifest['domain'],split=manifest['split'],
                            task_id=manifest['task_id'],trial_id=manifest['trial_id'],inference_id=rid,
                            primary_backend=mode,agent_id=f['agent_id'],capture_order=int(f['capture_order']),
                            input_sha256=digest,source_sha256=_digest(args),
                            baseline_model=manifest['judge_model'],baseline_version=manifest['judge_prompt_version'],
                            baseline={mode:_old_record(old),other:_old_record(s,True)},args=args))
    return records


def config_hash(judge, order_seed):
    return _digest({'config':asdict(judge.config),'prompt_version':PROMPT_VERSION,'prompt':JOINT_PROMPT,'order_seed':order_seed})[:16]


def _atomic_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    os.replace(tmp,path)


def evaluate_record(record, judge, output_dir, *, order_seed=42, reverse=False, resume=True):
    variant = 'reverse' if reverse else 'base'
    cfg = config_hash(judge,order_seed)
    path = Path(output_dir)/cfg/'records'/variant/record['trial_id']/(record['inference_id']+'.json')
    if resume and path.exists():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if previous['source_sha256']!=record['source_sha256']:
            raise ValueError(f'Source evidence changed for {path}')
        if previous['result']['joint_status'] in ('scored','insufficient_evidence'):
            return previous
    base = {k:v for k,v in record.items() if k!='args'}
    base.update(order_variant=variant,config_hash=cfg)
    started = perf_counter()
    try:
        result = judge.evaluate_pair(**record['args'],order_seed=order_seed,reverse=reverse)
    except Exception as exc:
        result = dict(joint_status='error',judge_error_type=type(exc).__name__,
                      judge_model=judge.config.model,judge_prompt_version=PROMPT_VERSION,
                      judge_latency_ms=(perf_counter()-started)*1000,judge_api_calls=None,
                      judge_cost_usd=None)
    out = dict(**base,result=result)
    _atomic_json(path,out)
    return out


def flatten(record):
    r = record['result']; old = record['baseline']
    row = {k:v for k,v in record.items() if k not in ('result','baseline')}
    row.update({k:v for k,v in r.items() if k not in ('llm','slm')})
    for b in ('llm','slm'):
        for k,v in old[b].items():
            row[f'{b}_v22_{k}']=v
        v3=r.get(b,{})
        for k in ('judge_status','judge_quality_score','judge_raw_score','requirement_adherence',
                  'action_correctness','grounding','step_progress','critical_error','rule_check_status',
                  'rule_issues','tool_execution_status','judge_reason'):
            value=v3.get(k)
            row[f'{b}_v3_{k}']=json.dumps(value,ensure_ascii=False) if isinstance(value,list) else value
    if all(old[b]['cost_usd'] is not None for b in ('llm','slm')):
        row['v22_total_judge_cost_usd']=sum(old[b]['cost_usd'] for b in ('llm','slm'))
    if all(old[b]['latency_ms'] is not None for b in ('llm','slm')):
        row['v22_sum_judge_latency_ms']=sum(old[b]['latency_ms'] for b in ('llm','slm'))
    return row
