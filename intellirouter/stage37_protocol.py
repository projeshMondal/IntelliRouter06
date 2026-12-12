"""Final evaluation schedule and durable, single-process resume protocol.
Does not import models, train, recalibrate, or inspect held-out responses.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

POLICIES = ('always_llm','always_slm','C19','C20','C21','C16','C22','C26','F19','F14')
DOMAINS = ('travel','mortgage')
HELDOUT_IDS = tuple(f'task-{i:06d}' for i in (1,9,10,13,16,18,24,25,28,29))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    try:
        with tmp.open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def make_schedule(heldout, repeats, policies=POLICIES):
    if set(heldout) != set(DOMAINS) or tuple(policies) != POLICIES:
        raise ValueError('Stage 37 requires both domains and exactly the ten frozen configurations')
    if type(repeats) is not int or repeats < 1:
        raise ValueError('Positive integer repeat count required')
    if any(len(heldout[d]) != 10 or set(heldout[d]) != set(HELDOUT_IDS) for d in DOMAINS):
        raise ValueError('Held-out task IDs do not match the approved V2 split')
    # Repeat-major order; cycle policy order for each scenario to balance run position.
    # Alternate domains so a partial run does not consume only one domain.
    rows = []
    for repeat in range(1,repeats+1):
        for task_index, task in enumerate(HELDOUT_IDS):
            for domain in DOMAINS:
                shift = (task_index + repeat - 1 + (5 if domain=='mortgage' else 0)) % len(policies)
                for policy in policies[shift:]+policies[:shift]:
                    rows.append(dict(domain=domain,task_id=task,policy=policy,repeat=repeat))
    return rows


def slot_path(root, key):
    return Path(root)/key['domain']/key['task_id']/f"{key['policy']}_r{key['repeat']}"


def initialize(root, manifest):
    root = Path(root)
    path = root/'experiment_manifest.json'
    if path.exists():
        if read_json(path) != manifest:
            raise ValueError('Campaign configuration changed; restore it or use a new CAMPAIGN_ID')
    else:
        root.mkdir(parents=True,exist_ok=True)
        if any(root.iterdir()):
            raise ValueError('Nonempty campaign directory without a manifest; inspect before proceeding')
        atomic_json(path,manifest)


def classify(row):
    """Never discard a scored GSR=0 or rerun a confirmed output-cap failure."""
    if row.get('status') == 'completed' and row.get('integration_pass') is True:
        for metric in ('overall_gsr','overall_partial_gsr'):
            value = row.get(metric)
            if not isinstance(value,(float,int)) or not 0 <= value <= 1:
                return 'needs_inspection'
        return 'scored'
    # Confirmed cap response, no unrelated dispatch or context failure.
    if (row.get('status') == 'output_limit' and row.get('output_limit_count',0) >= 1
        and row.get('output_limit_count') == row.get('api_error_count')
        and row.get('routing_integrity_pass') is True
        and row.get('workflow_execution_ms') is not None):
        return 'output_limit'
    return 'needs_inspection'


def new_attempt(root, key, retry_incomplete=False):
    slot = slot_path(root,key)
    slot.mkdir(parents=True, exist_ok=True)
    if (slot/'accepted.json').exists():
        raise ValueError('Attempt already accepted; never overwrite')
    attempts = sorted(slot.glob('attempt_*'))
    if attempts and not retry_incomplete:
        raise RuntimeError(f'Unaccepted attempt exists at {slot}. Inspect it; set RETRY_INCOMPLETE=True to retry infrastructure/interruption only.')
    # Do not repeat a terminal outcome even if interrupted before committing its marker.
    for attempt in attempts:
        p = attempt/'workflow_summary.json'
        if p.exists() and classify(read_json(p)) in ('scored','output_limit'):
            raise RuntimeError(f'Terminal uncommitted attempt at {attempt}; recover it with recover_terminal before retrying')
    idx = max((int(p.name.split('_')[-1]) for p in attempts),default=0)+1
    path = slot/f'attempt_{idx:04d}'
    path.mkdir(exist_ok=False)
    return path


def accept(root,key,attempt,row):
    attempt = Path(attempt)
    slot = slot_path(root,key)
    if attempt.parent != slot or not attempt.name.startswith('attempt_'):
        raise ValueError('Attempt outside expected scenario slot')
    if any(row.get(k)!=v for k,v in key.items()):
        raise ValueError('Attempt key mismatch')
    outcome = classify(row)
    if outcome == 'needs_inspection':
        return False
    summary = attempt/'workflow_summary.json'
    if not summary.is_file() or read_json(summary)!=row:
        raise ValueError('Attempt summary must be durably written before acceptance')
    required = ('routing_decisions.csv','routing_decisions.jsonl','graph_timing_events.csv','tool_calls.csv','workflow_summary.json')
    if outcome == 'scored':
        required += ('macs_metrics.json',)
    if (slot/'accepted.json').exists():
        raise ValueError('Attempt already accepted')
    atomic_json(slot/'accepted.json',dict(attempt=attempt.name,outcome=outcome,
                                         files={name:digest(attempt/name) for name in required}))
    return True


def recover_terminal(root,key):
    slot = slot_path(root,key)
    if (slot/'accepted.json').exists():
        return False
    terminal=[]
    for attempt in sorted(slot.glob('attempt_*')):
        path = attempt/'workflow_summary.json'
        if path.exists():
            row=read_json(path)
            if classify(row) != 'needs_inspection':
                terminal.append((attempt,row))
    if len(terminal)>1:
        raise ValueError('Multiple terminal attempts; inspect, do not select by GSR')
    return bool(terminal and accept(root,key,*terminal[0]))


def accepted_row(root,key):
    slot = slot_path(root,key)
    marker = slot/'accepted.json'
    if not marker.exists():
        return None
    m = read_json(marker)
    name = m['attempt']
    if not name.startswith('attempt_') or not name[8:].isdigit():
        raise ValueError('Invalid attempt marker')
    attempt = slot/name
    for filename, sha in m['files'].items():
        if Path(filename).name != filename or digest(attempt/filename) != sha:
            raise ValueError('Accepted artifact integrity failure: '+str(attempt/filename))
    row = read_json(attempt/'workflow_summary.json')
    if any(row.get(k)!=v for k,v in key.items()) or classify(row)!=m['outcome']:
        raise ValueError('Accepted result mismatch')
    row.update(evaluation_outcome=m['outcome'],attempt=name,
               result_directory=str(attempt.relative_to(Path(root))))
    # Conservative outcome-adjusted metrics; original unscored GSR stays null.
    for metric in ('overall_gsr','overall_partial_gsr'):
        row['completion_adjusted_'+metric] = row[metric] if m['outcome']=='scored' else 0.0
    return row
