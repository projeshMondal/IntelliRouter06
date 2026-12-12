"""Compact task-grouped inference dataset; no observed outcomes in input features."""
from __future__ import annotations
import json
import os
from pathlib import Path
import shutil
import tempfile
import numpy as np
import pandas as pd
import time

GRAPH_COLUMNS = [
    'history_event_count','previous_same_scope_inferences','delegation_depth',
    'active_sibling_delegations','newly_visible_tool_results_in_scope',
    'distinct_new_producer_branches','distinct_visible_producer_branches',
    'recent_execution_errors_last_5','failed_visible_dependency_results',
    'equivalent_repeat_count_in_scope',
]
ID_COLUMNS = ['dataset','domain','split','task_id','trial_id','inference_id','capture_order','primary_backend','agent_id','task_type']
MODEL_COLUMNS = [f'{b}_{c}' for c in ['judge_quality_score','judge_status','geometric_mean_token_probability',
                                     'confidence_status','latency_ms','cost_usd'] for b in ['llm','slm']]
COLUMNS = ID_COLUMNS + ['trigger_embedding','history_embedding','vectors_file'] + GRAPH_COLUMNS + MODEL_COLUMNS + [
    'history_complete','missing_history_messages','ambiguous_history_messages','input_sha256',
    'llm_model','slm_model','judge_model','judge_prompt_version','embedding_model']
SUMMARY_COLUMNS = ['dataset','domain','split','task_id','trial_id','primary_backend','repeat_index',
    'total_inferences','total_scored_pairs','history_complete_rows','overall_gsr','overall_partial_gsr',
    'user_partial_gsr','system_partial_gsr','workflow_latency_ms','workflow_agent_api_cost_usd',
    'run_status','run_error','config_sha256','capture_dir']


def read_csv(path):
    p = Path(path)
    return pd.read_csv(p, dtype={'inference_id':str, 'trial_id':str,'task_id':str}) if p.exists() else pd.DataFrame()


def validate_split(manifest, task_ids):
    ids = list(map(str, task_ids))
    if len(ids)!=30 or len(set(ids))!=30:
        raise ValueError('Expected 30 distinct Travel scenarios')
    if list(manifest.columns)!=['task_id','split'] or manifest.task_id.duplicated().any():
        raise ValueError('Invalid split manifest')
    if set(manifest.task_id)!=set(ids) or manifest.split.value_counts().to_dict()!={'train':20,'test':10}:
        raise ValueError('Manifest must cover the loaded tasks exactly, with 20 train and 10 test')
    return manifest


def _index_csv(path):
    df = read_csv(path)
    if df.empty:
        return {}
    if df.inference_id.isna().any() or df.inference_id.duplicated().any():
        raise ValueError(f'Duplicate/missing inference ID: {path}')
    return df.set_index('inference_id').to_dict('index')


def _index_telemetry(path):
    rows = {}
    if path.exists():
        for line in path.read_text(encoding='utf-8').splitlines():
            d = json.loads(line)
            key = (d['inference_id'],d['backend'])
            if key in rows: raise ValueError(f'Duplicate telemetry: {key}')
            rows[key] = d
    return rows


def _missing(value):
    return value is None or bool(pd.isna(value))


def _score(value, status):
    if status != 'scored' or _missing(value): return None
    value = float(value)
    if not np.isfinite(value) or not 0<=value<=1: raise ValueError(f'Invalid judge score {value}')
    return value


def _status(value):
    return 'missing' if _missing(value) else str(value)


def assemble_trial(capture_dir, dataset_dir, metadata):
    capture_dir, dataset_dir = Path(capture_dir), Path(dataset_dir)
    features = read_csv(capture_dir/'inference_features.csv')
    if features.empty: return pd.DataFrame(columns=COLUMNS)
    required = set(GRAPH_COLUMNS+['inference_id','workflow_id','agent_id','capture_order','trigger_type',
                                 'history_complete','missing_history_messages','ambiguous_history_messages'])
    if not required<=set(features.columns): raise ValueError(f'Missing feature columns {required-set(features.columns)}')
    if features.inference_id.duplicated().any() or features.capture_order.duplicated().any():
        raise ValueError('Duplicate inference ID or order')
    if set(features.workflow_id.astype(str))!={metadata['task_id']}: raise ValueError('Workflow/task mismatch')
    primary = _index_csv(capture_dir/'llm_judge.csv')
    shadow = _index_csv(capture_dir/'paired_shadow.csv')
    tele = _index_telemetry(capture_dir/'paired_telemetry.jsonl')
    mode = metadata['primary_backend']; other = 'slm' if mode=='llm' else 'llm'
    rows=[]
    for f in features.sort_values('capture_order').to_dict('records'):
        rid=str(f['inference_id']); p=primary.get(rid,{}); s=shadow.get(rid,{})
        if p and not _missing(p.get('backend')) and p['backend']!=mode: raise ValueError('Primary backend mismatch')
        if s and (s.get('primary_backend')!=mode or s.get('shadow_backend')!=other): raise ValueError('Shadow backend mismatch')
        for d in (p,s):
            if d and (str(d.get('workflow_id'))!=metadata['task_id'] or d.get('agent_id')!=f['agent_id']):
                raise ValueError(f'Judge/feature identity mismatch: {rid}')
        tp,ts=tele.get((rid,mode),{}),tele.get((rid,other),{})
        hashes={str(d) for d in (s.get('input_sha256'),tp.get('input_sha256'),ts.get('input_sha256')) if not _missing(d)}
        if len(hashes)>1: raise ValueError(f'Paired input hash mismatch: {rid}')
        if p and p.get('judge_status')=='scored' and not _missing(p.get('judge_prompt_version')) and p['judge_prompt_version']!=metadata['judge_prompt_version']:
            raise ValueError('Judge version mismatch')
        source=capture_dir/'vectors'/f'{rid}.npz'
        with np.load(source,allow_pickle=False) as z:
            trigger,history=np.asarray(z['trigger']),np.asarray(z['history'])
            if any(a.shape!=(384,) or not np.isfinite(a).all() for a in (trigger,history)):
                raise ValueError(f'Invalid embedding: {rid}')
        prefixed=f"{metadata['task_id']}_{rid}"
        rel=Path('vectors')/metadata['trial_id']/f'{prefixed}.npz'
        dest=dataset_dir/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists() and dest.read_bytes()!=source.read_bytes(): raise ValueError(f'Conflicting vector file: {dest}')
        if not dest.exists(): shutil.copy2(source,dest)
        row={k:metadata[k] for k in ['dataset','domain','split','task_id','trial_id','primary_backend','llm_model','slm_model','judge_model','judge_prompt_version','embedding_model']}
        row.update(inference_id=prefixed,capture_order=f['capture_order'],agent_id=f['agent_id'],task_type=f['trigger_type'],
                   trigger_embedding=json.dumps(trigger.tolist(),separators=(',',':'),allow_nan=False),
                   history_embedding=json.dumps(history.tolist(),separators=(',',':'),allow_nan=False),
                   vectors_file=rel.as_posix(),input_sha256=next(iter(hashes),None))
        row.update({k:f[k] for k in GRAPH_COLUMNS+['history_complete','missing_history_messages','ambiguous_history_messages']})
        for backend,j,stat,score,t in [(mode,p,'judge_status','judge_quality_score',tp),(other,s,'shadow_status','shadow_quality_score',ts)]:
            status=_status(j.get(stat)); conf=t.get('confidence',{})
            row.update({f'{backend}_judge_status':status, f'{backend}_judge_quality_score':_score(j.get(score),status),
                        f'{backend}_confidence_status':_status(conf.get('status')),
                        f'{backend}_geometric_mean_token_probability':conf.get('geometric_mean_token_probability'),
                        f'{backend}_latency_ms':t.get('latency_ms'),f'{backend}_cost_usd':t.get('cost_usd')})
        rows.append(row)
    return pd.DataFrame(rows,columns=COLUMNS)


def scored_pairs(df):
    return (df.llm_judge_status.eq('scored') & df.slm_judge_status.eq('scored') &
            df.llm_judge_quality_score.notna() & df.slm_judge_quality_score.notna() & df.input_sha256.notna())


# def atomic_csv(df,path):
#     path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
#     fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
#     try:
#         df.to_csv(tmp,index=False);os.replace(tmp,path)
#     finally:
#         if os.path.exists(tmp):os.unlink(tmp)

def atomic_csv(df, path):
    """Write CSV atomically, retrying transient Windows file locks."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    max_attempts = 8
    retry_delay = 0.25

    fd, tmp = tempfile.mkstemp(
        prefix=path.name + ".",
        suffix=".tmp",
        dir=path.parent,
    )

    os.close(fd)

    try:
        df.to_csv(tmp, index=False)

        for attempt in range(1, max_attempts + 1):
            try:
                os.replace(tmp, path)
                return

            except PermissionError:
                if attempt == max_attempts:
                    raise

                print(
                    f"[CSV persistence] File temporarily locked: "
                    f"{path.name}. Retry {attempt}/{max_attempts - 1}",
                    flush=True,
                )

                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, 2.0)

    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _upsert_trial(path,new,columns,trial_id):
    old=read_csv(path)
    if not old.empty and list(old.columns)!=list(columns): raise ValueError(f'Schema mismatch: {path}')
    if not old.empty: old=old[old.trial_id.ne(trial_id)]
    out=pd.concat([old,new],ignore_index=True) if not old.empty else new.copy()
    keys=['trial_id','inference_id'] if 'inference_id' in columns else ['trial_id']
    if out.duplicated(keys).any(): raise ValueError(f'Duplicate rows: {path}')
    atomic_csv(out.reindex(columns=columns),path)


def persist_trial(capture_dir,dataset_dir,metadata):
    """Run sequentially from one notebook only. Idempotent by trial_id."""
    dataset_dir=Path(dataset_dir)
    df=assemble_trial(capture_dir,dataset_dir,metadata)
    metrics=metadata.get('mean_metrics') or {}; mode=metadata['primary_backend']
    costs=df[f'{mode}_cost_usd']
    agent_cost=float(costs.sum()) if len(costs) and costs.notna().all() else None
    summary={k:metadata.get(k) for k in SUMMARY_COLUMNS}
    summary.update(total_inferences=len(df),total_scored_pairs=int(scored_pairs(df).sum()),
                   history_complete_rows=int(df.history_complete.eq(True).sum()),
                   workflow_agent_api_cost_usd=agent_cost,
                   **{k:metrics.get(k) for k in ['overall_gsr','overall_partial_gsr','user_partial_gsr','system_partial_gsr']})
    if summary['run_status'] in ('completed', 'primary_output_limit') and (df.empty or summary['total_scored_pairs']!=len(df)):
        summary['run_status'] = ('completed_with_missing_pairs' if summary['run_status']=='completed'
                                 else 'primary_output_limit_with_missing_pairs')
    _upsert_trial(dataset_dir/'inference_dataset.csv',df,COLUMNS,metadata['trial_id'])
    _upsert_trial(dataset_dir/'run_summary.csv',pd.DataFrame([summary],columns=SUMMARY_COLUMNS),SUMMARY_COLUMNS,metadata['trial_id'])
    return df,summary
