"""P2 exploratory repetitions, with uniform 1024-token cap and read-only sources."""
from pathlib import Path
import json
import math
from statistics import mean, stdev
from .stage37_protocol import POLICIES, DOMAINS, HELDOUT_IDS, make_schedule, digest, atomic_json, read_json, slot_path, accepted_row
from .stage37b_recovery import key, require, load_source, policy_summary, write_csv, SOURCE_ID
from .stage37d_thresholds import (BALANCED, LEARNED, STAGE as BALANCED_STAGE, CAMPAIGN as BALANCED_ID,
    schedule as balanced_schedule, campaign_manifest, decisions_match)
from .stage37e_balanced_recovery import load_balanced_source

REPEAT_STAGE = 'stage37c_balanced_repetitions'
REPEAT_ID = 'balanced_v1_r2_r3'
STAGE_ID = '37c_balanced_repetitions_v2'
FIXED = ('always_llm', 'always_slm')


def full_schedule():
    return make_schedule({d: list(HELDOUT_IDS) for d in DOMAINS}, 3)


def repetition_schedule():
    return [r for r in full_schedule() if r['repeat'] in (2, 3)]


def load_sources(repo):
    """Verify the complete original primary and balanced cohorts; no recovery substitution."""
    original, primary_rows, primary_prov = load_source(repo)
    balanced, balanced_rows, balanced_prov = load_balanced_source(repo)
    require(all(balanced.get(k) == v for k, v in primary_prov.items()), 'Balanced source references a different primary audit')
    require(balanced['thresholds'] == BALANCED and balanced['max_output_tokens'] == original['max_output_tokens'] == 1024,
            'Unexpected source cap or thresholds')
    require(balanced['calibration']['status'] == 'PASS', 'Source calibration not verified')
    fixed_rows = [r for r in primary_rows if r['policy'] in FIXED]
    require(len(fixed_rows) == 40, 'Missing historical fixed baselines')
    return original, balanced, balanced_rows, fixed_rows, primary_prov, balanced_prov


def repetition_manifest(original, balanced, current, primary_prov, balanced_prov):
    """Reconstruct the Stage37D manifest from live measured settings before changing schedule."""
    require(current['stage'] == STAGE_ID and current['repeats'] == 2
            and current['schedule'] == repetition_schedule() and current['policies'] == list(POLICIES),
            'Expected exactly 400 new slots, all ten policies, actual repeat IDs 2 and 3')
    require(current['max_output_tokens'] == 1024 and current['aws_hourly_usd'] is None,
            'Uniform cap 1024 and LLM API cost only')
    probe = dict(current, stage=balanced['stage'], policies=list(LEARNED), repeats=1,
                 schedule=balanced_schedule(), notes=balanced['notes'])
    verified = campaign_manifest(original, probe, primary_prov, balanced['calibration'])
    require(verified == balanced, 'Stage37D configuration differs; restore source settings/environment')
    # Include the source provenance in the new campaign manifest. No source manifests are written.
    return dict(verified, stage=STAGE_ID, policies=list(POLICIES), repeats=2,
                schedule=current['schedule'], notes=current['notes'], repeat_indices=[2, 3],
                repetition_protocol_sha256=digest(Path(__file__)),
                balanced_source_validation_sha256=digest(Path(__file__).with_name('stage37e_balanced_recovery.py')),
                **balanced_prov)


def routing_matches(records, name):
    if name in LEARNED:
        return decisions_match(records, name)
    require(name in FIXED, 'Unknown policy: ' + name)
    backend = name.removeprefix('always_')
    return bool(records) and all(r.get('policy') == name and r.get('decision_status') == 'fixed'
        and r.get('backend') == r.get('actual_backend') == backend
        and r.get('threshold') is None and r.get('score') is None for r in records)


def validate_attempt(path, name):
    path = Path(path)
    row = read_json(path / 'workflow_summary.json')
    records = [json.loads(line) for line in (path / 'routing_decisions.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    require(row.get('threshold_profile') == ('balanced' if name in LEARNED else 'fixed')
            and row.get('routing_threshold') == BALANCED.get(name)
            and row.get('threshold_integrity_pass') is True and row.get('routing_integrity_pass') is True
            and len(records) == row['inference_count'] == row['returned_inference_count']
            and len({r['inference_id'] for r in records}) == len(records)
            and routing_matches(records, name), 'Threshold/dispatch audit failed: ' + str(path))
    require(all(r.get('api_status') in ('ok', 'output_limit') and isinstance(r.get('completion_tokens'), int)
                and 0 <= r['completion_tokens'] <= 1024 for r in records), 'Invalid generation records: ' + str(path))
    require(sum(r.get('api_status') == 'output_limit' for r in records) == row['output_limit_count'] == row['api_error_count'],
            'Unexpected API errors in terminal outcome: ' + str(path))


def checked_accepted(root, k):
    row = accepted_row(root, k)
    if row is not None:
        validate_attempt(slot_path(root, k) / row['attempt'], k['policy'])
    return row


def validate_outcome(r):
    require(r['evaluation_outcome'] in ('scored', 'output_limit'), 'Nonterminal result')
    require(r.get('max_output_tokens', 1024) == 1024, 'Mixed output caps prohibited')
    for metric in ('overall_gsr', 'overall_partial_gsr'):
        value, adjusted = r.get(metric), r.get('completion_adjusted_' + metric)
        if r['evaluation_outcome'] == 'output_limit':
            require(value is None and adjusted == 0, 'Invalid cap outcome')
        else:
            require(isinstance(value, (int, float)) and 0 <= value <= 1 and value == adjusted, 'Invalid scored outcome')
    for field in ('workflow_execution_ms', 'estimated_agent_api_cost_usd'):
        value = r.get(field)
        require(isinstance(value, (float, int)) and math.isfinite(value) and value >= 0, 'Missing/invalid ' + field)


def tag(r, stage, campaign, cohort):
    return dict(r, max_output_tokens=1024, threshold_profile='balanced' if r['policy'] in LEARNED else 'fixed',
                source_cohort=cohort, source_campaign=campaign,
                source_result_directory='/'.join((stage, campaign, str(r['result_directory']).replace('\\', '/'))))


def combine(balanced, historical_fixed, additional, completed_repeats):
    require(tuple(completed_repeats) in ((2,), (2, 3)), 'Only complete sequential repetitions may be published')
    expected_balanced = {key(r) for r in balanced_schedule()}
    expected_fixed = {key(r) for r in full_schedule() if r['repeat'] == 1 and r['policy'] in FIXED}
    expected_new = {key(r) for r in repetition_schedule() if r['repeat'] in completed_repeats}
    for rows, expected, name in ((balanced, expected_balanced, 'Balanced repeat 1'), (historical_fixed, expected_fixed, 'Historical fixed'), (additional, expected_new, 'New repetitions')):
        require(len(rows) == len(expected) == len({key(r) for r in rows}) and {key(r) for r in rows} == expected, name + ' coverage mismatch')
        for r in rows:
            validate_outcome(r)
            if r['policy'] in LEARNED:
                require(r.get('threshold_profile') == 'balanced' and r.get('routing_threshold') == BALANCED[r['policy']]
                        and r.get('threshold_integrity_pass') is True, 'Non-P2 learned row')
            elif name == 'New repetitions':
                require(r.get('threshold_profile') == 'fixed' and r.get('routing_threshold') is None
                        and r.get('threshold_integrity_pass') is True, 'Invalid new fixed row')
    lookup = {key(r): tag(r, BALANCED_STAGE, BALANCED_ID, 'balanced_r1') for r in balanced}
    lookup.update({key(r): tag(r, 'stage37_final_evaluation', SOURCE_ID, 'historical_fixed_r1') for r in historical_fixed})
    lookup.update({key(r): tag(r, REPEAT_STAGE, REPEAT_ID, 'new_r2_r3') for r in additional})
    return [lookup[key(r)] for r in full_schedule() if key(r) in lookup]


SCENARIO_METRICS = ('completion_adjusted_overall_gsr', 'completion_adjusted_overall_partial_gsr',
                    'workflow_execution_ms', 'estimated_agent_api_cost_usd', 'inference_count', 'tool_call_count')


def scenario_summary(rows):
    """One row per scenario/policy; suitable for paired scenario-cluster analysis."""
    out = []
    for d in DOMAINS:
        for task in HELDOUT_IDS:
            for p in POLICIES:
                group = [r for r in rows if (r['domain'], r['task_id'], r['policy']) == (d, task, p)]
                if not group:
                    continue
                row = dict(domain=d, task_id=task, policy=p, n_repeats=len(group),
                           scored=sum(r['evaluation_outcome'] == 'scored' for r in group),
                           output_limit=sum(r['evaluation_outcome'] == 'output_limit' for r in group),
                           full_successes=sum(r['completion_adjusted_overall_gsr'] == 1 for r in group))
                for metric in SCENARIO_METRICS:
                    values = [r[metric] for r in group if r.get(metric) is not None]
                    row[metric + '_mean'] = mean(values) if values else None
                    row[metric + '_sd'] = stdev(values) if len(values) > 1 else None
                out.append(row)
    return out


def publish_repetitions(root, balanced, historical_fixed, additional, completed_repeats, provenance):
    combined = combine(balanced, historical_fixed, additional, completed_repeats)
    root = Path(root)
    out = root / 'combined' / f'r1_to_r{completed_repeats[-1]}'
    out.mkdir(parents=True, exist_ok=True)
    marker = out / 'combined_manifest.json'; marker.unlink(missing_ok=True)
    per_repeat = []
    for rep in range(1, completed_repeats[-1] + 1):
        per_repeat.extend(dict(r, repeat=rep) for r in policy_summary([x for x in combined if x['repeat'] == rep], f'repeat_{rep}'))
    outputs = {'combined_workflow_summary.csv': combined,
               'combined_policy_summary.csv': policy_summary(combined, 'balanced_1024'),
               'per_repeat_policy_summary.csv': per_repeat,
               'scenario_policy_summary.csv': scenario_summary(combined),
               'new_repeats_policy_summary.csv': policy_summary(additional, 'contemporaneous_r2_r3')}
    for name, rows in outputs.items():
        write_csv(out / name, rows)
    atomic_json(marker, dict(**provenance, repetition_manifest_sha256=digest(root / 'experiment_manifest.json'),
        repeats=list(range(1, completed_repeats[-1] + 1)), rows=len(combined), unique_scenarios=20,
        balanced_r1_rows=160, historical_fixed_r1_rows=40, new_rows=len(additional),
        scored=sum(r['evaluation_outcome'] == 'scored' for r in combined),
        output_limit=sum(r['evaluation_outcome'] == 'output_limit' for r in combined), max_output_tokens=1024,
        files={name: digest(out / name) for name in outputs},
        note='Exploratory P2 follow-up on same 20 scenarios. Historical fixed repeat 1, contemporaneous fixed repeats 2/3. No recovery substitution. Repeated observations are clustered by scenario. LLM API cost only.'))
    return out
