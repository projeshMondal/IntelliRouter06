"""Separate feature provenance from the original model-run config hash."""
import csv, json
from pathlib import Path


def validate_dataset_policy(data_dir, raw_root, policy):
    data_dir,raw_root=Path(data_dir),Path(raw_root)
    summary=data_dir/'run_summary.csv'; master=data_dir/'inference_dataset.csv'
    if (data_dir/'.embedding220_migration_in_progress').exists():
        raise RuntimeError('Interrupted embedding migration; inspect backup before continuing.')
    if not summary.exists():
        if master.exists():raise ValueError('Master CSV exists without run summary')
        return
    if not master.exists():raise ValueError('Run summary exists without master CSV')
    with summary.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    for r in rows:
        p=raw_root/r['trial_id']/'trial_manifest.json'
        if not p.is_file() or json.loads(p.read_text(encoding='utf-8')).get('embedding_policy')!=policy:
            raise RuntimeError(f'Unmigrated embedding policy: {r["trial_id"]}. Run migrate_embedding220.py first.')
