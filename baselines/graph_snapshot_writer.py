"""Optional per-inference evolving-graph snapshots for IntelliRouter debugging.

No dependency on MACS, LangGraph, or any LLM API. Snapshot writing is OPTIONAL:
keeping it disabled avoids adding full-graph serialization to latency studies.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from copy import deepcopy
from threading import RLock
from uuid import uuid4


class GraphSnapshotWriter:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._numbers: dict[str, int] = {}
        self._rows: list[dict] = []

    @staticmethod
    def _write_json(path: Path, data: dict):
        tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
        try:
            with tmp.open('w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, default=str)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def _snapshot(self, graph, run_id: str, phase: str, context: dict, captured_graph=None) -> dict:
        # Export already uses the graph's internal RLock. This is a *copy*.
        data = deepcopy(captured_graph) if captured_graph is not None else graph.export()
        if phase == 'before':
            # Preserve the earlier notebook convention: before the model runs,
            # its own pending node is not considered part of the completed DAG.
            data['nodes'] = [n for n in data['nodes'] if str(n['run_id']) != run_id]
            data['edges'] = [e for e in data['edges']
                             if str(e.get('source')) != run_id
                             and str(e.get('target')) != run_id]
        data['snapshot_metadata'] = {
            'call_number': self._numbers[run_id],
            'phase': phase,
            'inference_run_id': run_id,
            'current_step_type': (graph.nodes.get(run_id) or {}).get('kind'),
            'current_agent': context['work_item']['agent_id'],
            'current_task': (graph.pre_inference.get(run_id) or {}).get('current_task'),
            'router_decision_context': context,  # Same *pre-inference* context in both phases.
        }
        return data

    def before(self, graph, run_id, context, captured_graph=None):
        rid = str(run_id)
        with self._lock:
            if rid in self._numbers:
                raise ValueError(f'Duplicate model-start callback: {rid}')
            n = len(self._numbers) + 1
            self._numbers[rid] = n
            self._write_json(
                self.directory / f'call_{n:03d}_before.json',
                self._snapshot(graph, rid, 'before', context, captured_graph=captured_graph),
            )
            return n

    def after(self, graph, run_id, context):
        rid = str(run_id)
        with self._lock:
            if rid not in self._numbers:
                raise ValueError(f'Missing before snapshot for {rid}')
            n = self._numbers[rid]
            graph_dict = self._snapshot(graph, rid, 'after', context)
            node = next((x for x in graph_dict['nodes'] if str(x['run_id']) == rid), None)
            if not node or node.get('status') == 'running':
                raise ValueError(f'Inference has not completed: {rid}')
            after_path = self.directory / f'call_{n:03d}_after.json'
            self._write_json(after_path, graph_dict)
            row = {
                'call': n, 'run_id': rid,
                'agent': context['work_item']['agent_id'],
                'trigger': context['trigger']['type'],
                'purpose': (context['work_item'].get('inference_purpose') or {}).get('kind'),
                'model': node.get('model'), 'status': node.get('status'),
                'input_tokens': node.get('input_tokens'),
                'output_tokens': node.get('output_tokens'),
                'latency_ms': node.get('latency_ms'),
                'requested_tools': ','.join(t.get('name', '') for t in node.get('tool_calls') or []),
                'nodes_before': len(graph_dict['nodes']) - 1,  # Actual before count below.
                'nodes_after': len(graph_dict['nodes']),
                'edges_after': len(graph_dict['edges']),
                'before_file': f'call_{n:03d}_before.json',
                'after_file': after_path.name,
            }
            before_path = self.directory / row['before_file']
            before_obj = json.loads(before_path.read_text(encoding='utf-8'))
            row['nodes_before'] = len(before_obj['nodes'])
            row['edges_before'] = len(before_obj['edges'])
            self._rows.append(row)
            self._write_index()

    def _write_index(self):
        if not self._rows:
            return
        path = self.directory / 'snapshot_index.csv'
        tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
        try:
            with tmp.open('w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=list(self._rows[0]))
                writer.writeheader()
                writer.writerows(sorted(self._rows, key=lambda r: r['call']))
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
