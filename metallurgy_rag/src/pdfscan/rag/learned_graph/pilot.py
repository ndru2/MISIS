"""Read-only diagnostic evaluation of saved, provisional metallurgy query graphs."""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from .data import save_json
from .environment import Budget
from .evaluate import evaluate, summarize
from .policy import BaselinePolicy, FixedBudgetPolicy
from .train import load_checkpoint


def evaluate_pilot(index_path, checkpoints, out_dir, budget=None, *, fixed_stop=False):
    root = Path(index_path).parent
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    index = json.loads(Path(index_path).read_text())
    tasks = []
    for case in index:
        tasks.append({'task_id': case['task_id'], 'graph': json.loads(
            (root / case['snapshot']).read_text()), 'query_graph': case['query_graph'],
            'seeds': case['seeds'], 'gold': case['gold']})
    budget = budget or Budget()
    methods = [(name, BaselinePolicy(name), 0.5) for name in ('bfs', 'heuristic')]
    methods += [(f'random-{seed}', BaselinePolicy('random', seed), 0.5) for seed in (0, 1, 2)]
    for checkpoint in checkpoints:
        model, metadata = load_checkpoint(checkpoint)
        methods.append((Path(checkpoint).stem, FixedBudgetPolicy(model) if fixed_stop else model,
                        None if fixed_stop else metadata.get('stop_threshold', 0.5)))
    results = []
    for name, policy, threshold in methods:
        rows = evaluate(tasks, policy, budget, stop_threshold=threshold)
        save_json(out / f'{name}-traces.json', rows)
        summary = {'method': name, 'stop_threshold': threshold, **summarize(rows)}
        results.append(summary)
        print(json.dumps(summary), flush=True)
    save_json(out / 'results.json', results)
    save_json(out / 'manifest.json', {
        'budget': asdict(budget), 'source_index': str(index_path),
        'checkpoints': [str(c) for c in checkpoints],
        'case_export_coverage': {c['task_id']: c['known_gold_export_coverage'] for c in index},
        'independent_test': False, 'trained_on_pilot': False,
        'uses_automatic_query_translation': False,
        'stop_mode': 'fixed_budget' if fixed_stop else 'learned_stop',
        'snapshot_preparation_in_rollout_cost': False,
        'limitations': ['Eight provisionally accepted tasks from one document',
                        'Manual query graphs, lexical seeds; no gold injection',
                        'Known evidence recall does not verify all scientific constraints',
                        'Incomplete graph export and incomplete relevance labels',
                        'Checkpoint training provenance must be read from its metadata; '
                        'formal relation-query labels are not scientific action labels']})
    return results
