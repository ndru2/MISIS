"""Full rollout evaluation. Accesses task gold only AFTER navigation."""
from __future__ import annotations

from statistics import mean

from .environment import Environment, Snapshot
from .policy import rollout


def metrics(result, evidence_sets):
    found = {s['uid'] for s in result['evidence']}
    sets = [set(g) for g in evidence_sets if g]
    if not sets:
        return {'evidence_recall': None, 'known_evidence_success': None}
    recall = max(len(found & g) / len(g) for g in sets)
    success = any(g <= found for g in sets)
    return {'evidence_recall': recall, 'known_evidence_success': success}


def evaluate(tasks, policy, budget=None, *, stop_threshold=0.5):
    rows = []
    for task in tasks:
        env = Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'], budget)
        result = rollout(env, policy, stop_threshold)
        row = {'task_id': task['task_id'], 'shape': task.get('shape'),
               **metrics(result, task['gold']['evidence_sets']), **result}
        row['premature_stop'] = bool(row['reason'] == 'policy_stop'
                                     and row['known_evidence_success'] is False)
        rows.append(row)
    return rows


def summarize(rows):
    if not rows:
        raise ValueError('No evaluated tasks')
    def available_mean(key):
        values = [r[key] for r in rows if r[key] is not None]
        return mean(values) if values else None
    return {'tasks': len(rows),
            'evidence_recall': available_mean('evidence_recall'),
            'known_evidence_success': available_mean('known_evidence_success'),
            'premature_stop_rate': mean(r['premature_stop'] for r in rows),
            'mean_expansions': mean(r['used']['expansions'] for r in rows),
            'mean_edges_read': mean(r['used']['edges'] for r in rows),
            'mean_statements_read': mean(r['used']['statements'] for r in rows),
            'mean_elapsed_seconds': mean(r['elapsed_seconds'] for r in rows)}
