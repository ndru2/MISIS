"""Summaries and paired document-cluster bootstrap for a completed own benchmark."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from .data import save_json


def analyse(run_dir):
    root = Path(run_dir)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Benchmark not complete')
    rows = json.loads((root / 'results.json').read_text())
    groups = defaultdict(list)
    for row in rows:
        groups[(row['regime'], row['variant'], row['mode'], row['language'])].append(row)
    aggregates = []
    metrics = ['known_evidence_success', 'evidence_recall', 'premature_stop_rate',
               'mean_expansions', 'mean_edges_read', 'mean_statements_read', 'mean_elapsed_seconds']
    for (regime, variant, mode, language), values in groups.items():
        success = [v['known_evidence_success'] for v in values]
        aggregates.append({'regime': regime, 'variant': variant, 'mode': mode,
                           'language': language, 'runs': len(values),
                           **{k: mean(v[k] for v in values) for k in metrics},
                           'success_by_seed': success, 'seed_min': min(success), 'seed_max': max(success)})
    source_counts = {}
    for split in ('train', 'validation', 'test'):
        tasks = json.loads((root / f'{split}-tasks.json').read_text())
        counts = Counter(t['family'] for t in tasks if t['language'] == 'en')
        source_counts[split] = {'documents_with_tasks': len(counts), 'task_pairs': sum(counts.values()),
                                'pairs_per_family': dict(counts)}

    def doc_values(regime, variant, mode):
        values = defaultdict(lambda: defaultdict(list))
        for seed in manifest['seeds']:
            for language in ('en', 'ru'):
                for row in json.loads((root / f'{regime}-{variant}-{seed}-{mode}-{language}-traces.json').read_text()):
                    values[row['family']][row['task_id']].append(float(row['known_evidence_success']))
        return {d: {k: mean(v) for k, v in tasks.items()} for d, tasks in values.items()}

    contrasts = []
    for mode in ('fixed', 'learned_stop'):
        for left, right in [(('matkg_to_own', 'gat'), ('matkg_only', 'gat')),
                            (('own_only', 'gat'), ('matkg_only', 'gat')),
                            (('matkg_to_own', 'gat'), ('own_only', 'mlp'))]:
            a, b = doc_values(*left, mode), doc_values(*right, mode)
            if a.keys() != b.keys() or any(a[d].keys() != b[d].keys() for d in a):
                raise ValueError('Paired observations differ')
            differences = {d: [a[d][k] - b[d][k] for k in a[d]] for d in a}
            docs = sorted(differences)
            rng = random.Random(2026)
            samples = sorted(mean(x for d in rng.choices(docs, k=len(docs))
                                  for x in differences[d]) * 100 for _ in range(10000))
            contrasts.append({'left': list(left), 'right': list(right), 'mode': mode,
                'task_weighted_delta_pp': mean(x for xs in differences.values() for x in xs) * 100,
                'document_macro_delta_pp': mean(mean(xs) for xs in differences.values()) * 100,
                'cluster_bootstrap_95_percentile_pp': [samples[249], samples[9749]],
                'documents': len(docs)})
    summary = {'aggregates': aggregates, 'source_counts': source_counts,
               'paired_contrasts': contrasts,
               'bootstrap': '10000 paired resamples of held-out documents, RNG 2026; '
                            'EN/RU and seeds averaged within each query first. '
                            'Task-weighted differences; conditional on three trained seeds. '
                            'Only eight document clusters; exploratory intervals, not definitive inference.'}
    save_json(root / 'analysis.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    print(json.dumps(analyse(args.run), ensure_ascii=False, indent=2))
