"""Aggregate matched retrieval metrics and exploratory document-cluster contrasts."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import mean

from pdfscan.rag.learned_graph.data import save_json


def run(base_dir, pipeline_dir, parser_dir):
    base, pipeline = Path(base_dir), Path(pipeline_dir)
    groups = defaultdict(list)
    for scope, path in [('formal_supplied', base/'results.json'), ('pipeline', pipeline/'results.json')]:
        for row in json.loads(path.read_text()):
            key = (row.get('scope', scope), row['method'], row['language'])
            groups[key].append(row)
    aggregate = []
    for (scope, method, language), rows in groups.items():
        keys = set.intersection(*(set(r) for r in rows)) & {
            'known_success_at_8', 'known_evidence_recall', 'subgraph_hit_at_1',
            'subgraph_hit_at_5', 'index_evidence_coverage'}
        aggregate.append({'scope': scope, 'method': method, 'language': language,
            **{k: mean(r[k] for r in rows) for k in keys},
            'success_by_seed': [r['known_success_at_8'] for r in rows],
            'min_seed': min(r['known_success_at_8'] for r in rows),
            'max_seed': max(r['known_success_at_8'] for r in rows)})
    parsed = json.loads((Path(parser_dir)/'questions.json').read_text())
    parser_metrics = {}
    for split in ('validation', 'test', 'pilot'):
        rows = [r for r in parsed if r['split'] == split]
        times = sorted(r['seconds'] for r in rows)
        parser_metrics[split] = {'questions': len(rows), 'schema_valid': sum(r['status'] == 'ok' for r in rows),
                                'mean_seconds': mean(times), 'median_seconds': times[len(times)//2]}

    def query_outcomes(method, parsed_graph=False):
        pooled = defaultdict(lambda: defaultdict(list))
        if method == 'old_graph_core':
            paths = [base/'old_graph_core-traces.json']
        elif method == 'text_e5':
            paths = [base/'text_e5-0-traces.json']
        else:
            paths = [(pipeline/f'{method}-{s}-parsed-traces.json' if parsed_graph
                      else base/f'{method}-{s}-traces.json') for s in (0, 1, 2)]
        for path in paths:
            for row in json.loads(path.read_text()):
                pooled[row['family']][row['task_id']].append(float(row['known_success_at_8']))
        return {d: {k: mean(v) for k, v in ts.items()} for d, ts in pooled.items()}

    contrasts = []
    for parsed_graph in (False, True):
        for control in ('old_graph_core', 'text_e5', 'no_structure'):
            a, b = query_outcomes('gat', parsed_graph), query_outcomes(control, parsed_graph and control == 'no_structure')
            assert a.keys() == b.keys() and all(a[d].keys() == b[d].keys() for d in a)
            delta = {d: [a[d][k]-b[d][k] for k in a[d]] for d in a}
            docs = sorted(delta); rng = random.Random(2026)
            samples = sorted(mean(x for d in rng.choices(docs, k=len(docs)) for x in delta[d])*100
                             for _ in range(10000))
            contrasts.append({'query_graph': 'local_llm' if parsed_graph else 'supplied',
                              'control': control, 'documents': len(docs),
                              'delta_pp': mean(x for xs in delta.values() for x in xs)*100,
                              'exploratory_95_interval_pp': [samples[249], samples[9749]]})
    result = {'aggregates': aggregate, 'parser': parser_metrics, 'paired_contrasts': contrasts,
        'inference_scope': 'Intervals condition on 3 trained seeds, average EN/RU per query, '
                           'resample 8 source documents; small, previously inspected formal test.'}
    save_json(pipeline/'analysis.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--pipeline', required=True)
    parser.add_argument('--parser-run', required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.run, args.pipeline, args.parser_run), ensure_ascii=False, indent=2))
