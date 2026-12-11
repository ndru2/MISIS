"""Train and compare matched EN-only / bilingual policies on a licensed MatKG slice."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean

import torch

from .data import save_json
from .environment import Budget, relation_id
from .evaluate import evaluate, summarize
from .policy import BaselinePolicy
from .public_data import read_slice, split_graph, make_tasks, label_states
from .train import save_checkpoint, load_checkpoint, train


def run(csv_path, out_dir, *, train_roots=48, val_roots=18, test_roots=36,
        epochs=24, seeds=(0, 1, 2)):
    from .__main__ import provenance
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    total = train_roots + val_roots + test_roots
    roots, lookup, selection = read_slice(csv_path, roots_needed=total)
    budget = Budget(expansions=8, neighbours=64, per_relation=8)
    groups = {'train': roots[:train_roots],
              'validation': roots[train_roots:train_roots + val_roots],
              'test': roots[train_roots + val_roots:]}
    graphs = {split: split_graph(rs, roots, lookup) for split, rs in groups.items()}
    tasks = {split: make_tasks(graphs[split], rs, split=split) for split, rs in groups.items()}
    edge_sets = {split: {relation_id(r['source'], r['predicate'], r['target'])
                         for r in graph['relations']} for split, graph in graphs.items()}
    overlap = {f'{a}/{b}': len(edge_sets[a] & edge_sets[b])
               for a, b in [('train', 'test'), ('train', 'validation'), ('validation', 'test')]}
    if any(overlap.values()):
        raise ValueError('Source graph edges overlap across splits')
    manifest = {'status': 'running', 'source': 'MatKG 1.3 / SUBRELOBJ.csv',
                'source_url': 'https://zenodo.org/records/10022727', 'license': 'CC-BY-4.0',
                'authors': ['Vineeth Venugopal', 'Elsa Olivetti'],
                'source_bytes': Path(csv_path).stat().st_size,
                'selection': selection, 'root_groups': groups,
                'split_graph_edges': {s: len(g['relations']) for s, g in graphs.items()},
                'cross_split_edge_overlap': overlap,
                'task_pairs': {s: len(t) // 2 for s, t in tasks.items()},
                'epochs': epochs, 'seeds': list(seeds), 'budget': asdict(budget),
                'provenance': provenance(),
                'language_protocol': 'Parallel authored templates; entity names kept as in source. '
                                     'Query graphs supplied, raw-question parsing NOT evaluated. '
                                     'Language-specific predicate surfaces, no canonical target code in query.',
                'limitations': ['Associations are statistical, not causal scientific gold.',
                                'Exact formal-query labels only on a bounded slice.',
                                'Shared generic property/method nodes across splits.',
                                'English-only and bilingual regimes use equal numbers of updates.',
                                'STOP calibrated on English validation only for both regimes.']}
    save_json(out / 'manifest.json', manifest)
    for split, graph in graphs.items():
        save_json(out / f'{split}-graph.json', graph)
        save_json(out / f'{split}-queries.json', [{k: v for k, v in t.items() if k != 'graph'}
                                                 for t in tasks[split]])
    code = out / 'implementation'; code.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        (code / p.name).write_bytes(p.read_bytes())
    all_records = label_states(tasks['train'], budget)
    english_records = [r for r in all_records if r['language'] == 'en']
    # Equal work: EN-only repeats each demonstration instead of receiving RU views.
    english_matched = [deepcopy(r) for r in english_records for _ in (0, 1)]
    if len(english_matched) != len(all_records):
        raise ValueError('Language regimes do not have matched numbers of states')
    save_json(out / 'training_states_bilingual.json', all_records)
    test_by_lang = {lang: [t for t in tasks['test'] if t['language'] == lang] for lang in ('en', 'ru')}
    val_en = [t for t in tasks['validation'] if t['language'] == 'en']
    results = []
    for name in ('bfs', 'heuristic', 'random'):
        for language, test in test_by_lang.items():
            rows = evaluate(test, BaselinePolicy(name, seed=0), budget)
            results.append({'regime': name, 'seed': 0, 'language': language, **summarize(rows)})
            save_json(out / f'{name}-{language}-traces.json', rows)
    for regime, variant, records in [('en_only', 'gat', english_matched),
                                      ('bilingual', 'gat', all_records),
                                      ('bilingual_mlp', 'mlp', all_records)]:
        for seed in seeds:
            print(f'Training MatKG {regime}, seed={seed}, states={len(records)}', flush=True)
            model, history = train(records, variant=variant, seed=seed, epochs=epochs)
            validation = []
            for threshold in (0.3, 0.5, 0.7):
                validation.append({'threshold': threshold,
                                   **summarize(evaluate(val_en, model, budget,
                                                        stop_threshold=threshold))})
            selected = max(validation, key=lambda v: (v['known_evidence_success'],
                                                       -v['premature_stop_rate'],
                                                       -v['mean_expansions']))
            checkpoint = out / f'{regime}-{seed}.pt'
            metadata = {'training': history, 'stop_threshold': selected['threshold'],
                        'validation_en': validation, 'manifest': manifest, 'regime': regime}
            save_checkpoint(checkpoint, model, metadata)
            model, _ = load_checkpoint(checkpoint)
            for language, test in test_by_lang.items():
                rows = evaluate(test, model, budget, stop_threshold=selected['threshold'])
                save_json(out / f'{regime}-{seed}-{language}-traces.json', rows)
                summary = {'regime': regime, 'variant': variant, 'seed': seed, 'language': language,
                           'stop_threshold': selected['threshold'], **summarize(rows)}
                results.append(summary)
                print(json.dumps(summary), flush=True)
            save_json(out / f'{regime}-{seed}-training.json', history)
            save_json(out / 'results.json', results)
    manifest['status'] = 'complete'
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'results.json', results)
    return results
