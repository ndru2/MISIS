"""Compare frozen MatKG, local-only and transferred policies on held-out sources."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import torch

from .data import save_json
from .environment import Budget, relation_id
from .evaluate import evaluate, summarize
from .own_data import clean_splits, document_tasks, sentence_hash
from .policy import BaselinePolicy, FixedBudgetPolicy
from .public_data import label_states
from .train import load_checkpoint, save_checkpoint, train


def run(export_dir, pretrained_dir, out_dir, *, epochs=24, seeds=(0, 1, 2)):
    from .__main__ import provenance
    out, source, pretrained = Path(out_dir), Path(export_dir), Path(pretrained_dir)
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    torch.set_num_threads(1)
    index = json.loads((source / 'index.json').read_text())
    documents, cleaning = clean_splits([json.loads((source / d['file']).read_text()) for d in index])
    # Assert disjointness on the actual input graphs, before generating any gold.
    keys = {s: {k: set() for k in ('family', 'relation', 'statement', 'sentence')}
            for s in ('train', 'validation', 'test')}
    for d in documents:
        group = keys[d['split']]
        group['family'].add(d['family'])
        for r in d['graph']['relations']:
            group['relation'].add(relation_id(r['source'], r['predicate'], r['target']))
            for st in r['statements']:
                group['statement'].add(st['uid'])
                group['sentence'].add(sentence_hash(st['sentence']))
    overlap = {f'{a}/{b}/{k}': len(keys[a][k] & keys[b][k])
               for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test')]
               for k in keys[a]}
    if any(overlap.values()):
        raise ValueError(f'Source leakage: {overlap}')
    tasks = {s: [] for s in keys}
    for d in documents:
        tasks[d['split']].extend(document_tasks(d))
    budget = Budget(expansions=8, neighbours=64, per_relation=8)
    manifest = {'status': 'running', 'source': str(source), 'selection': json.loads(
        (source / 'selection.json').read_text()), 'cleaning': cleaning, 'overlap': overlap,
        'documents': {s: sum(d['split'] == s for d in documents) for s in keys},
        'task_pairs': {s: len(t) // 2 for s, t in tasks.items()},
        'shapes': {s: dict(Counter(t['shape'] for t in ts if t['language'] == 'en'))
                   for s, ts in tasks.items()},
        'graph_sha256': sha256(json.dumps(documents, sort_keys=True).encode()).hexdigest(),
        'budget': asdict(budget), 'epochs': epochs, 'seeds': list(seeds),
        'provenance': provenance(), 'limitations': [
            'Exact formal REL query execution; not reviewed scientific evidence labels.',
            'Source document and bounded graph supplied; source retrieval not evaluated.',
            'Parallel template query graphs; entity labels unchanged; no raw question parsing.',
            'Schema glossary translates predicates, not unrestricted natural language.',
            'Shared Term nodes allowed; exact relations, sentences, UIDs and families disjoint.',
            'STOP calibrated on own English validation for all regimes, including frozen MatKG.',
            'Local training updates matched; transfer has additional prior MatKG training.',
            'Eight pilot annotations and duplicate source family excluded; labels unchanged.']}
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'documents.json', documents)
    for split, ts in tasks.items():
        save_json(out / f'{split}-tasks.json', ts)
    records = label_states(tasks['train'], budget)
    save_json(out / 'training_states.json', records)
    manifest['training_states'] = len(records)
    code = out / 'implementation'; code.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        (code / p.name).write_bytes(p.read_bytes())
    test_by_lang = {lang: [t for t in tasks['test'] if t['language'] == lang]
                    for lang in ('en', 'ru')}
    val = [t for t in tasks['validation'] if t['language'] == 'en']
    results = []

    def assess(name, variant, seed, model, threshold, mode):
        for language, test in test_by_lang.items():
            rows = evaluate(test, model, budget, stop_threshold=threshold)
            for row, task in zip(rows, test):
                row['doc_id'] = task['doc_id']; row['family'] = task['family']
            save_json(out / f'{name}-{variant}-{seed}-{mode}-{language}-traces.json', rows)
            summary = {'regime': name, 'variant': variant, 'seed': seed,
                       'mode': mode, 'language': language, 'stop_threshold': threshold,
                       **summarize(rows)}
            results.append(summary)
            print(json.dumps(summary), flush=True)
            save_json(out / 'results.json', results)

    for baseline in ('bfs', 'heuristic', 'random'):
        for seed in (seeds if baseline == 'random' else (0,)):
            # Reset RNG between language views of the same questions.
            for language, test in test_by_lang.items():
                rows = evaluate(test, BaselinePolicy(baseline, seed), budget)
                for row, task in zip(rows, test):
                    row['doc_id'] = task['doc_id']; row['family'] = task['family']
                save_json(out / f'{baseline}-{seed}-{language}-traces.json', rows)
                results.append({'regime': baseline, 'variant': baseline, 'seed': seed,
                                'mode': 'fixed', 'language': language, **summarize(rows)})
    for variant in ('gat', 'mlp'):
        prefix = 'bilingual' if variant == 'gat' else 'bilingual_mlp'
        for seed in seeds:
            parent = pretrained / f'{prefix}-{seed}.pt'
            parent_hash = sha256(parent.read_bytes()).hexdigest()
            initial, _ = load_checkpoint(parent)
            for regime in ('matkg_only', 'own_only', 'matkg_to_own'):
                print(f'{variant} {regime} seed={seed} states={len(records)}', flush=True)
                if regime == 'matkg_only':
                    model, history = load_checkpoint(parent)[0], {'initialization': 'frozen MatKG'}
                else:
                    model, history = train(records, variant=variant, seed=seed, epochs=epochs,
                                           initial_model=initial if regime == 'matkg_to_own' else None)
                validation = [{'threshold': threshold, **summarize(evaluate(
                    val, model, budget, stop_threshold=threshold))} for threshold in (0.3, 0.5, 0.7)]
                chosen = max(validation, key=lambda x: (x['known_evidence_success'],
                             -x['premature_stop_rate'], -x['mean_expansions']))
                metadata = {'training': history, 'stop_threshold': chosen['threshold'],
                            'validation_en': validation, 'regime': regime,
                            'parent': str(parent) if regime != 'own_only' else None,
                            'parent_sha256': parent_hash if regime != 'own_only' else None,
                            'manifest': manifest}
                checkpoint = out / f'{regime}-{variant}-{seed}.pt'
                save_checkpoint(checkpoint, model, metadata)
                model, _ = load_checkpoint(checkpoint)
                assess(regime, variant, seed, model, chosen['threshold'], 'learned_stop')
                assess(regime, variant, seed, FixedBudgetPolicy(model), None, 'fixed')
            if sha256(parent.read_bytes()).hexdigest() != parent_hash:
                raise ValueError('Parent checkpoint changed')
    manifest['status'] = 'complete'
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'results.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', required=True)
    parser.add_argument('--pretrained', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=24)
    args = parser.parse_args()
    run(args.export, args.pretrained, args.out, epochs=args.epochs)
