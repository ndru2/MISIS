"""Reproducible diagnostic benchmark and training CLI; no external model downloads."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import platform
import os
from pathlib import Path
import subprocess

import torch

from .data import dataset_manifest, save_json, synthetic_task, training_states
from .environment import Budget
from .evaluate import evaluate, summarize
from .features import FEATURE_VERSION
from .policy import BaselinePolicy
from .train import load_checkpoint, save_checkpoint, train


def provenance():
    def git(*args):
        return subprocess.run(['git', *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    sources = {p.name: sha256(p.read_bytes()).hexdigest()
               for p in Path(__file__).parent.glob('*.py')}
    return {'python': platform.python_version(), 'torch': str(torch.__version__),
            'device': 'cpu', 'features': FEATURE_VERSION,
            'git_revision': git('rev-parse', 'HEAD'),
            'git_status': git('status', '--short', '--', '.'),
            'source_checksums': sources,
            'implementation': 'native-pytorch-gat; no PyG dependency'}


def benchmark(args):
    out = Path(args.out)
    if out.exists():
        raise ValueError('Choose a new output directory; runs are never overwritten')
    out.mkdir(parents=True)
    code_dir = out / 'implementation'
    code_dir.mkdir()
    for source in Path(__file__).parent.glob('*.py'):
        (code_dir / source.name).write_bytes(source.read_bytes())
    torch.set_num_threads(args.threads)
    budget = Budget(expansions=args.budget)
    train_tasks = [synthetic_task(i, split='train') for i in range(args.train_tasks)]
    validation = [synthetic_task(10000 + i, split='validation') for i in range(args.val_tasks)]
    test = [synthetic_task(20000 + i, split='test') for i in range(args.test_tasks)]
    manifest = {'status': 'running', 'provenance': provenance(), 'budget': asdict(budget),
                'train': dataset_manifest(train_tasks), 'validation': dataset_manifest(validation),
                'test': dataset_manifest(test), 'args': vars(args),
                'interpretation': 'Synthetic diagnostic only, not evidence of improved metallurgy RAG.'}
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'tasks.json', train_tasks + validation + test)
    records = training_states(train_tasks, budget, seed=42)
    save_json(out / 'training_states.json', records)
    results = []
    for name in ('bfs', 'heuristic', 'random'):
        for seed in (args.seeds if name == 'random' else [0]):
            rows = evaluate(test, BaselinePolicy(name, seed), budget)
            save_json(out / f'{name}-{seed}-traces.json', rows)
            results.append({'method': name, 'seed': seed, **summarize(rows)})
    for variant in ('mlp', 'gat'):
        for seed in args.seeds:
            print(f'Training {variant}, seed={seed}, states={len(records)}', flush=True)
            model, history = train(records, variant=variant, seed=seed,
                                   epochs=args.epochs, hidden=args.hidden)
            # Threshold selection uses validation rollout, never test labels.
            candidates = []
            for threshold in (0.3, 0.5, 0.7):
                summary = summarize(evaluate(validation, model, budget, stop_threshold=threshold))
                candidates.append({'threshold': threshold, **summary})
            chosen = max(candidates, key=lambda s: (s['known_evidence_success'],
                                                    -s['premature_stop_rate'],
                                                    -s['mean_expansions']))
            metadata = {'training': history, 'validation': candidates,
                        'stop_threshold': chosen['threshold'], 'manifest': manifest}
            checkpoint = out / f'{variant}-{seed}.pt'
            save_checkpoint(checkpoint, model, metadata)
            reloaded, _ = load_checkpoint(checkpoint)
            rows = evaluate(test, reloaded, budget, stop_threshold=chosen['threshold'])
            save_json(out / f'{variant}-{seed}-traces.json', rows)
            result = {'method': variant, 'seed': seed, 'stop_threshold': chosen['threshold'],
                      **summarize(rows), 'training': history}
            results.append(result)
            print(json.dumps({k: v for k, v in result.items() if k != 'training'}), flush=True)
            save_json(out / 'results.json', results)
    manifest['status'] = 'complete'
    save_json(out / 'manifest.json', manifest)
    save_json(out / 'results.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    bench = sub.add_parser('benchmark', help='Exact synthetic tasks; not metallurgy training')
    bench.add_argument('--out', required=True)
    bench.add_argument('--train-tasks', type=int, default=48)
    bench.add_argument('--val-tasks', type=int, default=18)
    bench.add_argument('--test-tasks', type=int, default=36)
    bench.add_argument('--epochs', type=int, default=24)
    bench.add_argument('--hidden', type=int, default=64)
    bench.add_argument('--budget', type=int, default=8)
    bench.add_argument('--threads', type=int, default=1)
    bench.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    supervised = sub.add_parser('train', help='Train from reviewed per-state JSON records')
    supervised.add_argument('--states', required=True)
    supervised.add_argument('--out', required=True)
    supervised.add_argument('--epochs', type=int, default=24)
    supervised.add_argument('--variant', choices=['gat', 'mlp'], default='gat')
    pilot = sub.add_parser('pilot-eval', help='Diagnostic evaluation on saved real neighbourhoods')
    pilot.add_argument('--index', required=True)
    pilot.add_argument('--checkpoints', nargs='+', required=True)
    pilot.add_argument('--out', required=True)
    pilot.add_argument('--budget', type=int, default=8)
    pilot.add_argument('--threads', type=int, default=1)
    pilot.add_argument('--fixed-stop', action='store_true', help='Ignore model STOP; keep budget limits')
    export = sub.add_parser('export-pilot', help='Read bounded Neo4j neighbourhoods without gold injection')
    export.add_argument('--annotations', default='datasets/graph_annotation/pilot_v1/annotations.jsonl')
    export.add_argument('--out', required=True)
    export.add_argument('--uri', default=None)
    public = sub.add_parser('open-benchmark', help='MatKG formal-query benchmark with paired EN/RU surfaces')
    public.add_argument('--csv', required=True)
    public.add_argument('--out', required=True)
    public.add_argument('--train-roots', type=int, default=48)
    public.add_argument('--val-roots', type=int, default=18)
    public.add_argument('--test-roots', type=int, default=36)
    public.add_argument('--epochs', type=int, default=24)
    public.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ablate = sub.add_parser('open-ablation', help='Fixed STOP ablation of saved MatKG checkpoints')
    ablate.add_argument('--run', required=True)
    ablate.add_argument('--out', required=True)
    args = parser.parse_args()
    if args.command == 'benchmark':
        if min(args.train_tasks, args.val_tasks, args.test_tasks, args.threads) < 1:
            parser.error('Task counts and threads must be positive')
        benchmark(args)
    elif args.command == 'open-ablation':
        from .ablation import run
        run(args.run, args.out)
    elif args.command == 'open-benchmark':
        from .open_benchmark import run
        run(args.csv, args.out, train_roots=args.train_roots, val_roots=args.val_roots,
            test_roots=args.test_roots, epochs=args.epochs, seeds=args.seeds)
    elif args.command == 'export-pilot':
        from dotenv import load_dotenv
        from neo4j import GraphDatabase
        from .export import export_pilot
        load_dotenv()
        driver = GraphDatabase.driver(args.uri or os.getenv('NEO4J_URI', 'bolt://localhost:7690'),
                                      auth=(os.getenv('NEO4J_USER', 'neo4j'),
                                            os.getenv('NEO4J_PASSWORD', 'neo4jpass')))
        try:
            with driver.session(database=os.getenv('NEO4J_DATABASE', 'neo4j'),
                                default_access_mode='READ') as session:
                export_pilot(session, args.annotations, args.out)
        finally:
            driver.close()
    elif args.command == 'pilot-eval':
        from .pilot import evaluate_pilot
        torch.set_num_threads(args.threads)
        evaluate_pilot(args.index, args.checkpoints, args.out, Budget(expansions=args.budget),
                       fixed_stop=args.fixed_stop)
    else:
        if Path(args.out).exists():
            parser.error('Checkpoint already exists')
        torch.set_num_threads(1)
        records = json.loads(Path(args.states).read_text())
        model, history = train(records, variant=args.variant, epochs=args.epochs)
        save_checkpoint(args.out, model, {'training': history, 'provenance': provenance(),
                                         'stop_threshold': 0.5,
                                         'warning': 'STOP threshold not validation-calibrated'})


if __name__ == '__main__':
    main()
