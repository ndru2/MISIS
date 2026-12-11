"""Re-evaluate MatKG checkpoints with a fixed action budget, without retraining."""
import json
from pathlib import Path

from .data import save_json
from .environment import Budget
from .evaluate import evaluate, summarize
from .policy import BaselinePolicy, FixedBudgetPolicy
from .train import load_checkpoint


def run(run_dir, out_dir):
    import torch
    torch.set_num_threads(1)
    root, out = Path(run_dir), Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new directory')
    out.mkdir(parents=True)
    manifest = json.loads((root / 'manifest.json').read_text())
    budget = Budget(**manifest['budget'])
    queries = json.loads((root / 'test-queries.json').read_text())
    graph = json.loads((root / 'test-graph.json').read_text())
    tasks = [q | {'graph': graph} for q in queries]
    results = []
    methods = [(f'random-{s}', BaselinePolicy('random', s), s) for s in (0, 1, 2)]
    for checkpoint in sorted(root.glob('*.pt')):
        policy, metadata = load_checkpoint(checkpoint)
        seed = metadata['training']['seed']
        methods.append((checkpoint.stem, FixedBudgetPolicy(policy), seed))
    for name, policy, seed in methods:
        for language in ('en', 'ru'):
            # Paired language tests must start with the same random-generator state.
            active_policy = BaselinePolicy('random', seed) if isinstance(policy, BaselinePolicy) else policy
            rows = evaluate([t for t in tasks if t['language'] == language], active_policy, budget)
            summary = {'method': name, 'seed': seed, 'language': language,
                       'stop_mode': 'fixed_budget', **summarize(rows)}
            results.append(summary)
            save_json(out / f'{name}-{language}-traces.json', rows)
            print(json.dumps(summary), flush=True)
    save_json(out / 'results.json', results)
    save_json(out / 'manifest.json', {'source_run': str(root), 'budget': manifest['budget'],
                                     'training_changed': False, 'feature_version_changed': False,
                                     'purpose': 'Pre-planned fixed STOP ablation; not checkpoint selection'})
    return results
