"""Diagnostic tasks with construction-proven labels, not metallurgy supervision."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import random

from .environment import Budget, Environment, Snapshot, relation_id

PREDICATES = ('contain', 'produce', 'increase', 'reduce', 'require', 'form', 'dissolve', 'cool')


def synthetic_task(seed, *, split='diagnostic'):
    """Disjoint generated graphs; irrelevant predicates never satisfy the query.

    This deliberately simple benchmark tests machinery. It does not claim natural
    language or causal reasoning, domain generalization, or human-reviewed labels.
    """
    rng = random.Random(seed)
    prefix = f'synthetic-{seed}'
    node_ids = [f'{prefix}-n{i}' for i in range(30)]
    nodes = [{'id': n, 'label': f'material {rng.randrange(1000000)}', 'kind': 'term'}
             for n in node_ids]
    shape = ('single', 'chain', 'branch')[seed % 3]
    length = 1 if shape == 'single' else rng.choice([2, 3])
    desired = rng.sample(PREDICATES, length)
    distractors = [p for p in PREDICATES if p not in desired]
    relations, target_keys, gold_uids = [], [], []

    def add(a, pred, b, target=False):
        uid = f'{prefix}-st{len(relations)}'
        rel = {'source': node_ids[a], 'target': node_ids[b], 'predicate': pred,
               'count': rng.randint(1, 12),
               'statements': [{'uid': uid, 'text': f'{nodes[a]["label"]} {pred} {nodes[b]["label"]}',
                               'doc_id': prefix, 'page': 1, 'sentence_uid': uid}]}
        relations.append(rel)
        if target:
            target_keys.append(relation_id(rel['source'], pred, rel['target']))
            gold_uids.append(uid)

    qnodes = [{'id': 'q0', 'label': nodes[0]['label'], 'variable': False}]
    qedges = []
    active = [0]
    for i, pred in enumerate(desired):
        parent = 0 if shape == 'branch' else i
        add(parent, pred, i + 1, target=True)
        qnodes.append({'id': f'q{i + 1}', 'label': '?result', 'variable': True})
        qedges.append({'from': f'q{parent}', 'predicate': pred, 'to': f'q{i + 1}'})
        active.append(i + 1)
    nxt = length + 1
    for parent in active:
        for _ in range(3):
            add(parent, rng.choice(distractors), nxt)
            nxt += 1
        # A same-predicate inverse edge: direction matters.
        add(nxt, rng.choice(desired), parent)
        nxt += 1
    rng.shuffle(relations)
    query = {'nodes': qnodes, 'edges': qedges, 'constraints': []}
    return {'task_id': prefix, 'origin': 'synthetic_exact_construction', 'split': split,
            'group': prefix, 'shape': shape, 'graph': {'nodes': nodes[:nxt], 'relations': relations},
            'query_graph': query, 'seeds': [node_ids[0]],
            'gold': {'relation_ids': target_keys, 'evidence_sets': [gold_uids]},
            'training_eligible': True,
            'review': {'decision': 'construction_verified', 'scope': 'synthetic_only'}}


def dataset_manifest(tasks):
    canonical = json.dumps(tasks, sort_keys=True, ensure_ascii=False).encode()
    return {'checksum': sha256(canonical).hexdigest(), 'task_count': len(tasks),
            'origin': 'synthetic_exact_construction',
            'warning': 'Technical benchmark; not metallurgy accuracy or RAG improvement.'}


def training_states(tasks, budget=None, seed=0):
    """Ground truth is only accessed in this label builder, outside inference."""
    rng = random.Random(seed)
    records = []
    for task in tasks:
        if task.get('origin') != 'synthetic_exact_construction':
            raise ValueError('Automatic action labelling is restricted to exact synthetic tasks')
        if not task.get('training_eligible') or task.get('split') != 'train':
            raise ValueError('Training requires explicitly eligible train tasks')
        if task.get('review', {}).get('decision') not in ('accept', 'construction_verified'):
            raise ValueError('Unreviewed tasks are not eligible')
        env = Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'], budget)
        goals = set(task['gold']['relation_ids'])
        while True:
            obs = env.observation()
            complete = goals <= set(env.selected)
            labels = [float(a['id'] in goals and a['direction'] == 'forward')
                      for a in obs['actions']]
            records.append({'task_id': task['task_id'], 'observation': obs,
                            'action_labels': labels, 'stop_label': float(complete),
                            'label_source': task['origin'], 'split': 'train',
                            'training_eligible': True, 'review_decision': 'construction_verified'})
            if complete or env.reason:
                break
            good = [a['id'] for a, label in zip(obs['actions'], labels) if label]
            bad = [a['id'] for a, label in zip(obs['actions'], labels) if not label]
            if not good:
                raise ValueError('Ground-truth continuation not reachable under this budget')
            # Occasionally include off-demonstration states, still exactly labelled.
            choice = rng.choice(bad) if bad and rng.random() < 0.15 else rng.choice(good)
            env.step(choice)
    return records


def masked_bce(logits, labels):
    """Unknown labels are None: never turn unreviewed actions into negatives."""
    import torch
    from torch.nn import functional as F
    if len(logits) != len(labels):
        raise ValueError('Action labels must align with available actions')
    indices = [i for i, value in enumerate(labels) if value is not None]
    if not indices:
        return logits.sum() * 0
    targets = torch.tensor([labels[i] for i in indices], dtype=logits.dtype, device=logits.device)
    if not bool(((targets == 0) | (targets == 1)).all()):
        raise ValueError('Only 0, 1 or None labels are allowed')
    return F.binary_cross_entropy_with_logits(logits[indices], targets)


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
