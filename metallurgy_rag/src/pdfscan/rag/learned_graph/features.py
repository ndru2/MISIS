"""Fixed, stateless text hashing and a joint visible/query graph. No ID embeddings."""
from __future__ import annotations

from collections import Counter
from hashlib import blake2b
import json
import math
import re

import torch

HASH_DIM = 64
NODE_DIM = HASH_DIM + 12
EDGE_DIM = HASH_DIM + 4
ACTION_DIM = HASH_DIM + 10
STATE_DIM = 8
FEATURE_VERSION = 'hash64-visible-query-v2'


def tokens(text):
    return re.findall(r'[\w%°]+', str(text).lower())


def text_vector(text):
    values = [0.0] * HASH_DIM
    for word in tokens(text):
        digest = blake2b(word.encode(), digest_size=8).digest()
        values[int.from_bytes(digest[:4], 'little') % HASH_DIM] += 1 if digest[4] % 2 else -1
    norm = math.sqrt(sum(v * v for v in values)) or 1
    return [v / norm for v in values]


def overlap(a, b):
    a, b = set(tokens(a)), set(tokens(b))
    return len(a & b) / max(1, len(a | b))


def state_features(obs):
    used, budget = obs['used'], obs['budget']
    return [used['expansions'] / budget['expansions'],
            used['edges'] / budget['edges'], used['statements'] / budget['statements'],
            min(len(obs['evidence']) / 10, 1), min(len(obs['selected_relations']) / 10, 1),
            min(len(obs['actions']) / 64, 1), float(bool(obs['evidence'])), 1.0]


def tensorize(obs):
    allowed = {'query_graph', 'nodes', 'actions', 'selected_relations', 'evidence',
               'budget', 'used', 'reason'}
    if set(obs) != allowed:
        raise ValueError('Observation must contain only the environment-visible input fields')
    nodes, query = obs['nodes'], obs['query_graph']
    idx = {n['id']: i for i, n in enumerate(nodes)}
    qi = {n['id']: len(nodes) + i for i, n in enumerate(query['nodes'])}
    x = []
    for n in nodes:
        flags = [0.0, float(n['opened']), float(n['seed']), 0.0,
                 min(n['depth'] / 10, 1), float(n.get('kind') == 'word'),
                 float(n.get('kind') == 'term'), float(n.get('kind') in ('chem', 'formula')),
                 0.0, 0.0, 0.0, 1.0]
        x.append(text_vector(n.get('label', '')) + flags)
    constraint_text = json.dumps(query.get('constraints', []), ensure_ascii=False, sort_keys=True)
    for n in query['nodes']:
        incident = ' '.join(r['predicate'] for r in query['edges']
                            if n['id'] in (r['from'], r['to']))
        flags = [1.0, 0.0, 0.0, float(n.get('variable', False)), 0, 0, 0, 0, 0, 0, 0, 1]
        x.append(text_vector(n.get('label', '') + ' ' + constraint_text + ' ' + incident) + flags)

    edges, attrs = [], []

    def connect(a, b, pred, flags):
        edges.append([a, b]); attrs.append(text_vector(pred) + flags)

    known = {r['id']: r for r in obs['selected_relations']}
    known.update({a['id']: a for a in obs['actions']})
    for r in known.values():
        connect(idx[r['source']], idx[r['target']], r['predicate'], [1, 0, 0, 0])
        connect(idx[r['target']], idx[r['source']], r['predicate'], [1, 1, 0, 0])
    for r in query['edges']:
        connect(qi[r['from']], qi[r['to']], r['predicate'], [0, 0, 1, 0])
        connect(qi[r['to']], qi[r['from']], r['predicate'], [0, 1, 1, 0])
    # Cross-links only use input labels, not gold entity bindings.
    for n in nodes:
        for q in query['nodes']:
            if not q.get('variable') and overlap(n.get('label', ''), q.get('label', '')):
                connect(idx[n['id']], qi[q['id']], '', [0, 0, 0, 1])
                connect(qi[q['id']], idx[n['id']], '', [0, 0, 0, 1])
    for i in range(len(x)):
        connect(i, i, '', [0, 0, 0, 0])

    action_x, endpoints = [], []
    done = Counter(r['predicate'] for r in obs['selected_relations'])
    needed = Counter(r['predicate'] for r in query['edges'] if not r['predicate'].startswith('?'))
    lookup = {n['id']: n for n in nodes}
    for a in obs['actions']:
        src, dst = lookup[a['source']], lookup[a['target']]
        known_preds = [r['predicate'] for r in query['edges'] if not r['predicate'].startswith('?')]
        flags = [float(a['direction'] == 'forward'), float(a['direction'] == 'reverse'),
                 min(math.log1p(a.get('count', 1)) / 10, 1), min(a['depth'] / 10, 1),
                 float(src['opened']), float(dst['opened']),
                 float(a['predicate'] in needed),
                 float(needed[a['predicate']] > done[a['predicate']]),
                 max((overlap(a['predicate'], p) for p in known_preds), default=0),
                 min(len(obs['evidence']) / 10, 1)]
        action_x.append(text_vector(a['predicate']) + flags)
        endpoints.append([idx[a['source']], idx[a['target']]])
    # Already-read frame text is an allowed state feature. Future frames are absent.
    evidence_text = ' '.join(str(s.get('text', '')) for s in obs['evidence'])
    return {
        'x': torch.tensor(x, dtype=torch.float32),
        'edge_index': torch.tensor(edges, dtype=torch.long).t().contiguous(),
        'edge_attr': torch.tensor(attrs, dtype=torch.float32),
        'action_x': torch.tensor(action_x, dtype=torch.float32).reshape(-1, ACTION_DIM),
        'endpoints': torch.tensor(endpoints, dtype=torch.long).reshape(-1, 2),
        'query_indices': torch.tensor(list(qi.values()), dtype=torch.long),
        'db_count': len(nodes), 'state': torch.tensor(state_features(obs)),
        'evidence_text': torch.tensor(text_vector(evidence_text)),
    }
