"""Native PyTorch multi-head, edge-aware GAT plus action and STOP heads."""
from __future__ import annotations

import math
import random

import torch
from torch import nn
from torch.nn import functional as F

from .features import ACTION_DIM, EDGE_DIM, HASH_DIM, NODE_DIM, STATE_DIM, tensorize


class GATLayer(nn.Module):
    """Additive GAT attention, softmax over incoming edges for each head."""

    def __init__(self, hidden=64, heads=4, dropout=0.1):
        super().__init__()
        if hidden % heads:
            raise ValueError('hidden must be divisible by heads')
        self.heads, self.width, self.dropout = heads, hidden // heads, dropout
        self.node = nn.Linear(hidden, hidden, bias=False)
        self.edge = nn.Linear(EDGE_DIM, hidden, bias=False)
        self.att_src = nn.Parameter(torch.empty(heads, self.width))
        self.att_dst = nn.Parameter(torch.empty(heads, self.width))
        self.att_edge = nn.Parameter(torch.empty(heads, self.width))
        self.bias = nn.Parameter(torch.zeros(hidden))
        for a in (self.att_src, self.att_dst, self.att_edge):
            nn.init.xavier_uniform_(a)

    def forward(self, x, edge_index, edge_attr):
        n = len(x)
        src, dst = edge_index
        z = self.node(x).reshape(n, self.heads, self.width)
        ez = self.edge(edge_attr).reshape(-1, self.heads, self.width)
        logits = F.leaky_relu((z[src] * self.att_src).sum(-1)
                             + (z[dst] * self.att_dst).sum(-1)
                             + (ez * self.att_edge).sum(-1), negative_slope=0.2)
        dest = dst[:, None].expand(-1, self.heads)
        maxima = logits.new_full((n, self.heads), -torch.inf)
        maxima.scatter_reduce_(0, dest, logits.detach(), reduce='amax', include_self=True)
        exp = (logits - maxima[dst]).exp()
        sums = logits.new_zeros((n, self.heads)).index_add(0, dst, exp)
        weights = exp / sums[dst].clamp_min(1e-12)
        weights = F.dropout(weights, p=self.dropout, training=self.training)
        messages = z[src] * weights[..., None]
        out = z.new_zeros((n, self.heads, self.width)).index_add(0, dst, messages)
        return out.reshape(n, -1) + self.bias


class NavigationPolicy(nn.Module):
    def __init__(self, hidden=64, heads=4, layers=2, dropout=0.1, variant='gat'):
        super().__init__()
        if variant not in ('gat', 'mlp'):
            raise ValueError('variant must be gat or mlp')
        self.config = dict(hidden=hidden, heads=heads, layers=layers,
                           dropout=dropout, variant=variant)
        self.project = nn.Linear(NODE_DIM, hidden)
        self.layers = nn.ModuleList([GATLayer(hidden, heads, dropout) for _ in range(layers)]
                                    if variant == 'gat' else [])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in self.layers])
        self.query_key = nn.Linear(hidden, hidden, bias=False)
        self.action_query = nn.Linear(2 * hidden + ACTION_DIM, hidden)
        self.action_head = nn.Sequential(nn.Linear(3 * hidden + ACTION_DIM + STATE_DIM, hidden),
                                         nn.ReLU(), nn.Linear(hidden, 1))
        self.stop_head = nn.Sequential(nn.Linear(2 * hidden + STATE_DIM + HASH_DIM, hidden),
                                       nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, data):
        h = F.elu(self.project(data['x']))
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + F.elu(layer(h, data['edge_index'], data['edge_attr'])))
        q = h[data['query_indices']]
        endpoints = data['endpoints']
        pair = torch.cat([h[endpoints[:, 0]], h[endpoints[:, 1]], data['action_x']], dim=1)
        attention = torch.softmax(self.action_query(pair) @ self.query_key(q).t()
                                  / math.sqrt(h.shape[1]), dim=-1)
        context = attention @ q
        state = data['state']
        actions = self.action_head(torch.cat([pair, context, state.expand(len(pair), -1)], 1))
        db = h[:data['db_count']]
        pooled = db.mean(0) if len(db) else h.new_zeros(h.shape[1])
        stop = self.stop_head(torch.cat([pooled, q.mean(0), state, data['evidence_text']]))
        return actions.flatten(), stop.squeeze(-1)

    @torch.no_grad()
    def choose(self, obs, stop_threshold=0.5):
        self.eval()
        logits, stop = self(tensorize(obs))
        probability = float(stop.sigmoid())
        if not len(logits) or (stop_threshold is not None and probability >= stop_threshold):
            return 'STOP', {'stop_probability': probability}
        index = int(logits.argmax())
        return obs['actions'][index]['id'], {
            'stop_probability': probability,
            'action_scores': {a['id']: float(s) for a, s in zip(obs['actions'], logits)}}


class BaselinePolicy:
    def __init__(self, name='bfs', seed=0):
        if name not in ('bfs', 'random', 'heuristic'):
            raise ValueError(name)
        self.name, self.rng = name, random.Random(seed)

    def choose(self, obs, **kwargs):
        actions = obs['actions']
        if not actions:
            return 'STOP', {}
        if self.name == 'random':
            return self.rng.choice(actions)['id'], {}
        if self.name == 'bfs':
            best = min(actions, key=lambda a: (a['depth'], a['id']))
        else:
            best = min(actions, key=lambda a: (-a.get('count', 1), a['depth'], a['id']))
        return best['id'], {}


class FixedBudgetPolicy:
    """Ablation: keep learned action scores but ignore the learned STOP head."""

    def __init__(self, policy):
        self.policy = policy

    def choose(self, obs, **kwargs):
        return self.policy.choose(obs, stop_threshold=None)


def rollout(env, policy, stop_threshold=0.5):
    while env.reason is None:
        obs = env.observation()
        action, diagnostics = policy.choose(obs, stop_threshold=stop_threshold)
        before = len(env.trace)
        env.step(action)
        if len(env.trace) > before:
            env.trace[-1]['policy'] = diagnostics
    return env.result()
