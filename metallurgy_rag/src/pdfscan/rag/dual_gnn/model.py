"""Two independent Siamese GATs: entity-incidence graph and directed line graph."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json

import torch
from torch import nn
from torch.nn import functional as F

from pdfscan.rag.learned_graph.features import EDGE_DIM
from pdfscan.rag.learned_graph.policy import GATLayer
from pdfscan.rag.subgraph_search.query import predicate_label

FORMAT = 'lexical-clone-dual-gnn-v1'


def document_graph(document):
    nodes = document['graph']['nodes']
    ids = {n['id']: f'n{i}' for i, n in enumerate(nodes)}
    return {'nodes': [{'id': ids[n['id']], 'label': n['label'], 'variable': False} for n in nodes],
            'edges': [{'from': ids[r['source']], 'to': ids[r['target']],
                       'predicate': predicate_label(r['predicate'])}
                      for r in document['graph']['relations']], 'constraints': []}


def semantic_keys(graph, kind):
    labels = {n['id']: n['label'].casefold() for n in graph['nodes']}
    if kind == 'node':
        return [labels[n['id']] for n in graph['nodes']]
    return [(labels[e['from']], predicate_label(e['predicate']), labels[e['to']])
            for e in graph['edges']]


def line_links(graph, max_incident=24):
    """Typed SS/ST/TS/TT incidence. Cap neighbours, never remove original REL items."""
    incident = defaultdict(list)
    for i, edge in enumerate(graph['edges']):
        incident[edge['from']].append((i, 0))
        incident[edge['to']].append((i, 1))
    links = {(i, i, 4) for i in range(len(graph['edges']))}
    proposed = 0
    for entries in incident.values():
        entries = sorted(entries, key=lambda v: sha256(json.dumps(
            graph['edges'][v[0]], sort_keys=True).encode()).hexdigest())
        for a, role_a in entries:
            proposed += len(entries)-1
            for b, role_b in [v for v in entries if v[0] != a][:max_incident]:
                links.add((a, b, 2*role_a+role_b))
    links = sorted(links)
    return links, {'proposed_line_messages': proposed,
                   'kept_line_messages': len(links)-len(graph['edges']),
                   'max_incident': max_incident}


def prepare(graph, text):
    # The node network sees entity/predicate incidence, not storage IDs or source text.
    node_data = text.prepare([graph])[0]
    labels = {n['id']: n for n in graph['nodes']}
    chunks = []
    for edge in graph['edges']:
        a, b = labels[edge['from']], labels[edge['to']]
        chunks.extend(['passage: '+('' if a.get('variable') else a['label']),
                       'passage: '+edge['predicate'],
                       'passage: '+('' if b.get('variable') else b['label'])])
    x = text.vector(chunks).reshape(len(graph['edges']), -1)
    flags = torch.tensor([[float(labels[e['from']].get('variable', False)),
                           float(e.get('predicate_variable', False)),
                           float(labels[e['to']].get('variable', False)),
                           float(bool(graph['constraints']))] for e in graph['edges']])
    links, stats = line_links(graph)
    edges = torch.tensor([[a,b] for a,b,_ in links]).t().long()
    attrs = torch.zeros(len(links), EDGE_DIM)
    for i, (_,_,kind) in enumerate(links):
        attrs[i,kind] = 1
    return {'node': node_data, 'edge': (torch.cat([x,flags],1), edges, attrs),
            'node_count': len(graph['nodes']), 'edge_count': len(graph['edges']),
            'line_cost': stats}


class ItemEncoder(nn.Module):
    def __init__(self, input_dim, hidden=64, structure=True):
        super().__init__()
        self.config = dict(input_dim=input_dim, hidden=hidden, structure=structure)
        self.project = nn.Linear(input_dim, hidden)
        self.layers = nn.ModuleList([GATLayer(hidden, 4, 0.1) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.output = nn.Linear(hidden, hidden)

    def forward(self, data):
        x, edge, attrs = data
        if not self.config['structure']:
            edge = torch.arange(len(x)).repeat(2,1)
            attrs = torch.zeros(len(x), EDGE_DIM)
        h = F.elu(self.project(x))
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + F.elu(layer(h, edge, attrs)))
        return F.normalize(self.output(h), dim=-1)


def alignment_loss(left, right, keys, selected, temperature=0.1):
    """Known clone correspondences; repeated semantic items are multiple positives."""
    logits = left[selected] @ right.t() / temperature
    mask = torch.tensor([[keys[i] == k for k in keys] for i in selected])
    return (torch.logsumexp(logits,1) - torch.logsumexp(
        logits.masked_fill(~mask, -torch.inf),1)).mean()


def save(path, models, metadata):
    torch.save({'format': FORMAT, 'models': {k: {'config': m.config,
        'weights': m.state_dict()} for k,m in models.items()}, 'metadata': metadata}, path)


def load(path):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if value['format'] != FORMAT:
        raise ValueError('Not a lexical-clone dual GNN checkpoint')
    models = {}
    for key,data in value['models'].items():
        model = ItemEncoder(**data['config']); model.load_state_dict(data['weights']); model.eval()
        models[key] = model
    return models, value['metadata']
