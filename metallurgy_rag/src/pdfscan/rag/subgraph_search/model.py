"""Frozen local E5 attributes, directed GAT encoders and contrastive retrieval."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from pdfscan.rag.learned_graph.policy import GATLayer
from pdfscan.rag.learned_graph.features import EDGE_DIM
from .index import tensor_spec

FORMAT = 'directed-subgraph-retrieval-v1'


class TextFeatures:
    model_name = 'intfloat/multilingual-e5-base'

    def __init__(self, cache):
        self.cache = Path(cache)
        self.values = torch.load(self.cache, weights_only=True) if self.cache.exists() else {}
        self.tokenizer = self.model = None

    def ensure(self, texts):
        missing = sorted(set(texts) - self.values.keys())
        if not missing:
            return
        if self.model is None:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self.model = AutoModel.from_pretrained(self.model_name, local_files_only=True).eval()
        for start in range(0, len(missing), 32):
            chunk = missing[start:start+32]
            inputs = self.tokenizer(chunk, padding=True, truncation=True, max_length=96,
                                    return_tensors='pt')
            with torch.no_grad():
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1)
                vectors = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
            self.values.update(zip(chunk, vectors.cpu()))
            if start % 1024 == 0:
                print(f'E5 attributes {start}/{len(missing)}', flush=True)
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.values, self.cache)

    def vector(self, texts):
        self.ensure(texts)
        return torch.stack([self.values[t] for t in texts])

    def prepare(self, graphs):
        specs = [tensor_spec(g) for g in graphs]
        self.ensure(['passage: ' + t for s in specs for t in s['texts']])
        result = []
        for s in specs:
            x = torch.cat([self.vector(['passage: ' + t for t in s['texts']]),
                           torch.tensor(s['flags'])], dim=1)
            attrs = torch.zeros(len(s['links']), EDGE_DIM)
            for i, k in enumerate(s['kinds']):
                attrs[i, k] = 1
            result.append((x, torch.tensor(s['links']).t().long(), attrs))
        return result


def pack(graphs, *, structure=True):
    xs, edges, attrs, groups = [], [], [], []
    offset = 0
    for i, (x, edge, attr) in enumerate(graphs):
        xs.append(x); groups.extend([i] * len(x))
        if structure:
            edges.append(edge + offset); attrs.append(attr)
        else:
            # Preserve text/type attributes, erase every relationship and incidence.
            self_edges = torch.arange(len(x)).repeat(2, 1) + offset
            edges.append(self_edges); attrs.append(torch.zeros(len(x), EDGE_DIM))
        offset += len(x)
    return torch.cat(xs), torch.cat(edges, 1), torch.cat(attrs), torch.tensor(groups)


class GraphRetriever(nn.Module):
    def __init__(self, input_dim=772, hidden=64, *, structure=True):
        super().__init__()
        self.config = {'input_dim': input_dim, 'hidden': hidden, 'structure': structure}
        self.project = nn.Linear(input_dim, hidden)
        self.layers = nn.ModuleList([GATLayer(hidden, 4, 0.1) for _ in range(2)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.query = nn.Linear(hidden * 2, hidden)
        self.candidate = nn.Linear(hidden * 2, hidden)

    def forward(self, graphs, *, query=False):
        x, edges, attrs, group = pack(graphs, structure=self.config['structure'])
        h = F.elu(self.project(x))
        for layer, norm in zip(self.layers, self.norms):
            h = norm(h + F.elu(layer(h, edges, attrs)))
        count = len(graphs)
        sums = h.new_zeros(count, h.shape[1]).index_add_(0, group, h)
        means = sums / torch.bincount(group).unsqueeze(1)
        maximum = h.new_full((count, h.shape[1]), -torch.inf)
        maximum.scatter_reduce_(0, group[:, None].expand_as(h), h, reduce='amax', include_self=True)
        pooled = torch.cat([means, maximum], 1)
        return F.normalize((self.query if query else self.candidate)(pooled), dim=-1)

    @torch.no_grad()
    def encode(self, graphs, *, query=False, batch_size=128):
        self.eval()
        if not graphs:
            return torch.empty(0, self.config['hidden'])
        return torch.cat([self(graphs[i:i+batch_size], query=query)
                          for i in range(0, len(graphs), batch_size)])


def save(path, model, metadata):
    torch.save({'format': FORMAT, 'config': model.config, 'weights': model.state_dict(),
                'metadata': metadata}, path)


def load(path):
    data = torch.load(path, weights_only=True, map_location='cpu')
    if data['format'] != FORMAT:
        raise ValueError('Not a subgraph retrieval checkpoint')
    model = GraphRetriever(**data['config'])
    model.load_state_dict(data['weights']); model.eval()
    return model, data['metadata']
