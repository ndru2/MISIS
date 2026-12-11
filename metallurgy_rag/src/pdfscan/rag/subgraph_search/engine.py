"""Executable question -> graph -> GNN index -> source evidence pipeline."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .model import TextFeatures, load
from .query import QuestionParser, validate


class SubgraphSearch:
    def __init__(self, run_dir, checkpoint='gat-0.pt', *, parser=None):
        self.root = Path(run_dir)
        manifest = json.loads((self.root/'manifest.json').read_text())
        if manifest['status'] != 'complete':
            raise ValueError('Subgraph index build is incomplete')
        self.candidates = json.loads((self.root/'candidates.json').read_text())
        if len(self.candidates) != manifest['candidate_count']:
            raise ValueError('Index candidate count mismatch')
        checkpoint = Path(checkpoint)
        if checkpoint.name != str(checkpoint):
            raise ValueError('Checkpoint must be a filename inside run_dir')
        self.model, metadata = load(self.root/checkpoint)
        if 'encoder_sha256' in manifest:
            if manifest['encoder_sha256'].get(checkpoint.name) != sha256((self.root/checkpoint).read_bytes()).hexdigest():
                raise ValueError('Checkpoint differs from index encoder')
            if manifest['candidate_sha256'] != sha256((self.root/'candidates.json').read_bytes()).hexdigest():
                raise ValueError('Candidate index checksum mismatch')
        elif metadata['manifest']['corpus_sha256'] != manifest['corpus_sha256']:
            raise ValueError('Checkpoint corpus does not match index corpus')
        self.vectors = torch.load(self.root/(checkpoint.stem+'-index.pt'), weights_only=True)
        if len(self.vectors) != len(self.candidates):
            raise ValueError('Index embedding count mismatch')
        self.text = TextFeatures(self.root/'text-features.pt')
        if parser is None:
            from .parse_questions import LocalParserLLM
            parser = QuestionParser(LocalParserLLM())
        self.parser = parser

    def search(self, question, *, k=8, top_subgraphs=5, query_graph=None):
        if k < 1 or top_subgraphs < 1:
            raise ValueError('k and top_subgraphs must be positive')
        started = time.monotonic()
        graph = validate(query_graph) if query_graph is not None else self.parser.parse(question)
        parsed_at = time.monotonic()
        data = self.text.prepare([graph])
        encoded_at = time.monotonic()
        query = self.model.encode(data, query=True)
        scores = (query @ self.vectors.t()).flatten()
        ranked = torch.argsort(scores, descending=True, stable=True).tolist()
        evidence = {}
        materialized = 0
        for index in ranked:
            candidate = self.candidates[index]
            materialized += 1
            for fact in candidate['statements']:
                evidence.setdefault(fact['uid'], {'statement': fact, 'score': float(scores[index]),
                                                  'subgraph': candidate['id']})
            if len(evidence) >= k:
                break
        return {'query_graph': graph,
                'query_graph_provenance': 'supplied' if query_graph is not None else
                    getattr(getattr(self.parser, 'llm', None), 'model', 'custom_parser'),
                'constraints_status': 'unverified' if graph['constraints'] else 'none_declared',
                'scientific_sufficiency_verified': False,
                'subgraphs': [{'score': float(scores[i]), **self.candidates[i]}
                             for i in ranked[:top_subgraphs]],
                'evidence': list(evidence.values())[:k],
                'cost': {'parse_seconds': parsed_at-started,
                         'attribute_encoding_seconds': encoded_at-parsed_at,
                         'graph_search_seconds': time.monotonic()-encoded_at,
                         'index_candidates_scored': len(ranked),
                         'candidates_materialized': materialized}}


def search(query, *, candidates=40, config):
    if not isinstance(config, dict) or set(config) - {'run_dir', 'checkpoint'} or 'run_dir' not in config:
        raise ValueError('subgraph_config requires run_dir and optional checkpoint; no gold/query graph fields')
    engine = SubgraphSearch(config['run_dir'], config.get('checkpoint', 'gat-0.pt'))
    result = engine.search(query, k=candidates)
    hits = []
    for entry in result['evidence']:
        fact = entry['statement']; page = fact.get('page')
        hits.append({'unit_id': 'kg:'+fact['uid'], 'unit_type': 'graph_statement',
                     'doc_id': fact.get('doc_id'), 'text': fact.get('text') or fact.get('sentence') or '',
                     'pages': [int(page)] if str(page).isdigit() else [], 'score': entry['score'],
                     'graph': {'backend': 'subgraph', 'execution_mode': 'offline_subgraph_index',
                               'subgraph_id': entry['subgraph'], 'query_graph': result['query_graph'],
                               'constraints_status': result['constraints_status'],
                               'scientific_sufficiency_verified': False, 'cost': result['cost']}})
    return hits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--checkpoint', default='gat-0.pt')
    parser.add_argument('--question', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    if Path(args.out).exists():
        parser.error('Output file exists')
    torch.set_num_threads(2)
    result = SubgraphSearch(args.run, args.checkpoint).search(args.question)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
