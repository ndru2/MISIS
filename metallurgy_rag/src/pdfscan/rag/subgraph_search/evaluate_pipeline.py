"""Evaluate cached local question graphs and full-book scientific-question diagnostics."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
from statistics import mean
import time

import torch

from pdfscan.rag.learned_graph.data import save_json
from .benchmark import ExpansionSession, matches, scored_rows, summary
from .index import build_index, graph_text
from .model import TextFeatures, load
from .query import equivalent


def run(run_dir, parser_dir, book_dir, out_dir, annotations):
    root, out = Path(run_dir), Path(out_dir)
    parsed = json.loads((Path(parser_dir)/'questions.json').read_text())
    if len(parsed) != 74:
        raise ValueError('Expected complete 28 validation + 38 test + 8 pilot parser run')
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    text = TextFeatures(root/'text-features.pt')
    results = []
    candidates = json.loads((root/'candidates.json').read_text())
    metric_keys = ('known_success_at_8', 'subgraph_hit_at_1', 'subgraph_hit_at_5',
                   'known_evidence_recall', 'index_evidence_coverage')
    def failed_parse(task, pool):
        coverage = {s['uid'] for c in pool for s in c['statements']}
        return {'task_id': task['task_id'], 'language': task['language'], 'family': task['family'],
                'failure_type': 'query_parse_error', **{k: 0 for k in metric_keys},
                'index_evidence_coverage': any(set(g) <= coverage for g in task['gold_sets'])}
    tasks = json.loads((root/'test-tasks.json').read_text())
    lookup = {(t['task_id'], t['language']): t for t in parsed if t['split'] == 'test'}
    graph_quality = []
    usable, graphs = [], []
    for t in tasks:
        p = lookup[(t['task_id'], t['language'])]
        graph = p['query_graph']
        exact = bool(graph and equivalent(t['query_graph'], graph))
        graph_quality.append({'task_id': t['task_id'], 'language': t['language'],
                              'parse_status': p['status'], 'formal_graph_exact': exact})
        if graph:
            usable.append(t); graphs.append(graph)
    save_json(out/'parser-quality.json', graph_quality)
    qprepared = text.prepare(graphs)
    for variant in ('gat', 'no_structure'):
        for seed in (0, 1, 2):
            model, _ = load(root/f'{variant}-{seed}.pt')
            vectors = torch.load(root/f'{variant}-{seed}-index.pt', weights_only=True)
            rows = scored_rows(usable, model.encode(qprepared, query=True) @ vectors.t(), candidates)
            # Parser errors are system failures, never removed from denominator.
            row_lookup = {(r['task_id'], r['language']): r for r in rows}
            for t in tasks:
                if (t['task_id'], t['language']) not in row_lookup:
                    rows.append(failed_parse(t, candidates))
            save_json(out/f'{variant}-{seed}-parsed-traces.json', rows)
            for lang in ('en', 'ru'):
                results.append({'scope': 'formal_parsed', 'method': variant, 'seed': seed,
                                'language': lang, **summary([r for r in rows if r['language'] == lang])})

    # Add the ENTIRE source book independently of any question/gold edge, not old 24-neighbour snapshots.
    parent_manifest = json.loads((root/'manifest.json').read_text())
    documents = json.loads((Path(parent_manifest['source_run'])/'documents.json').read_text())
    book_index = json.loads((Path(book_dir)/'index.json').read_text())
    book_documents = [json.loads((Path(book_dir)/d['file']).read_text()) for d in book_index]
    corpus = documents + book_documents
    save_json(out/'documents.json', corpus)
    full_candidates = build_index(corpus)
    save_json(out/'candidates.json', full_candidates)
    full_prepared = text.prepare([c['graph'] for c in full_candidates])
    pilot = []
    for line in Path(annotations).read_text().splitlines():
        t = json.loads(line)
        gold = [[s['statement_uid'] for s in t['candidate_statements']
                 if s.get('exists_in_rel_graph')]]
        if not gold[0]:
            raise ValueError('Pilot has no known graph Statement')
        pilot.append({'task_id': t['id'], 'question': t['question'], 'language': 'ru',
                      'family': 'previously_inspected_cobalt_book', 'shape': 'scientific_pilot',
                      'query_graph': t['query_graph_draft'], 'gold_sets': gold})
    pilot_parsed = {t['task_id']: t for t in parsed if t['split'] == 'pilot'}
    for query_source in ('manual', 'parsed'):
        selected, queries = [], []
        for t in pilot:
            q = t['query_graph'] if query_source == 'manual' else pilot_parsed[t['task_id']]['query_graph']
            if q:
                selected.append(t); queries.append(q)
        pq = text.prepare(queries)
        for variant in ('gat', 'no_structure'):
            for seed in (0, 1, 2):
                model, _ = load(root/f'{variant}-{seed}.pt')
                vectors_path = out/f'{variant}-{seed}-index.pt'
                vectors = torch.load(vectors_path, weights_only=True) if vectors_path.exists() else model.encode(full_prepared)
                if not vectors_path.exists(): torch.save(vectors, vectors_path)
                scores = model.encode(pq, query=True) @ vectors.t()
                rows = scored_rows(selected, scores, full_candidates)
                for t in pilot:
                    if t['task_id'] not in {r['task_id'] for r in rows}:
                        rows.append(failed_parse(t, full_candidates))
                save_json(out/f'pilot-{query_source}-{variant}-{seed}-traces.json', rows)
                results.append({'scope': 'pilot_'+query_source, 'method': variant,
                                'seed': seed, 'language': 'ru', **summary(rows)})

    baseline = ExpansionSession(corpus)
    old_rows = []
    for t in pilot:
        evidence, cost = baseline.search(t['question'])
        found = {s['uid'] for s in evidence}; gold = [set(g) for g in t['gold_sets']]
        old_rows.append({'task_id': t['task_id'], 'returned_uids': sorted(found),
            'known_success_at_8': any(g <= found for g in gold),
            'known_evidence_recall': max(len(g & found)/len(g) for g in gold), **cost})
    save_json(out/'pilot-old_graph_core-traces.json', old_rows)
    results.append({'scope': 'pilot_raw', 'method': 'old_graph_core', 'seed': 0, 'language': 'ru',
                    **{k: mean(float(r[k]) for r in old_rows)
                       for k in ('known_success_at_8', 'known_evidence_recall')}})
    # Text baseline: same indexed subgraphs, original question, identical output k.
    text.ensure(['passage: '+graph_text(c['graph']) for c in full_candidates] +
                ['query: '+t['question'] for t in pilot])
    dense = text.vector(['passage: '+graph_text(c['graph']) for c in full_candidates])
    qdense = text.vector(['query: '+t['question'] for t in pilot])
    dense_rows = scored_rows(pilot, qdense @ dense.t(), full_candidates)
    save_json(out/'pilot-text_e5-traces.json', dense_rows)
    results.append({'scope': 'pilot_raw', 'method': 'text_e5', 'seed': 0, 'language': 'ru', **summary(dense_rows)})
    save_json(out/'results.json', results)
    for result in results:
        print(json.dumps(result), flush=True)
    save_json(out/'manifest.json', {'status': 'complete', 'source_run': str(root),
        'parser_run': str(parser_dir), 'full_book_export': str(book_dir),
        'candidate_count': len(full_candidates), 'original_candidate_count': len(candidates),
        'book_relations': sum(len(d['graph']['relations']) for d in book_documents),
        'parser_graph_exact_rate': mean(r['formal_graph_exact'] for r in graph_quality),
        'pilot_questions': len(pilot), 'pilot_gold_scope': 'Known Statement UID, not full scientific correctness',
        'constraints_verified': False, 'candidate_sha256': sha256(json.dumps(full_candidates,sort_keys=True).encode()).hexdigest(),
        'limitations': ['Previously inspected eight-question pilot; not independent new test.',
                       'Full-book export is read-only and gold-independent; book excluded from training.',
                       'GNN attributes encode REL heads, not full Statement qualifiers; constraints unverified.',
                       'Old expansion control on snapshot uses shared lexical linker, not live Alias/fulltext.',
                       'Text baseline uses same subgraph triple text, not a production vector-RAG benchmark.']})
    implementation = out/'implementation'; implementation.mkdir()
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copyfile(p, implementation/p.name)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--parser-run', required=True)
    parser.add_argument('--book-export', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--annotations', default='datasets/graph_annotation/pilot_v1/annotations.jsonl')
    args = parser.parse_args()
    run(args.run, args.parser_run, args.book_export, args.out, args.annotations)
