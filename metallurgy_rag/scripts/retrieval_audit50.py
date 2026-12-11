"""Frozen, source-held-out retrieval diagnostic; no training, answers or judge.

Run with PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python.
Preparation and question annotations are frozen in datasets/retrieval_audit.
The parser phase reads questions and the train-only lexicon, never the gold.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
from statistics import mean, pstdev
import subprocess
import time

import httpx

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'reports/graph_search/query_subgraph_pairs_v2'
DATA = ROOT / 'datasets/retrieval_audit/diagnostic50_20261129_v1'
RUN = ROOT / 'reports/graph_search/retrieval_diagnostic50_20261129_v1'


def read(path):
    return json.loads(Path(path).read_text())


def read_lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


class LocalParserClient:
    """Same Qwen schema/options as production, on a temporary private local port."""
    model = 'qwen3:8b'

    def __init__(self, schema, endpoint):
        self.schema, self.endpoint, self.calls = schema, endpoint, []

    def generate(self, messages, *, temperature=0):
        payload = {'model': self.model, 'messages': messages, 'stream': False,
                   'think': False, 'format': self.schema, 'keep_alive': '10m',
                   'options': {'temperature': temperature, 'seed': 2026, 'num_predict': 1400}}
        started = time.monotonic()
        response = httpx.post(self.endpoint + '/api/chat', json=payload, timeout=240)
        response.raise_for_status()
        raw = response.json()
        self.calls.append({'request': payload, 'raw_response': raw,
                           'wall_seconds': time.monotonic() - started})
        return raw['message']['content']


def parse_questions(endpoint, workers):
    from pdfscan.rag.query_subgraph.query import lexical_entries, parse
    from pdfscan.rag.subgraph_search.query import SCHEMA

    manifest = read(DATA / 'manifest.json')
    assert digest(DATA / 'inputs.jsonl') == manifest['file_sha256']['inputs.jsonl']
    inputs = read_lines(DATA / 'inputs.jsonl')
    entries = lexical_entries(read(PARENT / 'lexicon.json'))
    path = RUN / 'parsed.jsonl'
    previous = read_lines(path) if path.exists() else []
    done = {r['id'] for r in previous}
    tags = httpx.get(endpoint + '/api/tags', timeout=10).json()
    model = next(m for m in tags['models'] if m['name'] == 'qwen3:8b')
    server = httpx.get(endpoint + '/api/version', timeout=10).json()
    save(RUN / 'parser_config.json', {'model': model, 'server': server, 'endpoint': endpoint,
         'workers': workers, 'seed': 2026, 'temperature': 0, 'max_tokens': 1400,
         'schema': SCHEMA, 'implementation_sha256': digest(__file__),
         'inputs_sha256': digest(DATA / 'inputs.jsonl'),
         'llm_inputs': 'question and fixed train-only dictionary hints; no source text, gold, source IDs or reference graph',
         'latency_note': 'Observed wall time includes local request queueing; not a controlled performance comparison.'})

    def one(record):
        started = time.monotonic()
        client = LocalParserClient(SCHEMA, endpoint)
        try:
            graph, expansion, attempts, usage = parse(record['question'], entries, llm=client)
            value = {'status': 'ok', 'graph': graph, 'expansion': expansion, 'attempts': attempts}
        except Exception as exc:
            value = {'status': 'error', 'graph': None, 'error': type(exc).__name__ + ': ' + str(exc)}
        return dict(record, **value, calls=client.calls, seconds=time.monotonic() - started)

    with ThreadPoolExecutor(max_workers=workers) as executor, path.open('a') as stream:
        futures = [executor.submit(one, r) for r in inputs if r['id'] not in done]
        for future in as_completed(futures):
            row = future.result()
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
            stream.flush()
            previous.append(row)
            print(json.dumps({'parsed': len(previous), 'total': len(inputs), 'id': row['id'],
                              'status': row['status'], 'seconds': round(row['seconds'], 2)}, ensure_ascii=False), flush=True)
    assert len(previous) == len(inputs)


def source_metrics(ordered_uids, accepted):
    """Single known source-fragment target, alternative Statement carriers accepted."""
    accepted = set(accepted)
    first = next((rank for rank, uid in enumerate(ordered_uids, 1) if uid in accepted), None)
    return {**{f'hit_at_{k}': bool(first and first <= k) for k in (1, 8, 128, 256)},
            'first_source_rank': first,
            'reciprocal_rank_at_256': 1 / first if first and first <= 256 else 0.}


def evaluate():
    import torch
    from pdfscan.rag.query_subgraph.model import FrozenText, load, spec, prepare_from_spec
    from pdfscan.rag.query_subgraph.query import attach_hints, expand, lexical_entries
    from pdfscan.rag.query_subgraph.benchmark import baseline_result
    from pdfscan.rag.query_subgraph.search import retrieve
    from pdfscan.rag.subgraph_search.benchmark import ExpansionSession

    torch.set_num_threads(2)
    frozen = read(DATA / 'manifest.json')
    for name, checksum in frozen['file_sha256'].items():
        assert digest(DATA / name) == checksum, 'Frozen task inputs changed'
    assert digest(PARENT / 'candidates.json') == frozen['index_sha256']
    for name, checksum in frozen['checkpoints'].items():
        assert digest(PARENT / name) == checksum, 'Frozen checkpoint changed'
    integrity = read(PARENT / 'integrity.json')['sha256']
    for name in [f'paired_gat-{seed}-index.pt' for seed in (0, 1, 2)] + ['paired_no_messages-0.pt', 'paired_no_messages-0-index.pt']:
        assert digest(PARENT / name) == integrity[name]
    inputs = read_lines(DATA / 'inputs.jsonl')
    gold = {r['id']: r for r in read_lines(DATA / 'gold.jsonl')}
    manuals = {r['id']: r['query_graph'] for r in read_lines(DATA / 'manual_query_graphs.jsonl')}
    parsed = {r['id']: r for r in read_lines(RUN / 'parsed.jsonl')}
    assert {r['id'] for r in inputs} == set(parsed)
    candidates = read(PARENT / 'candidates.json')
    statements = {s['uid']: s for c in candidates for s in c['statements']}
    docs = read(PARENT / 'source-documents.json')
    entries = lexical_entries(read(PARENT / 'lexicon.json'))
    feature_cache = RUN / 'frozen-text.pt'
    if not feature_cache.exists():
        shutil.copyfile(PARENT / 'frozen-text.pt', feature_cache)
    text = FrozenText(feature_cache)
    cached_stats = dict(text.stats)
    index = torch.load(PARENT / 'prepared-index.pt', weights_only=True)
    text_index = torch.stack([r['base'] for r in index])
    query_specs = {}
    for row in inputs:
        question, qid = row['question'], row['id']
        expansion = expand(question, entries)
        query_specs[(qid, 'manual')] = spec(attach_hints(manuals[qid], expansion), question=question)
        if parsed[qid]['graph']:
            query_specs[(qid, 'auto')] = spec(parsed[qid]['graph'], question=question)
    started = time.monotonic()
    text.ensure([v for s in query_specs.values() for v in s['texts'] + [s['base']]] + ['query: ' + r['question'] for r in inputs])
    prepared = {key: prepare_from_spec(value, text) for key, value in query_specs.items()}
    preparation_seconds = time.monotonic() - started
    text_queries = {r['id']: {'hints': prepared[(r['id'], 'manual')]['base'],
                              'raw': text.vector(['query: ' + r['question']])[0]} for r in inputs}
    legacy = ExpansionSession(docs)
    rows = []

    def evaluate_result(task, method, seed, result, seconds, parser_mode=None, source_ranks=None):
        ordered = [e['statement']['uid'] for e in result.get('candidate_evidence', [])]
        target = gold[task['id']]
        accepted = target['source_statement_uids']
        output = {'id': task['id'], 'method': method, 'seed': seed, 'parser_mode': parser_mode,
                  **source_metrics(ordered, accepted), 'returned_uids': ordered,
                  'returned_count': len(ordered), 'cost': result.get('cost', {}), 'inference_seconds': seconds,
                  'parser_error': parser_mode == 'auto' and parsed[task['id']]['status'] != 'ok',
                  'source_in_index': bool(set(accepted) & statements.keys()),
                  'node': source_metrics([r['statement']['uid'] for r in result.get('node_evidence', [])], accepted),
                  'edge': source_metrics([r['statement']['uid'] for r in result.get('edge_evidence', [])], accepted),
                  'top_evidence': [{'uid': uid, 'sentence_uid': statements[uid].get('sentence_uid'),
                       'sentence': statements[uid].get('sentence'), 'doc_id': statements[uid].get('doc_id'),
                       'page': statements[uid].get('page'), 'source_target': uid in accepted} for uid in ordered[:12]]}
        fragments = {}
        for uid in ordered:
            statement = statements[uid]
            key = ' '.join((statement.get('sentence') or statement.get('text') or uid).casefold().split())
            fragments.setdefault(key, uid)
        output['after_sentence_deduplication'] = source_metrics(list(fragments.values()), accepted)
        output['unique_sentences_at_8'] = len({' '.join((statements[uid].get('sentence') or uid).casefold().split()) for uid in ordered[:8]})
        output['unique_sentences_in_pool'] = len(fragments)
        if source_ranks:
            output['best_target_subgraph_rank'] = source_ranks
        rows.append(output)
        return output

    for task in inputs:
        for kind in ('raw', 'hints'):
            started = time.monotonic()
            result = baseline_result(text_queries[task['id']][kind] @ text_index.t(), candidates)
            evaluate_result(task, 'e5_' + kind, 0, result, time.monotonic() - started)
        started = time.monotonic()
        facts, cost = legacy.search(task['question'], k=256)
        evaluate_result(task, 'old_graph_core', 0, {'candidate_evidence': [{'statement': s} for s in facts], 'cost': cost}, time.monotonic() - started)

    for model_kind, seeds in [('paired_gat', (0, 1, 2)), ('paired_no_messages', (0,))]:
        for seed in seeds:
            models, metadata = load(PARENT / f'{model_kind}-{seed}.pt')
            vectors = torch.load(PARENT / f'{model_kind}-{seed}-index.pt', weights_only=True)
            for task in inputs:
                for mode in (('auto', 'manual') if model_kind == 'paired_gat' else ('auto',)):
                    data = prepared.get((task['id'], mode))
                    started = time.monotonic()
                    if data is None:
                        result = {'cost': {'reason': 'parser_error_no_fallback'}}
                        ranks = None
                        inference_seconds = time.monotonic() - started
                    else:
                        with torch.no_grad():
                            scores = {k: models[k].encode([data], k) @ vectors[k].t() for k in models}
                        result = retrieve(scores, candidates)
                        inference_seconds = time.monotonic() - started
                        accepted = set(gold[task['id']]['source_statement_uids'])
                        target_indices = {i for i, c in enumerate(candidates) if any(s['uid'] in accepted for s in c['statements'])}
                        ranks = {kind: min(rank for rank, i in enumerate(torch.argsort(scores[kind].flatten(), descending=True, stable=True).tolist(), 1) if i in target_indices) for kind in models}
                    evaluate_result(task, model_kind, seed, result, inference_seconds, mode, ranks)
            print(f'Evaluated {model_kind} seed={seed}', flush=True)

    # Original clone-trained encoder, same new automatic question graphs. This
    # isolates the encoder/features; it does not repeat the old free LLM rewrite.
    from pdfscan.rag.dual_gnn.model import load as load_clone, prepare as prepare_clone
    from pdfscan.rag.dual_gnn.search import retrieve as retrieve_clone
    from pdfscan.rag.subgraph_search.model import TextFeatures
    clone_root = ROOT / 'reports/graph_search/dual_gnn_v2'
    clone_frozen = read(clone_root / 'frozen-checkpoints.json')
    for name in ['dual_gat-0.pt', 'dual_gat-0-index.pt']:
        assert digest(clone_root / name) == clone_frozen[name]
    clone_cache = RUN / 'clone-text-features.pt'
    if not clone_cache.exists():
        shutil.copyfile(clone_root / 'text-features.pt', clone_cache)
    clone_text = TextFeatures(clone_cache)
    clone_models, _ = load_clone(clone_root / 'dual_gat-0.pt')
    clone_vectors = torch.load(clone_root / 'dual_gat-0-index.pt', weights_only=True)
    clone_nodes, clone_edges = read(clone_root / 'nodes.json'), read(clone_root / 'edges.json')
    clone_text.prepare([r['graph'] for r in parsed.values() if r['graph']])
    for task in inputs:
        graph = parsed[task['id']]['graph']
        if graph:
            qdata = prepare_clone(graph, clone_text)
            started = time.monotonic()
            original = retrieve_clone(graph, qdata, clone_vectors, clone_nodes, clone_edges, clone_models)
            result = dict(original, candidate_evidence=original['combined_evidence'])
        else:
            started = time.monotonic()
            result = {'cost': {'reason': 'parser_error_no_fallback'}}
        row = evaluate_result(task, 'clone_dual_gat', 0, result, time.monotonic() - started, 'auto')
        union = {r['statement']['uid'] for k in ('node_evidence', 'edge_evidence') for r in result.get(k, [])}
        row['source_in_full_two_head_union'] = bool(union & set(gold[task['id']]['source_statement_uids']))
        row['source_in_clone_index'] = any(s['uid'] in gold[task['id']]['source_statement_uids'] for e in clone_edges for s in e['statements'])
    print('Evaluated original clone-trained encoder on same new automatic graphs', flush=True)
    with (RUN / 'traces.jsonl').open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    save(RUN / 'evaluation_manifest.json', {'status': 'complete', 'questions': len(inputs), 'trace_rows': len(rows),
         'parent_run': str(PARENT), 'data_manifest_sha256': digest(DATA / 'manifest.json'),
         'dataset_files_sha256': frozen['file_sha256'], 'checkpoint_sha256': frozen['checkpoints'],
         'index_sha256': digest(PARENT / 'candidates.json'), 'parser_sha256': digest(RUN / 'parsed.jsonl'),
         'source_sha256': digest(__file__), 'python': platform.python_version(),
         'versions': {n: version(n) for n in ['torch', 'transformers', 'numpy', 'httpx']},
         'git_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
         'git_dirty_for_project': bool(subprocess.check_output(['git', 'status', '--porcelain', '--', '.'], cwd=ROOT, text=True).strip()),
         'new_text_feature_preparation_seconds': preparation_seconds,
         'new_texts_encoded': text.stats['new_texts_encoded'] - cached_stats['new_texts_encoded'],
         'new_texts_truncated': text.stats['texts_truncated'] - cached_stats['texts_truncated'],
         'provenance_note': 'Index, pretrained weights and source cache unchanged; new query feature cache isolated in this run.',
         'constraints': {'scientific_sufficiency_verified': False, 'conditions_preserved_as_text_not_executed': True},
         'clone_encoder_control': {'checkpoint_sha256': digest(clone_root / 'dual_gat-0.pt'),
               'same_current_question_parser': True, 'old_free_llm_query_rewrite_repeated': False,
               'original_combined_pool_limit': 128},
         'reranker': False, 'answer_generator': False, 'judge': False})
    # Detect accidental writes to the original assets after the run as well.
    assert digest(PARENT / 'candidates.json') == frozen['index_sha256']
    for name, checksum in frozen['checkpoints'].items():
        assert digest(PARENT / name) == checksum
    shutil.copyfile(__file__, RUN / 'implementation.py')
    summarize(rows, gold)


def summarize(rows=None, gold=None):
    rows = rows or read_lines(RUN / 'traces.jsonl')
    gold = gold or {r['id']: r for r in read_lines(DATA / 'gold.jsonl')}
    groups = defaultdict(list)
    for r in rows:
        groups[(r['method'], r['parser_mode'], r['seed'])].append(r)
    summaries = []
    for (method, parser, seed), values in groups.items():
        def stats(vs):
            return {'n': len(vs), **{f'hit_at_{k}': sum(r[f'hit_at_{k}'] for r in vs) for k in (1, 8, 128, 256)},
                    'mrr_at_256': mean(r['reciprocal_rank_at_256'] for r in vs)}
        item = {'method': method, 'parser': parser, 'seed': seed, **stats(values),
                'parser_errors': sum(r['parser_error'] for r in values),
                'mean_inference_seconds': mean(r['inference_seconds'] for r in values),
                'mean_returned': mean(r['returned_count'] for r in values),
                'by_source_language': {lang: stats([r for r in values if gold[r['id']]['source_language'] == lang]) for lang in ('ru', 'en')}}
        summaries.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
    save(RUN / 'summary.json', summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['parse', 'evaluate', 'summary'])
    parser.add_argument('--endpoint', default='http://127.0.0.1:11435')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if args.phase == 'parse':
        parse_questions(args.endpoint, args.workers)
    elif args.phase == 'evaluate':
        evaluate()
    else:
        summarize()


if __name__ == '__main__':
    main()
