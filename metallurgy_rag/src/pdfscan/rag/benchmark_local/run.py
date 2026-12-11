"""Read-only retrieval + bounded local Qwen generation and evaluation.

PYTHONPATH=src venv/bin/python -m pdfscan.rag.benchmark_local.run --out reports/local_ru_v1
Interrupted runs resume by exact request hash; no reference labels enter search.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import time

import httpx

from .protocol import (GRADE_SCHEMA, atomic_json, context_text, digest, formulae,
                       generation_messages, grading_messages, load_cases)
from .diagnostics import mechanical, CALCULATIONS, clear_refusal


MODEL = 'qwen3:8b'
E5 = 'intfloat/multilingual-e5-base'
GNN_ROOT = 'reports/graph_search/query_subgraph_pairs_v2'
# Production budgets, frozen before looking at benchmark results.
MODES = {
    'V': ('vector',), 'B': ('bm25',), 'G': ('graph',),
    'VB': ('vector', 'bm25'), 'VG': ('vector', 'graph'),
    'BG': ('bm25', 'graph'), 'VBG': ('vector', 'bm25', 'graph'),
    'N': ('gnn',), 'VN': ('vector', 'gnn'), 'BN': ('bm25', 'gnn'),
    'VBN': ('vector', 'bm25', 'gnn'),
    'V256': ('vector',), 'B256': ('bm25',), 'G256': ('graph',),
    'VB256': ('vector','bm25'), 'VG256': ('vector','graph'),
    'BG256': ('bm25','graph'), 'VBG256': ('vector','bm25','graph')}


def select_main(cases, selection_file=None):
    if not selection_file:return cases
    selection=json.loads(Path(selection_file).read_text())
    ids=selection['ids'];known={r['id'] for r in cases if r['dataset']=='main_ru'}
    if len(ids)!=len(set(ids)) or set(ids)-known:raise ValueError('Invalid main subset IDs')
    return [r for r in cases if r['dataset']!='main_ru' or r['id'] in set(ids)]


class LocalCalls:
    """Only localhost, stable options, disk cache includes full prompt and schema."""
    def __init__(self, root, model_digest):
        self.db = sqlite3.connect(Path(root) / 'calls.sqlite')
        self.db.execute('CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, payload TEXT, result TEXT)')
        self.db.commit()
        self.model_digest = model_digest
        self.http = httpx.Client(timeout=httpx.Timeout(240, connect=10))

    def call(self, messages, *, schema=None, max_tokens=256):
        payload = {'model': MODEL, 'stream': False, 'think': False, 'keep_alive': '1h',
                   'messages': messages, 'options': {'temperature': 0, 'seed': 2026,
                   'num_predict': max_tokens, 'num_ctx': 8192}}
        if schema:
            payload['format'] = schema
        key = digest({'payload': payload, 'model_digest': self.model_digest})
        found = self.db.execute('SELECT result FROM calls WHERE key=?', (key,)).fetchone()
        if found:
            return json.loads(found[0]) | {'cache_hit': True}
        started = time.monotonic()
        response = self.http.post('http://127.0.0.1:11434/api/chat', json=payload)
        response.raise_for_status()
        raw = response.json()
        result = {k: raw.get(k) for k in ['eval_count', 'prompt_eval_count', 'total_duration',
                    'eval_duration', 'prompt_eval_duration', 'done_reason']}
        result.update({'text': raw['message']['content'].strip(), 'seconds': time.monotonic()-started,
                       'request_key': key, 'cache_hit': False})
        if result['done_reason'] == 'length' or not result['text']:
            raise ValueError('Truncated or empty local response: ' + key)
        if schema:
            json.loads(result['text'])
        self.db.execute('INSERT OR REPLACE INTO calls VALUES (?,?,?)',
                        (key, json.dumps(payload, ensure_ascii=False), json.dumps(result, ensure_ascii=False)))
        self.db.commit()
        return result

    def client(self, schema, max_tokens):
        parent = self
        class Client:
            model = MODEL
            def __init__(self):
                self.calls = []
            def generate(self, messages, *, temperature=0):
                result = parent.call(messages, schema=schema, max_tokens=max_tokens)
                self.calls.append({k: v for k, v in result.items() if k != 'text'})
                return result['text']
        return Client()


def selected_rankings(raw, methods):
    return {k: v for k, v in raw.items() if
            (k.startswith('dense_') and 'vector' in methods) or
            (k == 'bm25' and 'bm25' in methods) or
            (k == 'graph' and 'graph' in methods) or (k == 'gnn' and 'gnn' in methods)}


def candidate_pool(rankings, budget):
    from pdfscan.rag.retrieval import fuse_rankings, _group_key
    best = {}
    for hit in fuse_rankings(rankings):
        key = _group_key(hit)
        if key and key not in best:
            best[key] = hit
    return list(best.values())[:budget]


def rerank_key(hit):
    # Same Statement UID may have different rendering in graph_core and GNN.
    # Scores are reusable only for identical actual cross-encoder input.
    return (hit['unit_id'], hit.get('text') or '', hit.get('parent_chunk_id') or '')


def score_unique(reranker, question, texts):
    """Same pair content -> same score, regardless of Statement storage identity."""
    unique = list(dict.fromkeys(texts))
    scores = dict(zip(unique, reranker.score(question, unique)))
    return [scores[text] for text in texts], len(unique)


class Retrieval:
    def __init__(self, root, calls, enable_gnn=True):
        import torch
        from dotenv import load_dotenv
        from neo4j import GraphDatabase
        from pdfscan.rag import qdrant_index as qi
        from pdfscan.rag.rerank import CrossEncoderReranker
        load_dotenv('.env')
        torch.set_num_threads(2)
        self.root, self.calls = Path(root), calls
        self.client = qi._client(qi.DEFAULT_URL)
        self.vocab = qi.SparseVocab.load()
        self.driver = GraphDatabase.driver(os.getenv('NEO4J_URI', 'bolt://127.0.0.1:7690'),
            auth=(os.getenv('NEO4J_USER', 'neo4j'), os.getenv('NEO4J_PASSWORD', 'neo4jpass')),
            connection_timeout=10, max_transaction_retry_time=10)
        self.reranker = CrossEncoderReranker(device='mps', max_length=512, batch_size=16)
        self.engine = None
        if enable_gnn:
            from pdfscan.rag.query_subgraph.engine import QuestionSubgraphSearch
            self.engine = QuestionSubgraphSearch(GNN_ROOT)
            # Read base cache, retain new query attributes in memory. Do not rewrite training artifacts.
            self.engine.text.flush = lambda: None
        self.encode_cache = {}

    def dense(self, query):
        from pdfscan.rag import qdrant_index as qi
        if query not in self.encode_cache:
            self.encode_cache[query] = qi._encode([query], E5, is_query=True)[0][0]
        return self.encode_cache[query]

    def neural(self, question):
        import torch
        from pdfscan.rag.query_subgraph.query import parse
        from pdfscan.rag.subgraph_search.query import SCHEMA
        from pdfscan.rag.query_subgraph.model import prepare_from_spec, spec
        from pdfscan.rag.query_subgraph.search import retrieve
        graph, expansion, attempts, usage = parse(question, self.engine.entries,
            llm=self.calls.client(SCHEMA, 1400))
        data = prepare_from_spec(spec(graph, question=question), self.engine.text)
        with torch.no_grad():
            scores = {k: self.engine.models[k].encode([data], k) @ self.engine.vectors[k].t()
                      for k in self.engine.models}
        result = retrieve(scores, self.engine.candidates, pool=128)
        hits = []
        for entry in result['candidate_evidence']:
            fact = entry['statement']; page = fact.get('page')
            hits.append({'unit_id': 'kg:' + fact['uid'], 'unit_type': 'graph_statement',
                         'doc_id': fact.get('doc_id'), 'text': fact.get('text') or fact.get('sentence') or '',
                         'pages': [int(page)] if str(page).isdigit() else [], 'score': entry['score'],
                         'graph': {'backend': 'query_subgraph', 'match_channels': entry['channels'],
                                   'constraints_status': 'unverified' if graph['constraints'] else 'none_declared'}})
        trace = {k: result[k] for k in ['cost', 'node_matches', 'edge_matches']}
        trace.update({'query_graph': graph, 'expansion': expansion, 'parser_attempts': attempts, 'parser_usage': usage})
        return hits, trace

    def search(self, question):
        from qdrant_client import models
        from pdfscan.rag import qdrant_index as qi, graph
        from pdfscan.rag.normalize import normalize_query
        from pdfscan.rag.retrieval import route_query, Evidence, _structured
        started = time.monotonic()
        query = normalize_query(question)
        profile = route_query(query)
        raw, costs, errors = {}, {}, {}
        dense = self.dense(query)
        filt = qi._filter(profile.filters)
        channels = {qi.VECTOR_NAMES[k]: dense for k in profile.vector_kinds}
        ids, values = self.vocab.encode(qi.domain_tokenize(query))
        channels['bm25'] = models.SparseVector(indices=ids, values=values)
        # The GNN backend uses an outer budget of 256, including its flat channels.
        for channel, vector in channels.items():
            begin = time.monotonic()
            try:
                result = self.client.query_points(collection_name=qi.DEFAULT_COLLECTION, using=channel,
                    query=vector, query_filter=filt, limit=256, with_payload=True)
                raw[channel] = [dict(p.payload or {}, score=float(p.score)) for p in result.points]
            except Exception as exc:
                raw[channel] = []; errors[channel] = type(exc).__name__ + ': ' + str(exc)[:300]
            costs[channel] = time.monotonic()-begin
        begin = time.monotonic()
        try:
            raw['graph'] = graph.search(query, candidates=40, driver=self.driver)
        except Exception as exc:
            raw['graph'] = []; errors['graph'] = type(exc).__name__ + ': ' + str(exc)[:300]
        costs['graph'] = time.monotonic()-begin
        begin = time.monotonic()
        try:
            raw['graph256'] = graph.search(query, candidates=256, driver=self.driver)
        except Exception as exc:
            raw['graph256'] = []; errors['graph256'] = type(exc).__name__ + ': ' + str(exc)[:300]
        costs['graph256'] = time.monotonic()-begin
        trace = None
        if self.engine:
            begin = time.monotonic()
            try:
                raw['gnn'], trace = self.neural(query)
            except Exception as exc:
                raw['gnn'] = []; errors['gnn'] = type(exc).__name__ + ': ' + str(exc)[:300]
            costs['gnn'] = time.monotonic()-begin
        pools = {}
        for mode, methods in MODES.items():
            if 'gnn' in methods and self.engine is None:
                continue
            budget = 256 if 'gnn' in methods or mode.endswith('256') else 40
            scoped = dict(raw)
            if mode.endswith('256'):
                scoped['graph'] = raw['graph256']
            ranked = {k: v[:budget] for k, v in selected_rankings(scoped, methods).items()}
            pools[mode] = candidate_pool(ranked, budget)
        union = {rerank_key(r): r for pool in pools.values() for r in pool}
        parent_ids = list({r['parent_chunk_id'] for r in union.values() if r.get('parent_chunk_id')})
        parents = qi.retrieve_units(parent_ids, client=self.client)
        texts, unit_ids = [], list(union)
        contexts = {}
        for uid in unit_ids:
            hit = union[uid]; parent = parents.get(hit.get('parent_chunk_id') or '')
            contexts[uid] = (parent or hit).get('text') or hit.get('parent_text') or ''
            texts.append((hit.get('text') or '') + '\n' + contexts[uid])
        begin = time.monotonic()
        values, unique_pair_count = score_unique(self.reranker, question, texts)
        if self.reranker._failed:
            raise RuntimeError('Cross-encoder unavailable; lexical fallback forbidden in this evaluation')
        import torch
        if torch.backends.mps.is_available():
            # Return inactive PyTorch allocations before Ollama uses the same unified memory.
            torch.mps.empty_cache()
        relevance = dict(zip(unit_ids, values))
        costs['reranker_union'] = time.monotonic()-begin
        modes = {}
        for mode, pool in pools.items():
            accepted = sorted(pool, key=lambda r: -relevance[rerank_key(r)])
            accepted = [r for r in accepted if relevance[rerank_key(r)] >= .55][:8]
            evidence = []
            for hit in accepted:
                uid = hit['unit_id']; key = rerank_key(hit)
                evidence.append(asdict(Evidence(unit_id=uid, unit_type=hit.get('unit_type') or 'chunk',
                    text=hit.get('text') or '', context=contexts[key], parent_chunk_id=hit.get('parent_chunk_id'),
                    document_id=hit.get('doc_id'), pages=tuple(hit.get('pages') or []), score=float(hit['score']),
                    retrieval_channels=tuple(hit.get('retrieval_channels', [])), structured=_structured(hit),
                    relevance_score=round(float(relevance[key]), 4))))
            mode_errors = dict(errors)
            if mode.endswith('256'):
                mode_errors.pop('graph', None)
                if 'graph256' in errors: mode_errors['graph'] = errors['graph256']
            modes[mode] = {'evidence': evidence, 'context': context_text(evidence),
                'candidate_count': len(pool), 'candidate_ids': [r['unit_id'] for r in pool],
                'candidate_documents': [r.get('doc_id') for r in pool],
                'backend_errors': {k: v for k, v in mode_errors.items() if
                    k in selected_rankings({k: []}, MODES[mode])}}
        return {'question': question, 'modes': modes, 'channel_counts': {k: len(v) for k,v in raw.items()},
                'costs_seconds': costs, 'seconds': time.monotonic()-started, 'errors': errors, 'gnn_trace': trace,
                'reranker_pairs': len(union), 'reranker_unique_pairs': unique_pair_count, 'router': asdict(profile)}


def evaluate(calls, case, answer, context):
    result = calls.call(grading_messages(case['question'], answer, case['reference_answer'], context,
                                        case['task_type']), schema=GRADE_SCHEMA, max_tokens=320)
    value = json.loads(result['text'])
    refusal = clear_refusal(answer) or value['grounding'] == 'abstention'
    value['clear_refusal_rule'] = clear_refusal(answer)
    value['correctness'] = {'incorrect': 0, 'partial': .5, 'correct': 1}[value['answer_quality']]
    value['refusal'] = refusal
    value['hallucination'] = not refusal and value['grounding'] in ('unsupported', 'contradicted')
    expected = set(formulae(case['reference_answer']))
    value['formula_reference_coverage'] = len(expected & set(formulae(answer)))/len(expected) if expected else None
    value['call'] = {k: v for k,v in result.items() if k != 'text'}
    return value


def process_case(case, retrieval, calls, out, *, oracle=True):
    path = out / 'cases' / (case['id'] + '.json')
    if path.exists():
        return
    modes = dict(retrieval['modes'])
    if oracle:
        modes['oracle'] = {'context': '[E1]\n' + case['oracle_context'][:10000], 'evidence': []}
    results, generations = {}, {}
    for mode, data in modes.items():
        try:
            if not data['context']:
                generation = {'text': ('The supplied sources contain insufficient information to answer.'
                    if case.get('language', 'ru') == 'en' else 'В предоставленных источниках недостаточно данных для ответа.'),
                              'seconds': 0, 'eval_count': 0, 'search_abstention': True}
            else:
                generation = calls.call(generation_messages(case['question'], data['context'],
                    language=case.get('language', 'ru')), max_tokens=256)
            generations[mode] = generation
        except Exception as exc:
            results[mode] = {'error': type(exc).__name__ + ': ' + str(exc)[:350]}
    # Preserve exact per-request messages; reuse shared prefixes before switching tasks.
    for mode, data in modes.items():
        if mode not in generations:continue
        generation = generations[mode]
        try:
            grade = evaluate(calls, case, generation['text'], data['context'])
            evidence = data.get('evidence', [])
            results[mode] = {'answer': generation, 'grade': grade,
                'mechanical': mechanical(case, generation['text'], 1 if mode == 'oracle' else len(evidence)),
                'evidence_ids': [e['unit_id'] for e in evidence],
                'evidence_documents': [e['document_id'] for e in evidence],
                'source_document_hit_at_8': bool(case.get('doc_id') and any(e['document_id'] == case['doc_id'] for e in evidence)),
                'source_document_hit_before_reranker': bool(case.get('doc_id') and case['doc_id'] in data.get('candidate_documents', [])),
                'backend_errors': data.get('backend_errors', {})}
        except Exception as exc:
            results[mode] = {'error': type(exc).__name__ + ': ' + str(exc)[:350]}
    if case['dataset'] == 'pilot_ru':
        try:
            results['detector_calibration'] = {'answer': {'text': case['candidate_answer']},
                'grade': evaluate(calls, case, case['candidate_answer'], '[E1]\n' + case['oracle_context'])}
        except Exception as exc:
            results['detector_calibration'] = {'error': str(exc)[:350]}
    atomic_json(path, {'case': {k:v for k,v in case.items() if k != 'oracle_context'},
                      'question_key': case['question_key'], 'results': results})


def summarize(out):
    rows = [json.loads(p.read_text()) for p in sorted((out/'cases').glob('*.json'))]
    aggregates = []
    for dataset in ('pilot_ru', 'main_ru', 'calculation_ru'):
        selected = [r for r in rows if r['case']['dataset'] == dataset]
        modes = sorted({m for r in selected for m in r['results']})
        for subset in ['all', 'chemical_formula', 'number_unit', 'calculation_candidate']:
            sub = [r for r in selected if subset == 'all' or r['case']['tags'].get(subset)]
            for mode in modes:
                items = [r['results'][mode] for r in sub if mode in r['results']]
                valid = [r for r in items if 'grade' in r]
                if not items:
                    continue
                n = len(items); nv = len(valid)
                aggregates.append({'dataset': dataset, 'subset': subset, 'mode': mode, 'n': n,
                    'graded': nv, 'errors': n-nv,
                    'correctness': sum(r['grade']['correctness'] for r in valid)/n,
                    'fully_correct': sum(r['grade']['correctness'] == 1 for r in valid)/n,
                    'hallucination_rate_among_graded': sum(r['grade']['hallucination'] for r in valid)/nv if nv else None,
                    'refusal_rate_among_graded': sum(r['grade']['refusal'] for r in valid)/nv if nv else None,
                    'document_hit_at_8': sum(r.get('source_document_hit_at_8', False) for r in items)/n})
    detection = [(r['case']['gold_hallucination'], r['results'].get('detector_calibration', {}).get('grade', {}).get('hallucination'))
                 for r in rows if r['case']['dataset'] == 'pilot_ru']
    confusion = Counter(('ungraded' if pred is None else 'tp' if gold and pred else 'fn' if gold else 'fp' if pred else 'tn') for gold,pred in detection)
    summary = {'updated_at': datetime.now(timezone.utc).isoformat(), 'completed_cases': len(rows),
        'datasets': dict(Counter(r['case']['dataset'] for r in rows)), 'aggregates': aggregates,
        'detector_confusion': dict(confusion), 'limitations': [
            'Reference annotations are model-checked synthetic candidates, not expert gold.',
            'Qwen3:8b generates and judges in separate calls; judge is not an independent model.',
            'Pilot has 60 candidate answers but 12 source groups and 13 unique retrieval questions.',
            'GNN index corpus is smaller than flat/Neo4j; compare coverage separately.',
            'calculation_candidate is a broad pretag, not a verified arithmetic benchmark.',
            'Search is fixed top-8 with common context limits; product adaptive coverage loop is disabled.',
            'Classic production budget 40; matched controls with suffix 256; GNN budget 256, preserving both 128-element heads.']}
    atomic_json(out/'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--dataset', choices=['pilot_ru', 'main_ru', 'calculation_ru', 'all'], default='all')
    parser.add_argument('--stage', choices=['all', 'retrieval', 'answers', 'summary'], default='all')
    parser.add_argument('--no-gnn', action='store_true')
    parser.add_argument('--no-oracle', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--main-selection',type=Path)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'summary':
        print(json.dumps(summarize(out), ensure_ascii=False)); return
    planned_cases = select_main(load_cases('.'),args.main_selection)
    cases = planned_cases
    cases = sorted(cases, key=lambda r: ({'pilot_ru':0,'calculation_ru':1,'main_ru':2}[r['dataset']], r['id']))
    if args.dataset != 'all':
        cases = [r for r in cases if r['dataset'] == args.dataset]
    if args.limit:
        cases = cases[:args.limit]
    tags = httpx.get('http://127.0.0.1:11434/api/tags', timeout=15).json()
    model = next(m for m in tags['models'] if m['name'] == MODEL)
    config = {'version': 1, 'generator_model': MODEL, 'judge_model': MODEL, 'model_digest': model['digest'],
              'model_quantization': model['details']['quantization_level'], 'seed': 2026,
              'embedding_model': E5, 'reranker_model': 'BAAI/bge-reranker-v2-m3',
              'reranker_max_length': 512, 'reranker_device': 'mps', 'reranker_threshold': .55,
              'modes': MODES, 'gnn_run': GNN_ROOT, 'gnn_checkpoint': 'paired_gat-0.pt',
              'prompt_protocol_sha256': digest(Path(__file__).with_name('protocol.py').read_text()),
              'runner_sha256': digest(Path(__file__).read_text()), 'context_chars': 10000,
              'diagnostics_sha256': digest(Path(__file__).with_name('diagnostics.py').read_text()),
              'enable_gnn': not args.no_gnn, 'enable_oracle': not args.no_oracle,
              'per_evidence_chars': 1600, 'top_k': 8, 'adaptive_coverage_loop': False}
    config['scheduling']='generate_all_modes_then_grade_same_request_payloads'
    config['mps_inactive_cache_release']='after_shared_reranker'
    config['main_selection_sha256']=digest(args.main_selection.read_text()) if args.main_selection else None
    manifest = out/'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(config)):
        raise ValueError('Frozen config changed; use a different output directory')
    atomic_json(manifest, config)
    atomic_json(out/'cases_manifest.json', [{k:v for k,v in r.items() if k not in ['oracle_context', 'candidate_answer', 'reference_answer', 'evidence_quote']} for r in planned_cases])
    calls = LocalCalls(out, model['digest'])
    retrieval = None
    started = time.monotonic()
    for index, case in enumerate(cases, 1):
        path = out/'retrieval'/(case['question_key']+'.json')
        if path.exists():
            found = json.loads(path.read_text())
        elif args.stage != 'answers':
            if retrieval is None:
                retrieval = Retrieval(out, calls, enable_gnn=not args.no_gnn)
            found = retrieval.search(case['question'])
            atomic_json(path, found)
        else:
            raise ValueError('Missing retrieval for ' + case['id'])
        if args.stage != 'retrieval':
            process_case(case, found, calls, out, oracle=not args.no_oracle)
        if index % 5 == 0 or index == len(cases):
            summary = summarize(out)
            print(json.dumps({'progress': index, 'total': len(cases), 'case': case['id'],
                'completed_cases': summary['completed_cases'], 'elapsed_seconds': round(time.monotonic()-started, 1),
                'retrieval_errors': found.get('errors')}, ensure_ascii=False), flush=True)
    summarize(out)
    if retrieval:
        retrieval.driver.close()
        retrieval.client.close()


if __name__ == '__main__':
    main()
