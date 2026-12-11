"""Source-held-out subgraph retrieval, text baseline and original expansion control."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
import time

import torch
from torch.nn import functional as F

from pdfscan.rag import graph_core
from pdfscan.rag.graph_terms import query_terms
from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.learned_graph.own_data import document_tasks
from .index import build_index, candidate_graph, graph_text
from .model import TextFeatures, GraphRetriever, save, load
from .query import template_question, parse_template, predicate_label


def matches(query, graph):
    """Exact, injective directed pattern execution. Formal labels only, no science QA."""
    qnodes = {n['id']: n for n in query['nodes']}
    gnodes = {n['id']: n for n in graph['nodes']}
    answers = []

    def visit(i, binding, selected):
        if i == len(query['edges']):
            answers.append(tuple(selected)); return
        q = query['edges'][i]
        for j, e in enumerate(graph['edges']):
            if j in selected or predicate_label(q['predicate']) != predicate_label(e['predicate']):
                continue
            trial = dict(binding)
            for qid, gid in ((q['from'], e['from']), (q['to'], e['to'])):
                node = qnodes[qid]
                if qid in trial and trial[qid] != gid:
                    break
                if qid not in trial and gid in trial.values():
                    break
                if not node.get('variable') and node['label'].casefold() != gnodes[gid]['label'].casefold():
                    break
                trial[qid] = gid
            else:
                visit(i + 1, trial, selected + [j])
    visit(0, {}, [])
    return answers


def evidence_sets(query, documents):
    gold = set()
    known = {n['label'].casefold() for n in query['nodes'] if not n.get('variable')}
    for doc in documents:
        labels = {n['label'].casefold() for n in doc['graph']['nodes']}
        if not known <= labels:
            continue
        all_relations = doc['graph']['relations']
        # candidate_graph only collects first 8 statements per REL, but graph includes all edges.
        graph = candidate_graph(doc, all_relations)['graph']
        for path in matches(query, graph):
            gold.add(tuple(sorted(min(s['uid'] for s in all_relations[i]['statements']) for i in path)))
    return [list(g) for g in sorted(gold)]


class ExpansionSession:
    """Execute original expand/statements_for on the SAME snapshot, with fixed seeds.

    This is not a Neo4j fulltext-index emulation. Seed linking is common and explicit.
    """
    def __init__(self, documents):
        self.nodes, self.relations = {}, {}
        self.edges_read = self.statements_read = 0
        for d in documents:
            self.nodes.update({n['id']: n for n in d['graph']['nodes']})
            for r in d['graph']['relations']:
                key = (r['source'], r['predicate'], r['target'])
                entry = self.relations.setdefault(key, {'source': r['source'], 'target': r['target'],
                                                       'predicate': r['predicate'], 'statements': []})
                entry['statements'].extend(r['statements'])
        for r in self.relations.values():
            r['count'] = len({s['uid'] for s in r['statements']})

    def link(self, question):
        forms = query_terms(question)
        ranked = []
        for n in self.nodes.values():
            label = n.get('label', '').casefold()
            score = sum(bool(f and f.casefold() in label) for f in forms)
            if score:
                ranked.append((-score, n['id']))
        return [n for _, n in sorted(ranked)[:12]]

    def path(self, r, seed):
        other = r['target'] if seed == r['source'] else r['source']
        return {'nodes': [self.nodes[seed], self.nodes[other]],
                'rels': [{'from': r['source'], 'to': r['target'], 'predicate': r['predicate'],
                          'count': r['count'], 'origin': None}]}

    def run(self, cypher, **params):
        if cypher == graph_core.CYPHER_STATEMENTS:
            rows = []
            for key in params['keys']:
                rel = self.relations[(key['from'], key['predicate'], key['to'])]
                selected = sorted(rel['statements'], key=lambda s: s['uid'])[:params['per_rel_fetch']]
                self.statements_read += len(selected)
                rows.extend(dict(s, **key) for s in selected)
            return rows
        seeds = set(params['ids'])
        if 'between' in cypher:
            raise ValueError('Unexpected Cypher')
        if 'MATCH p =' in cypher:
            rows = [self.path(r, min(r['source'], r['target'])) for r in self.relations.values()
                    if r['source'] in seeds and r['target'] in seeds and r['source'] != r['target']]
            rows.sort(key=lambda p: -p['rels'][0]['count'])
            self.edges_read += len(rows[:params['limit']])
            return rows[:params['limit']]
        if cypher == graph_core.CYPHER_NEIGHBOURS:
            rows = []
            for seed in params['ids']:
                rels = [r for r in self.relations.values() if seed in (r['source'], r['target'])]
                rels.sort(key=lambda r: (self.nodes[r['target'] if r['source'] == seed else r['source']].get('kind') == 'word',
                                         -r['count'], r['source'], r['predicate'], r['target']))
                rows.extend(self.path(r, seed) for r in rels[:params['per_seed']])
            self.edges_read += len(rows)
            return rows
        raise ValueError('Unsupported original graph query')

    def search(self, question, *, k=8):
        self.edges_read = self.statements_read = 0
        seeds = self.link(question)
        paths = graph_core.expand(self, seeds, depth=1, limit=40)
        facts = graph_core.statements_for(self, paths)
        unique = {}
        for p in paths:
            p['facts'] = [s for r in p['rels'] for s in facts.get((r['from'], r['predicate'], r['to']), [])]
            p['score'] = graph_core.score_path(p, seeds)
            if p['facts']:
                unique.setdefault(graph_core.path_key(p), p)
        result = {}
        for p in sorted(unique.values(), key=lambda p: -p['score'])[:40]:
            for st in p['facts']:
                result.setdefault(st['uid'], st)
        return list(result.values())[:k], {'seeds': seeds, 'edges_read': self.edges_read,
                                          'statements_read': self.statements_read}


def scored_rows(tasks, scores, candidates, *, k=8):
    rows = []
    for task, values in zip(tasks, scores):
        ranked = torch.argsort(values, descending=True, stable=True).tolist()
        gold = [set(g) for g in task['gold_sets']]
        top1 = {s['uid'] for s in candidates[ranked[0]]['statements']}
        top5 = {s['uid'] for i in ranked[:5] for s in candidates[i]['statements']}
        evidence = {}
        read = 0
        for i in ranked:
            read += 1
            for st in candidates[i]['statements']:
                evidence.setdefault(st['uid'], st)
            if len(evidence) >= k:
                break
        found = set(list(evidence)[:k])
        coverage = {s['uid'] for c in candidates for s in c['statements']}
        rows.append({'task_id': task['task_id'], 'language': task['language'],
                     'family': task['family'], 'shape': task['shape'],
                     'known_success_at_8': any(g <= found for g in gold),
                     'subgraph_hit_at_1': any(g <= top1 for g in gold),
                     'subgraph_hit_at_5': any(g <= top5 for g in gold),
                     'known_evidence_recall': max((len(g & found)/len(g) for g in gold), default=0),
                     'index_evidence_coverage': any(g <= coverage for g in gold),
                     'top_candidates': [{'id': candidates[i]['id'], 'score': float(values[i])}
                                        for i in ranked[:5]], 'returned_uids': sorted(found),
                     'candidates_materialized': read})
    return rows


def summary(rows):
    return {k: mean(float(r[k]) for r in rows) for k in (
        'known_success_at_8', 'subgraph_hit_at_1', 'subgraph_hit_at_5',
        'known_evidence_recall', 'index_evidence_coverage')}


def run(source_run, out_dir, *, epochs=12, seeds=(0, 1, 2)):
    from pdfscan.rag.learned_graph.__main__ import provenance
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    documents = json.loads((Path(source_run) / 'documents.json').read_text())
    # All model selection uses train/validation. Original 19 held-out queries stay fixed.
    tasks = {}
    for split in ('train', 'validation', 'test'):
        if split == 'train':
            raw = [t for d in documents if d['split'] == split
                   for t in document_tasks(d, per_document=12)]
        else:
            raw = json.loads((Path(source_run) / f'{split}-tasks.json').read_text())
        tasks[split] = []
        scope = [d for d in documents if d['split'] == 'train' or
                 (split == 'validation' and d['split'] == 'validation') or split == 'test']
        gold_cache = {}
        for t in raw:
            q = deepcopy(t['query_graph'])
            for e in q['edges']:
                e['predicate'] = predicate_label(e['predicate'])
            text = template_question(q, t['language'])
            parsed = parse_template(text)
            key = json.dumps(parsed, sort_keys=True)
            if key not in gold_cache:
                gold_cache[key] = evidence_sets(parsed, scope)
            gold = gold_cache[key]
            if not gold:
                raise ValueError('Generated formal question has no execution result')
            tasks[split].append({k: t[k] for k in ('task_id', 'language', 'family', 'shape')} |
                                {'question': text, 'query_graph': parsed, 'gold_sets': gold})
    candidates = build_index(documents)
    code_provenance = provenance()
    code_provenance['inherited_navigation_feature_tag'] = code_provenance.get('features')
    code_provenance['features'] = 'e5-base-directed-reified-v1'
    code_provenance['source_checksums'] = {p.name: sha256(p.read_bytes()).hexdigest()
                                         for p in Path(__file__).parent.glob('*.py')}
    manifest = {'status': 'running', 'source_run': str(source_run), 'epochs': epochs,
        'seeds': list(seeds), 'provenance': code_provenance, 'candidate_count': len(candidates),
        'task_views': {s: len(ts) for s, ts in tasks.items()},
        'index': {'max_incident': 24, 'pairs_per_document': 1000, 'max_edges': 2},
        'corpus_sha256': sha256(json.dumps(documents, sort_keys=True).encode()).hexdigest(),
        'frozen_text_encoder': TextFeatures.model_name,
        'parser': 'Explicit formal grammar; unrestricted LLM parser evaluated separately',
        'budget': '8 unique output Statement; index scan/inference costs reported separately',
        'baseline': 'Original graph_core.expand/statements_for/score_path; depth1 paths40; '
                    'common snapshot, deterministic lexical linker, not live Neo4j fulltext.',
        'limits': ['Formal source-held-out queries; not expert scientific gold.',
                   'Test corpus includes all source documents, no correct document supplied.',
                   'Only one/two-edge candidate subgraphs; index bounds may remove solutions.',
                   'Pilot was previously inspected; no definitive independent scientific QA test.',
                   'Same output k does not equate preprocessing/read budgets.',
                   'Prior 19 test queries were inspected in the navigation experiment.']}
    save_json(out/'manifest.json', manifest)
    save_json(out/'candidates.json', candidates)
    for split in tasks:
        save_json(out/f'{split}-tasks.json', tasks[split])
    implementation = out/'implementation'; implementation.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        (implementation/path.name).write_bytes(path.read_bytes())
    text = TextFeatures(out/'text-features.pt')
    prepared = text.prepare([c['graph'] for c in candidates])
    qprepared = {s: text.prepare([t['query_graph'] for t in ts]) for s, ts in tasks.items()}
    corpus_ids = {s: [i for i, c in enumerate(candidates) if c['split'] == 'train' or
                      (s == 'validation' and c['split'] == 'validation') or s == 'test']
                  for s in tasks}
    text.ensure(['query: '+t['question'] for ts in tasks.values() for t in ts] +
                ['passage: '+graph_text(c['graph']) for c in candidates])
    dense = text.vector(['passage: '+graph_text(c['graph']) for c in candidates])
    results = []

    def record(method, seed, ts, scores, cs, seconds):
        rows = scored_rows(ts, scores, cs)
        save_json(out/f'{method}-{seed}-traces.json', rows)
        for language in ('en', 'ru'):
            selected = [r for r in rows if r['language'] == language]
            item = {'method': method, 'seed': seed, 'language': language,
                    'queries': len(selected), 'retrieval_seconds_total': seconds, **summary(selected)}
            results.append(item); print(json.dumps(item), flush=True)
        save_json(out/'results.json', results)

    started = time.monotonic()
    qtext = text.vector(['query: '+t['question'] for t in tasks['test']])
    record('text_e5', 0, tasks['test'], qtext @ dense.t(), candidates, time.monotonic()-started)
    baseline = ExpansionSession(documents)
    baseline_rows = []
    for task in tasks['test']:
        started = time.monotonic()
        evidence, cost = baseline.search(task['question'])
        found = {s['uid'] for s in evidence}; gold = [set(g) for g in task['gold_sets']]
        baseline_rows.append({'task_id': task['task_id'], 'family': task['family'],
            'language': task['language'], 'known_success_at_8': any(g <= found for g in gold),
            'known_evidence_recall': max(len(g & found)/len(g) for g in gold),
            'returned_uids': sorted(found), 'elapsed_seconds': time.monotonic()-started, **cost})
    save_json(out/'old_graph_core-traces.json', baseline_rows)
    for language in ('en', 'ru'):
        rr = [r for r in baseline_rows if r['language'] == language]
        results.append({'method': 'old_graph_core', 'seed': 0, 'language': language,
            **{k: mean(float(r[k]) for r in rr) for k in ('known_success_at_8', 'known_evidence_recall',
                                                       'edges_read', 'statements_read', 'elapsed_seconds')}})
    train_ids = corpus_ids['train']
    # Positives are exact formal graph matches, independent of candidate rank.
    positives, hard = [], []
    for task in tasks['train']:
        good = [i for i in train_ids if matches(task['query_graph'], candidates[i]['graph'])]
        positives.append(good)
        labels = {n['label'].casefold() for n in task['query_graph']['nodes'] if not n.get('variable')}
        same_anchor = [i for i in train_ids if i not in set(good) and labels & {
            n['label'].casefold() for n in candidates[i]['graph']['nodes']}]
        hard.append(same_anchor)
    eligible = [i for i, p in enumerate(positives) if p]
    manifest['train_queries_with_index_positive'] = len(eligible)
    manifest['train_queries_without_index_positive'] = len(positives)-len(eligible)
    for structure in (True, False):
        method = 'gat' if structure else 'no_structure'
        for seed in seeds:
            torch.manual_seed(seed); rng = random.Random(seed)
            model = GraphRetriever(structure=structure)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            best, history = -1, []
            started = time.monotonic()
            for epoch in range(epochs):
                model.train(); order = eligible.copy(); rng.shuffle(order); losses = []
                for start in range(0, len(order), 8):
                    ids = order[start:start+8]
                    selected = set()
                    for i in ids:
                        selected.add(rng.choice(positives[i]))
                        if hard[i]:
                            selected.update(rng.sample(hard[i], min(6, len(hard[i]))))
                        selected.update(rng.sample(train_ids, min(8, len(train_ids))))
                    selected = sorted(selected)
                    q = model([qprepared['train'][i] for i in ids], query=True)
                    c = model([prepared[j] for j in selected])
                    logits = q @ c.t() / 0.1
                    mask = torch.tensor([[j in positives[i] for j in selected] for i in ids])
                    loss = (torch.logsumexp(logits, 1) -
                            torch.logsumexp(logits.masked_fill(~mask, -torch.inf), 1)).mean()
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite contrastive loss')
                    optimizer.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                    optimizer.step(); losses.append(float(loss.detach()))
                val_ids = corpus_ids['validation']
                cv = model.encode([prepared[i] for i in val_ids])
                qv = model.encode(qprepared['validation'], query=True)
                rows = scored_rows(tasks['validation'], qv @ cv.t(), [candidates[i] for i in val_ids])
                score = summary(rows)['subgraph_hit_at_5']
                history.append({'epoch': epoch+1, 'loss': mean(losses), 'val_hit5': score})
                if score > best:
                    best = score
                    save(out/f'{method}-{seed}.pt', model, {'history': history.copy(),
                         'selected_epoch': epoch+1, 'seed': seed, 'manifest': manifest})
                print(f'{method} seed={seed} epoch={epoch+1} loss={mean(losses):.3f} valHit5={score:.3f}', flush=True)
            save_json(out/f'{method}-{seed}-training.json', history)
            model, _ = load(out/f'{method}-{seed}.pt')
            training_seconds = time.monotonic()-started
            started = time.monotonic()
            vectors = model.encode(prepared)
            save_json(out/f'{method}-{seed}-cost.json', {'training_with_validation_seconds': training_seconds,
                'index_encoding_seconds': time.monotonic()-started, 'candidate_count': len(candidates)})
            torch.save(vectors, out/f'{method}-{seed}-index.pt')
            started = time.monotonic()
            qvectors = model.encode(qprepared['test'], query=True)
            scores = qvectors @ vectors.t()
            record(method, seed, tasks['test'], scores, candidates, time.monotonic()-started)
    manifest['status'] = 'complete'
    save_json(out/'manifest.json', manifest)
    save_json(out/'results.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()
    run(args.source_run, args.out, epochs=args.epochs)
