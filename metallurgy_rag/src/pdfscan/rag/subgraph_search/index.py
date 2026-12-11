"""Gold-independent index of directed one/two-edge source-scoped subgraphs."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json

from pdfscan.rag.learned_graph.environment import relation_id
from .query import predicate_label


def candidate_graph(document, relations):
    lookup = {n['id']: n for n in document['graph']['nodes']}
    ids = sorted({r[k] for r in relations for k in ('source', 'target')})
    local = {n: f'n{i}' for i, n in enumerate(ids)}
    nodes = [{'id': local[n], 'label': lookup[n].get('label') or n,
              'variable': False} for n in ids]
    edges = [{'from': local[r['source']], 'predicate': predicate_label(r['predicate']),
              'to': local[r['target']]} for r in relations]
    groups = [sorted(r['statements'], key=lambda s: s['uid'])[:8] for r in relations]
    statements = {group[i]['uid']: group[i] for i in range(8) for group in groups if i < len(group)}
    keys = sorted(relation_id(r['source'], r['predicate'], r['target']) for r in relations)
    key = sha256((document['doc_id'] + '|' + '|'.join(keys)).encode()).hexdigest()[:24]
    return {'id': key, 'doc_id': document['doc_id'], 'split': document['split'],
            'graph': {'nodes': nodes, 'edges': edges, 'constraints': []},
            'relation_ids': keys, 'statements': list(statements.values())}


def build_index(documents, *, max_incident=24, pairs_per_document=1000):
    """All single RELs and a deterministic bounded set of connected pairs, no queries."""
    candidates = []
    for document in documents:
        relations = sorted(document['graph']['relations'],
                           key=lambda r: relation_id(r['source'], r['predicate'], r['target']))
        candidates.extend(candidate_graph(document, [r]) for r in relations)
        incident = defaultdict(list)
        for i, r in enumerate(relations):
            for n in {r['source'], r['target']}:
                incident[n].append(i)
        pairs = set()
        for items in incident.values():
            pairs.update(combinations(items[:max_incident], 2))
        pairs = sorted(pairs, key=lambda pair: sha256(
            (document['doc_id'] + '|' + '|'.join(str(i) for i in pair)).encode()).hexdigest())
        candidates.extend(candidate_graph(document, [relations[a], relations[b]])
                          for a, b in pairs[:pairs_per_document])
    return sorted(candidates, key=lambda c: c['id'])


def graph_text(graph):
    nodes = {n['id']: n for n in graph['nodes']}
    return '; '.join(f'{nodes[e["from"]]["label"]} {predicate_label(e["predicate"])} '
                     f'{nodes[e["to"]]["label"]}' for e in graph['edges'])


def graph_input(graph):
    """Remove storage/gold addresses before encoding; retain attributes and direction."""
    nodes = [{'id': n['id'], 'label': n['label'], 'variable': bool(n.get('variable'))}
             for n in graph['nodes']]
    edges = [{'from': e['from'], 'predicate': predicate_label(e['predicate']), 'to': e['to'],
              'predicate_variable': bool(e.get('predicate_variable'))} for e in graph['edges']]
    return {'nodes': nodes, 'edges': edges, 'constraints': graph.get('constraints', [])}


def tensor_spec(graph):
    """Reify relations so subject/object incidence is visible to message passing."""
    graph = graph_input(graph)
    idx = {n['id']: i for i, n in enumerate(graph['nodes'])}
    texts, flags, links, kinds = [], [], [], []
    for n in graph['nodes']:
        texts.append('' if n['variable'] else n['label'])
        flags.append([1., 0., float(n['variable']), 0.])
    for e in graph['edges']:
        i = len(texts)
        texts.append(e['predicate'])
        flags.append([0., 1., float(e['predicate_variable']), 0.])
        for a, b, kind in [(idx[e['from']], i, 0), (i, idx[e['to']], 1),
                            (i, idx[e['from']], 2), (idx[e['to']], i, 3)]:
            links.append([a, b]); kinds.append(kind)
    for constraint in graph['constraints']:
        i = len(texts)
        texts.append(json.dumps(constraint, ensure_ascii=False, sort_keys=True))
        flags.append([0., 0., 0., 1.])
        # Constraints are retained; encoding is not a semantic verifier.
        for j in range(i):
            links.extend([[i, j], [j, i]]); kinds.extend([4, 4])
    for i in range(len(texts)):
        links.append([i, i]); kinds.append(5)
    return {'texts': texts, 'flags': flags, 'links': links, 'kinds': kinds}
