"""Document-disjoint local Neo4j slices and exact formal navigation tasks."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import re

from pdfscan.rag import graph_core
from .data import save_json
from .environment import relation_id
from .public_data import make_tasks

# A schema glossary for template query graphs, not context-sensitive translation.
GLOSSARY = [
    ('use', 'использовать'), ('produce', 'производить'), ('contain', 'содержать'),
    ('include', 'включать'), ('form', 'образовывать'), ('increase', 'увеличивать'),
    ('show', 'показывать'), ('determine', 'определять'), ('provide', 'обеспечивать'),
    ('obtain', 'получать'), ('recover', 'извлекать'), ('remove', 'удалять'),
    ('consist', 'состоять'), ('require', 'требовать'), ('improve', 'улучшать'),
    ('cause', 'вызывать'), ('affect', 'влиять'), ('generate', 'генерировать'),
    ('achieve', 'достигать'), ('add', 'добавлять'), ('separate', 'разделять'),
    ('decrease', 'уменьшать'), ('calculate', 'рассчитывать'), ('study', 'изучать'),
    ('develop', 'разрабатывать'), ('represent', 'представлять'),
    ('investigate', 'исследовать'), ('allow', 'позволять'), ('analyze', 'анализировать'),
    ('measure', 'измерять'), ('perform', 'выполнять'), ('react', 'реагировать'),
    ('control', 'контролировать'), ('depend', 'зависеть'), ('comprise', 'составлять'),
]
PREDICATES = {p: pair for pair in GLOSSARY for p in pair}


def predicate_surface(predicate, language):
    if predicate not in PREDICATES:
        raise ValueError('Predicate outside the declared glossary')
    label = PREDICATES[predicate][language == 'ru']
    return f'relation: {label}' if language == 'en' else f'связь: {label}'


def family_id(doc_id):
    stem = doc_id.split('__')[-1].casefold()
    stem = re.sub(r'_[a-f0-9]{8}$', '', stem)
    stem = re.sub(r'\s*\(\d+\)$', '', stem)
    return re.sub(r'\s+', ' ', stem).strip()


def sentence_hash(text):
    normalized = re.sub(r'\W+', ' ', (text or '').casefold()).strip()
    return sha256(normalized.encode()).hexdigest()


def select_documents(documents, excluded_families, counts=(24, 8, 10), seed=73):
    groups = defaultdict(list)
    for doc in documents:
        family = family_id(doc['doc_id'])
        if len(family) >= 6 and family not in excluded_families and doc['statements'] >= 250:
            groups[family].append(doc)
    families = sorted(groups)
    random.Random(seed).shuffle(families)
    if len(families) < sum(counts):
        raise ValueError('Not enough independent document families')
    selected = []
    splits = ['train'] * counts[0] + ['validation'] * counts[1] + ['test'] * counts[2]
    for family, split in zip(families, splits):
        # Keep one representative per family, never distribute copies across splits.
        doc = sorted(groups[family], key=lambda d: (-d['statements'], d['doc_id']))[0]
        selected.append(doc | {'family': family, 'split': split})
    return selected


UIDS = '''
MATCH (st:Statement)-[:SAID_IN]->(s:Sentence)
WHERE s.doc_id=$doc AND ($predicates IS NULL OR st.predicate IN $predicates)
RETURN st.uid AS uid
'''
FACTS = '''
MATCH (st:Statement) WHERE st.uid IN $uids
MATCH (st)-[:SAID_IN]->(s:Sentence)
MATCH (st)-[:SUBJECT]->(a:Term)
MATCH (st)-[:OBJECT]->(b:Term)
MATCH (a)-[r:REL]->(b) WHERE r.predicate=st.predicate AND a.id<>b.id
RETURN st.uid AS uid, st.predicate AS predicate,
       st.subject_frame AS subject_frame, st.object_frame AS object_frame,
       st.predicate_frame AS predicate_frame,
       st.subject_text AS subject_text, st.object_text AS object_text,
       s.uid AS sentence_uid, s.text AS sentence, s.doc_id AS doc_id, s.page AS page,
       a{.id,.label,.kind} AS source_node, b{.id,.label,.kind} AS target_node
ORDER BY uid
'''


def export_documents(session, documents, out_dir, *, sample_per_doc=600,
                     predicates=tuple(PREDICATES)):
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new export directory')
    out.mkdir(parents=True)
    for i, doc in enumerate(documents):
        uids = [r['uid'] for r in session.run(UIDS, doc=doc['doc_id'],
                                            predicates=sorted(predicates) if predicates is not None else None)]
        uids = sorted(set(uids), key=lambda u: sha256(u.encode()).hexdigest())[:sample_per_doc]
        nodes, relations = {}, {}
        for record in session.run(FACTS, uids=uids):
            fact = dict(record)
            a, b = fact.pop('source_node'), fact.pop('target_node')
            nodes[a['id']] = a; nodes[b['id']] = b
            key = relation_id(a['id'], fact['predicate'], b['id'])
            rel = relations.setdefault(key, {'source': a['id'], 'target': b['id'],
                                             'predicate': fact['predicate'], 'statements': []})
            if fact['uid'] in {s['uid'] for s in rel['statements']}:
                continue
            fact['frames'] = {role: graph_core.render_slot(fact.get(role + '_frame'))
                              for role in ('subject', 'predicate', 'object')}
            fact['text'] = '\n'.join(filter(None, [graph_core.fact_line(fact), fact['sentence']]))
            rel['statements'].append(fact)
        for rel in relations.values():
            rel['count'] = len(rel['statements'])  # No whole-corpus/test frequency features.
        graph = {'nodes': list(nodes.values()), 'relations': list(relations.values())}
        key = sha256(doc['doc_id'].encode()).hexdigest()[:12]
        save_json(out / f'{key}.json', doc | {'graph': graph, 'sample_per_doc': sample_per_doc})
        doc['file'] = f'{key}.json'
        print(f'Export {i+1}/{len(documents)} {doc["split"]}: '
              f'{len(relations)} relations, {len(uids)} sampled statements', flush=True)
    save_json(out / 'index.json', documents)


def clean_splits(documents):
    """Drop exact cross-split relation keys and duplicate sentence text before queries."""
    relation_splits, text_splits = defaultdict(set), defaultdict(set)
    for doc in documents:
        for r in doc['graph']['relations']:
            relation_splits[relation_id(r['source'], r['predicate'], r['target'])].add(doc['split'])
            for st in r['statements']:
                text_splits[sentence_hash(st['sentence'])].add(doc['split'])
    repeated_relations = {k for k, splits in relation_splits.items() if len(splits) > 1}
    repeated_texts = {k for k, splits in text_splits.items() if len(splits) > 1}
    cleaned = []
    for original in documents:
        doc = deepcopy(original)
        kept = []
        for r in doc['graph']['relations']:
            if relation_id(r['source'], r['predicate'], r['target']) in repeated_relations:
                continue
            r['statements'] = [s for s in r['statements']
                               if sentence_hash(s['sentence']) not in repeated_texts]
            if r['statements']:
                r['count'] = len(r['statements']); kept.append(r)
        ids = {r[k] for r in kept for k in ('source', 'target')}
        doc['graph'] = {'nodes': [n for n in doc['graph']['nodes'] if n['id'] in ids],
                        'relations': kept}
        cleaned.append(doc)
    return cleaned, {'cross_split_relation_keys_removed': len(repeated_relations),
                     'cross_split_sentence_hashes_removed': len(repeated_texts)}


def document_tasks(doc, *, per_document=3, per_root=12):
    """A source-scoped small graph is declared input, not an inferred correct source."""
    nodes = {n['id']: n for n in doc['graph']['nodes']}
    outgoing = defaultdict(list)
    for r in doc['graph']['relations']:
        outgoing[r['source']].append(r)
    eligible = [n for n, rels in outgoing.items()
                if len(rels) >= 4 and len({r['predicate'] for r in rels}) >= 2]
    eligible.sort(key=lambda n: sha256((doc['doc_id'] + n).encode()).hexdigest())
    selected_roots = eligible[:max(per_document, 12)]
    # Same limit for all policies; also avoids huge hubs dominating runtime.
    relations = [r for root in selected_roots for r in sorted(
        outgoing[root], key=lambda r: (-r['count'], relation_id(r['source'], r['predicate'], r['target'])))[:per_root]]
    ids = {r[k] for r in relations for k in ('source', 'target')}
    graph = {'nodes': [nodes[n] for n in sorted(ids)], 'relations': relations}
    tasks = make_tasks(graph, selected_roots, split=doc['split'], predicate_surface=predicate_surface,
                       origin='local_neo4j_formal_query_execution',
                       task_prefix='own-' + sha256(doc['doc_id'].encode()).hexdigest()[:8])
    # Prefer real examples of all three shapes, not a length label on single-edge tasks.
    chosen_ids = []
    for shape in ('single', 'chain', 'branch'):
        candidate = next((t['task_id'] for t in tasks if t['shape'] == shape
                          and t['task_id'] not in chosen_ids), None)
        if candidate:
            chosen_ids.append(candidate)
    for task in tasks:
        if len(chosen_ids) >= per_document:
            break
        if task['task_id'] not in chosen_ids:
            chosen_ids.append(task['task_id'])
    output = []
    for task in tasks:
        if task['task_id'] in chosen_ids[:per_document]:
            task.update(doc_id=doc['doc_id'], family=doc['family'], group=doc['family'])
            task['question'] = task['question'].replace('association', 'stored relation')
            output.append(task)
    return output


def main():
    import argparse
    from dotenv import dotenv_values
    from neo4j import GraphDatabase

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--uri', default='bolt://localhost:7690')
    parser.add_argument('--annotations', default='datasets/graph_annotation/pilot_v1/annotations.jsonl')
    args = parser.parse_args()
    pilot = [json.loads(s) for s in Path(args.annotations).read_text().splitlines() if s.strip()]
    excluded = {family_id(e['document_id']) for t in pilot for e in t['evidence']}
    cfg = dotenv_values('.env')
    with GraphDatabase.driver(args.uri, auth=(cfg.get('NEO4J_USER') or 'neo4j',
                              cfg.get('NEO4J_PASSWORD') or 'neo4jpass')) as driver:
        with driver.session(database=cfg.get('NEO4J_DATABASE') or 'neo4j',
                            default_access_mode='READ') as session:
            documents = [dict(r) for r in session.run('''
                MATCH (st:Statement)-[:SAID_IN]->(s:Sentence)
                RETURN s.doc_id AS doc_id, count(st) AS statements ORDER BY doc_id''')]
            selected = select_documents(documents, excluded)
            export_documents(session, selected, args.out)
    save_json(Path(args.out) / 'selection.json', {
        'seed': 73, 'counts': [24, 8, 10], 'excluded_families': sorted(excluded),
        'sample_per_doc': 600})


if __name__ == '__main__':
    main()
