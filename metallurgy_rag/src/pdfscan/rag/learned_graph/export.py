"""Read bounded, lexical-seed neighbourhoods from Neo4j; never inject gold edges."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from pdfscan.rag import graph_core
from .data import save_json
from .environment import Snapshot, relation_id

NEIGHBOURS = '''
MATCH (s:Term {id: $seed})-[r:REL]-(t:Term)
RETURN startNode(r).id AS source, endNode(r).id AS target,
       r.predicate AS predicate, r.count AS count,
       s{.id,.label,.kind} AS s, t{.id,.label,.kind} AS t
ORDER BY r.count DESC, source, predicate, target
LIMIT $limit
'''

STATEMENTS = '''
MATCH (st:Statement {predicate: $predicate})-[:SUBJECT]->(:Term {id: $source})
MATCH (st)-[:OBJECT]->(:Term {id: $target})
WITH st ORDER BY st.uid LIMIT $limit
MATCH (st)-[:SAID_IN]->(s:Sentence)
OPTIONAL MATCH (s)-[:FROM]->(d:Document)
RETURN st.uid AS uid, st.subject_frame AS subject_frame,
       st.predicate_frame AS predicate_frame, st.object_frame AS object_frame,
       st.subject_text AS subject_text, st.object_text AS object_text,
       st.predicate AS predicate, s.text AS sentence, s.uid AS sentence_uid,
       s.doc_id AS doc_id, s.page AS page, d.title AS document_title
ORDER BY uid
'''


def export_neighbourhood(session, question, *, hops=2, per_node=24, max_edges=384,
                         max_expanded_nodes=32, per_relation=8):
    if min(hops, per_node, max_edges, max_expanded_nodes, per_relation) < 1:
        raise ValueError('Export limits must be positive')
    seeds, forms = graph_core.find_seeds(session, question)
    nodes = {s['id']: {k: s.get(k) for k in ('id', 'label', 'kind')} for s in seeds}
    seed_ids = list(nodes)
    relations, expanded = {}, set()
    frontier = set(nodes)
    reads = 0
    for _ in range(hops):
        next_frontier = set()
        for node in sorted(frontier - expanded):
            if len(expanded) >= max_expanded_nodes or len(relations) >= max_edges:
                break
            expanded.add(node)
            for record in session.run(NEIGHBOURS, seed=node, limit=per_node):
                reads += 1
                row = dict(record)
                for n in (row.pop('s'), row.pop('t')):
                    nodes[n['id']] = n
                    next_frontier.add(n['id'])
                key = relation_id(row['source'], row['predicate'], row['target'])
                relations.setdefault(key, row)
                if len(relations) >= max_edges:
                    break
        frontier = next_frontier
    statement_reads = 0
    for rel in relations.values():
        facts = []
        for row in session.run(STATEMENTS, source=rel['source'], target=rel['target'],
                               predicate=rel['predicate'], limit=per_relation):
            fact = dict(row)
            frames = {slot: graph_core.render_slot(fact.get(slot + '_frame'))
                      for slot in ('subject', 'predicate', 'object')}
            fact['frames'] = frames
            fact['text'] = '\n'.join(filter(None, [graph_core.fact_line(fact), fact.get('sentence')]))
            facts.append(fact)
        rel['statements'] = facts
        statement_reads += len(facts)
    return {'nodes': list(nodes.values()), 'relations': list(relations.values()),
            'export': {'question': question, 'seed_ids': seed_ids, 'forms': forms,
                       'hops': hops, 'per_node': per_node, 'max_edges': max_edges,
                       'max_expanded_nodes': max_expanded_nodes, 'per_relation': per_relation,
                       'edges_read': reads, 'statements_read': statement_reads,
                       'expanded_nodes': len(expanded),
                       'warning': 'Bounded lexical neighbourhood; not an exhaustive graph export.'}}


def export_pilot(session, annotations_path, out_dir):
    out = Path(out_dir)
    if out.exists():
        raise ValueError('Use a new directory')
    out.mkdir(parents=True)
    cases = [json.loads(line) for line in Path(annotations_path).read_text().splitlines()]
    index = []
    for case in cases:
        graph = export_neighbourhood(session, case['question'])
        snapshot = Snapshot(graph)
        save_json(out / f'{case["id"]}-graph.json', graph)
        known = {s['statement_uid'] for s in case['candidate_statements']}
        available = {s['uid'] for r in graph['relations'] for s in r['statements']}
        index.append({'task_id': case['id'], 'question': case['question'],
                      'query_graph': case['query_graph_draft'],
                      'seeds': graph['export']['seed_ids'],
                      'snapshot': f'{case["id"]}-graph.json', 'snapshot_checksum': snapshot.checksum,
                      'gold': {'evidence_sets': [sorted(known)]},
                      'known_gold_export_coverage': len(known & available) / len(known),
                      'training_eligible': False, 'split': 'pilot_diagnostic',
                      'query_status': 'provisionally_accepted_manual_draft',
                      'assessment': case['assessment_draft']})
        print(case['id'], 'seeds', len(index[-1]['seeds']), 'edges', len(graph['relations']),
              'known evidence coverage', index[-1]['known_gold_export_coverage'], flush=True)
    save_json(out / 'index.json', index)
    save_json(out / 'manifest.json', {
        'source': 'local Neo4j READ session', 'database_reloaded': False,
        'annotations_checksum': sha256(Path(annotations_path).read_bytes()).hexdigest(),
        'gold_injection': False, 'cases': len(index),
        'interpretation': 'Pilot diagnostic only; no independent domain test or action training labels.'})
    return index
