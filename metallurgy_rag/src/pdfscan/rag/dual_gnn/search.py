"""Separate broad entity/edge matches, source evidence and transparent rank fusion."""
from __future__ import annotations

from collections import defaultdict

import torch


def index_entries(documents):
    nodes, edges = [], []
    for d in documents:
        offset = len(nodes)
        positions = {n['id']: offset+i for i,n in enumerate(d['graph']['nodes'])}
        nodes.extend({'doc_id': d['doc_id'], 'source_id': n['id'], 'label': n['label']}
                     for n in d['graph']['nodes'])
        for r in d['graph']['relations']:
            edges.append({'doc_id': d['doc_id'], 'source': positions[r['source']],
                'target': positions[r['target']], 'predicate': r['predicate'],
                'statements': sorted(r['statements'], key=lambda s:s['uid'])[:8],
                'statements_total': len(r['statements'])})
    return nodes, edges


@torch.no_grad()
def encode_index(models, prepared):
    for m in models.values():
        m.eval()
    return {k: torch.cat([models[k](p[k])[:p[k+'_count']] for p in prepared])
            for k in ('node','edge')}


def feature_index(prepared):
    from torch.nn import functional as F
    return {k: F.normalize(torch.cat([p[k][0][:p[k+'_count'],:-4]
                                      for p in prepared]), dim=-1) for k in ('node','edge')}


def fact_ranking(ranked_edges, edges, limit, *, with_cost=False):
    """One source fact per edge before secondary realizations; no gold ordering."""
    found = {};seen_edges=set();records_read=0;accesses=0
    def result():
        facts=list(found.values())
        cost={'unique_relations_read':len(seen_edges),'relation_accesses':accesses,
              'statement_records_read':records_read}
        return (facts,cost) if with_cost else facts
    for slot in range(8):
        for rank, i in enumerate(ranked_edges):
            seen_edges.add(i);accesses+=1
            group = edges[i]['statements']
            if slot < len(group):
                records_read+=1
                fact = group[slot]
                found.setdefault(fact['uid'], {'statement': fact, 'edge_index': i,
                                              'edge_rank': rank+1})
                if len(found) >= limit:
                    return result()
    return result()


def retrieve(query_graph, query_data, vectors, nodes, edges, models=None,
             *, pool=128, node_limit=64, edge_limit=256):
    from torch.nn import functional as F
    if models is not None:
        for m in models.values():
            m.eval()
        with torch.no_grad():
            q = {k: models[k](query_data[k])[:query_data[k+'_count']] for k in models}
    else:
        q = {k: F.normalize(query_data[k][0][:query_data[k+'_count'],:-4],dim=-1)
             for k in ('node','edge')}
    known = [i for i,n in enumerate(query_graph['nodes']) if not n.get('variable')]
    ns = (q['node'][known] @ vectors['node'].t()).max(0).values if known else torch.full((len(nodes),),-1.)
    es = (q['edge'] @ vectors['edge'].t()).max(0).values
    node_order = torch.argsort(ns, descending=True, stable=True)[:node_limit].tolist() if known else []
    chosen = set(node_order)
    # Node channel uses only entity matches; no edge-GNN scores enter it.
    incident = [i for i,e in enumerate(edges) if e['source'] in chosen or e['target'] in chosen]
    incident.sort(key=lambda i: (-max(float(ns[edges[i]['source']]),float(ns[edges[i]['target']])),i))
    edge_order = torch.argsort(es, descending=True, stable=True)[:edge_limit].tolist()
    node_facts,node_cost = fact_ranking(incident[:edge_limit], edges, pool, with_cost=True)
    edge_facts,edge_cost = fact_ranking(edge_order, edges, pool, with_cost=True)
    fused, provenance = {}, defaultdict(list)
    for channel, facts in (('node',node_facts),('edge',edge_facts)):
        for rank,item in enumerate(facts,1):
            uid = item['statement']['uid']
            entry = fused.setdefault(uid, dict(item, score=0.))
            entry['score'] += 1/(60+rank); provenance[uid].append(channel)
    combined = sorted(fused.values(), key=lambda v:-v['score'])[:pool]
    for entry in combined:
        entry['channels'] = provenance[entry['statement']['uid']]
    return {'node_matches': [dict(nodes[i],score=float(ns[i])) for i in node_order],
            'edge_matches': [dict(edge_index=i, doc_id=edges[i]['doc_id'],
                source=nodes[edges[i]['source']]['label'], predicate=edges[i]['predicate'],
                target=nodes[edges[i]['target']]['label'],score=float(es[i])) for i in edge_order],
            'node_evidence': node_facts, 'edge_evidence': edge_facts, 'combined_evidence': combined,
            'constraints_status': 'unverified' if query_graph['constraints'] else 'none_declared',
            'scientific_sufficiency_verified': False,
            'cost': {'node_vectors_scored': len(nodes), 'edge_vectors_scored': len(edges),
                     'node_incident_relations_enumerated': len(incident),
                     'edge_records_scanned_for_node_expansion':len(edges),
                     'node_relations_materialized': node_cost['unique_relations_read'],
                     'edge_relations_materialized': edge_cost['unique_relations_read'],
                     'node_statement_records_read':node_cost['statement_records_read'],
                     'edge_statement_records_read':edge_cost['statement_records_read'],
                     'evidence_pool_limit_per_channel': pool}}


def metrics(task, result, pool=128):
    gold = [set(g) for g in task['gold_sets']]
    row = {k: task[k] for k in ('task_id','language','family')}
    for channel in ('node','edge','combined'):
        uids = [item['statement']['uid'] for item in result.get(channel+'_evidence',[])]
        for k in (8,pool):
            found = set(uids[:k])
            row[f'{channel}_success_at_{k}'] = any(g <= found for g in gold)
            row[f'{channel}_recall_at_{k}'] = max((len(g&found)/len(g) for g in gold),default=0.)
        row[channel+'_returned_uids'] = uids
    union = {x['statement']['uid'] for channel in ('node','edge')
             for x in result.get(channel+'_evidence',[])}
    row['union_success_at_256'] = any(g <= union for g in gold)
    row['cost'] = result.get('cost',{})
    return row
