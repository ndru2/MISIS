"""Neo4j adapter: graph statements as ordinary retrieval candidates."""
from __future__ import annotations

import os
from hashlib import sha256

from pdfscan.rag import graph_core


def search(query: str, *, candidates=40, driver=None, depth=1, backend='heuristic',
           learned_config=None, subgraph_config=None, dual_gnn_config=None,
           query_subgraph_config=None) -> list[dict]:
    if backend == 'query_subgraph':
        if any(v is not None for v in (learned_config, subgraph_config, dual_gnn_config)):
            raise ValueError('query_subgraph does not accept other backend configs')
        from pdfscan.rag.query_subgraph.engine import search as paired_search
        # Candidate fusion is owned by retrieval, outside the graph encoder.
        config = ({k: v for k, v in query_subgraph_config.items() if k != 'fusion_policy'}
                  if isinstance(query_subgraph_config, dict) else query_subgraph_config)
        return paired_search(query, candidates=candidates, config=config)
    if query_subgraph_config is not None:
        raise ValueError('query_subgraph_config requires the query_subgraph backend')
    if backend == 'dual_gnn':
        if learned_config is not None or subgraph_config is not None:
            raise ValueError('dual_gnn does not accept navigation/subgraph config')
        from pdfscan.rag.dual_gnn.engine import search as dual_search
        return dual_search(query, candidates=candidates, config=dual_gnn_config)
    if dual_gnn_config is not None:
        raise ValueError('dual_gnn_config requires the dual_gnn backend')
    if backend == 'subgraph':
        if learned_config is not None:
            raise ValueError('learned_config is for the navigation backend')
        from pdfscan.rag.subgraph_search.engine import search as subgraph_search
        return subgraph_search(query, candidates=candidates, config=subgraph_config)
    if subgraph_config is not None:
        raise ValueError('subgraph_config requires the subgraph backend')
    if backend == 'learned':
        from pdfscan.rag.learned_graph.adapter import search as learned_search
        return learned_search(query, candidates=candidates, config=learned_config)
    if backend != 'heuristic':
        raise ValueError('Graph backend must be heuristic, learned, subgraph, dual_gnn or query_subgraph')
    if learned_config is not None:
        raise ValueError('learned_config requires the learned backend')
    owned = driver is None
    if owned:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            os.getenv('NEO4J_URI', 'bolt://localhost:7690'),
            auth=(os.getenv('NEO4J_USER', 'neo4j'),
                  os.getenv('NEO4J_PASSWORD', 'neo4jpass')),
            connection_timeout=10, max_transaction_retry_time=15)
    try:
        with driver.session(database=os.getenv('NEO4J_DATABASE', 'neo4j')) as session:
            paths, seeds, _ = graph_core.search(
                session, query, depth=depth, paths_limit=candidates, use_vector=False)
            hits = {}
            for path in paths:
                for fact in path['facts']:
                    text = '\n'.join(filter(None, [graph_core.fact_line(fact),
                                       fact.get('sentence'), fact.get('table_text')]))
                    uid = str(fact.get('uid') or sha256(text.encode()).hexdigest())
                    key = 'kg:' + uid
                    if key in hits:
                        continue
                    page = fact.get('page')
                    hits[key] = {
                        'unit_id': key, 'unit_type': 'graph_statement',
                        'text': text, 'doc_id': fact.get('doc_id'),
                        'pages': [int(page)] if str(page).isdigit() else [],
                        'score': path['score'],
                        'graph': {'path': graph_core.path_line(path),
                                  'nodes': path['nodes'], 'relations': path['rels'],
                                  'sentence_uid': fact.get('sentence_uid'),
                                  'document_title': fact.get('doc_title'),
                                  'formulas': fact.get('formulas') or [],
                                  'seed_ids': [seed['id'] for seed in seeds]},
                    }
            return sorted(hits.values(), key=lambda hit: -hit['score'])[:candidates]
    finally:
        if owned:
            driver.close()
