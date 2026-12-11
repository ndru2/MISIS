"""Explicit offline-snapshot backend for the existing graph retrieval channel."""
from __future__ import annotations

from dataclasses import asdict
from .environment import Budget, Environment, Snapshot
from .policy import rollout
from .train import load_checkpoint


def search(query, *, candidates=40, config):
    """Config must provide a query graph and snapshot; no hidden query translator.

    Snapshot preparation is offline and is NOT included in rollout read counters.
    Production live-query expansion is intentionally not claimed by this adapter.
    """
    required = {'checkpoint', 'snapshot', 'query_graph', 'seeds'}
    if not isinstance(config, dict) or required - set(config):
        raise ValueError('learned_config needs checkpoint, snapshot, query_graph and seeds')
    allowed = required | {'budget', 'stop_threshold'}
    if set(config) - allowed:
        raise ValueError('Unknown learned_config fields; never pass gold annotations')
    budget = Budget(**config.get('budget', {}))
    snapshot = Snapshot.load(config['snapshot'])
    policy, metadata = load_checkpoint(config['checkpoint'])
    threshold = config.get('stop_threshold', metadata.get('stop_threshold', 0.5))
    if not 0 <= threshold <= 1:
        raise ValueError('STOP threshold must be in [0, 1]')
    env = Environment(snapshot, config['query_graph'], config['seeds'], budget)
    result = rollout(env, policy, threshold)
    rels = [snapshot.relations[k] for k in result['relations']]
    ids = {r[k] for r in rels for k in ('source', 'target')}
    nodes = [snapshot.nodes[n] for n in sorted(ids)]
    path = '; '.join(f'{snapshot.nodes[r["source"]]["label"]} --{r["predicate"]}--> '
                     f'{snapshot.nodes[r["target"]]["label"]}' for r in rels)
    hits = []
    for rank, fact in enumerate(result['evidence'][:candidates], 1):
        page = fact.get('page')
        hits.append({'unit_id': 'kg:' + fact['uid'], 'unit_type': 'graph_statement',
                     'text': fact.get('text') or fact.get('sentence') or '',
                     'doc_id': fact.get('doc_id'),
                     'pages': [int(page)] if str(page).isdigit() else [],
                     'score': 1.0 / rank,
                     'graph': {'backend': 'learned', 'execution_mode': 'offline_snapshot',
                               'checkpoint': str(config['checkpoint']),
                               'snapshot_checksum': snapshot.checksum,
                               'path': path, 'nodes': nodes,
                               'relations': [{k: r[k] for k in ('source', 'target', 'predicate')}
                                             for r in rels],
                               'sentence_uid': fact.get('sentence_uid'),
                               'document_title': fact.get('document_title'),
                               'seed_ids': list(config['seeds']), 'budget': asdict(budget),
                               'stop_reason': result['reason'], 'reads': result['used']}})
    return hits
