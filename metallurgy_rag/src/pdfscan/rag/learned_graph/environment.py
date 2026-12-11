"""Deterministic, budgeted navigation. Gold data never enters this module."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time


def relation_id(source, predicate, target):
    return sha256(json.dumps([source, predicate, target], ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class Budget:
    expansions: int = 8
    edges: int = 2000
    statements: int = 300
    neighbours: int = 64
    per_relation: int = 8
    seconds: float = 30.0

    def __post_init__(self):
        if min(self.expansions, self.edges, self.statements, self.neighbours,
               self.per_relation) < 1 or self.seconds <= 0:
            raise ValueError('All budget limits must be positive')


class Snapshot:
    """Immutable by convention; indexed once, exposed through bounded reads."""

    def __init__(self, data):
        self.data = deepcopy(data)
        nodes = self.data['nodes']
        self.nodes = {n['id']: n for n in nodes}
        if len(nodes) != len(self.nodes):
            raise ValueError('Duplicate node IDs')
        self.relations = {}
        self.adjacency = {n: [] for n in self.nodes}
        statement_ids = set()
        for rel in self.data['relations']:
            if rel['source'] not in self.nodes or rel['target'] not in self.nodes:
                raise ValueError('Relation endpoint does not exist')
            key = relation_id(rel['source'], rel['predicate'], rel['target'])
            if key in self.relations:
                raise ValueError('Duplicate relation key')
            rel['id'] = key
            for st in rel.get('statements', []):
                if st['uid'] in statement_ids:
                    raise ValueError('Duplicate Statement UID')
                statement_ids.add(st['uid'])
            rel['statements'] = sorted(rel.get('statements', []), key=lambda s: s['uid'])
            self.relations[key] = rel
            self.adjacency[rel['source']].append(key)
            if rel['target'] != rel['source']:
                self.adjacency[rel['target']].append(key)
        for keys in self.adjacency.values():
            # Stable non-gold ranking, shared by every policy.
            keys.sort(key=lambda k: (-self.relations[k].get('count', 1), k))
        canonical = json.dumps(self.data, ensure_ascii=False, sort_keys=True).encode()
        self.checksum = sha256(canonical).hexdigest()

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))


class Environment:
    def __init__(self, snapshot: Snapshot, query_graph: dict, seeds, budget=None):
        self.snapshot = snapshot
        self.query = deepcopy(query_graph)
        self._validate_query()
        self.budget = budget or Budget()
        self.seeds = tuple(dict.fromkeys(seeds))
        if set(self.seeds) - set(snapshot.nodes):
            raise ValueError('Unknown seed node')
        self.opened = set(self.seeds)
        self.depths = {n: 0 for n in self.seeds}
        self.enumerated = set()
        self.visible = set()
        self.selected = []
        self.evidence = {}
        self.counters = dict(expansions=0, edges=0, statements=0, neighbour_reads=0,
                             evidence_reads=0, neighbour_truncations=0, statement_truncations=0)
        self.reason = None if self.seeds else 'no_seeds'
        self.started = time.monotonic()
        self.trace = []
        if self.reason is None:
            self._enumerate()
            if not self.actions():
                self.reason = 'frontier_empty'

    def _validate_query(self):
        ids = [n['id'] for n in self.query.get('nodes', [])]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError('Query needs unique node IDs')
        for edge in self.query.get('edges', []):
            if edge['from'] not in ids or edge['to'] not in ids:
                raise ValueError('Unknown query endpoint')
        # Reject accidental use of an annotation record instead of a query graph.
        if set(self.query) - {'nodes', 'edges', 'constraints'}:
            raise ValueError('Only nodes, edges and constraints belong in query_graph')

    def _enumerate(self):
        for node in sorted(self.opened - self.enumerated):
            remaining = self.budget.edges - self.counters['edges']
            if remaining <= 0:
                self.counters['neighbour_truncations'] += 1
                continue
            keys = self.snapshot.adjacency[node]
            count = min(len(keys), remaining, self.budget.neighbours)
            self.visible.update(keys[:count])
            self.counters['edges'] += count  # Re-reading from the other end costs too.
            self.counters['neighbour_reads'] += 1
            self.counters['neighbour_truncations'] += int(count < len(keys))
            self.enumerated.add(node)

    def actions(self):
        if self.reason:
            return []
        out = []
        for key in sorted(self.visible - set(self.selected)):
            rel = self.snapshot.relations[key]
            for node, target, direction in [(rel['source'], rel['target'], 'forward'),
                                            (rel['target'], rel['source'], 'reverse')]:
                if node in self.opened:
                    # One action per relation; choose shallowest open endpoint.
                    out.append({'id': key, 'source': rel['source'], 'target': rel['target'],
                                'predicate': rel['predicate'], 'count': rel.get('count', 1),
                                'traversal_from': node, 'traversal_to': target,
                                'direction': direction, 'depth': self.depths[node]})
            # If both ends are open, choose one deterministically (the edge is identical).
        unique = {}
        for action in sorted(out, key=lambda a: (a['depth'], a['direction'], a['id'])):
            unique.setdefault(action['id'], action)
        return sorted(unique.values(), key=lambda a: a['id'])

    def observation(self):
        """Only visible metadata and evidence ALREADY obtained, never future frames."""
        actions = self.actions()
        ids = self.opened | {a[k] for a in actions for k in ('source', 'target')}
        nodes = [{k: self.snapshot.nodes[n].get(k) for k in ('id', 'label', 'kind')}
                 | {'opened': n in self.opened, 'seed': n in self.seeds,
                    'depth': self.depths.get(n, self.budget.expansions + 1)}
                 for n in sorted(ids)]
        selected = [self.snapshot.relations[k] for k in self.selected]
        return {'query_graph': deepcopy(self.query), 'nodes': nodes, 'actions': actions,
                'selected_relations': [{k: r[k] for k in ('id', 'source', 'target', 'predicate')}
                                       for r in selected],
                'evidence': deepcopy(list(self.evidence.values())),
                'budget': asdict(self.budget), 'used': dict(self.counters), 'reason': self.reason}

    def step(self, action_id):
        if self.reason:
            raise ValueError('Episode has terminated')
        if time.monotonic() - self.started >= self.budget.seconds:
            self.reason = 'timeout'
            return
        if action_id == 'STOP':
            self.reason = 'policy_stop'
            self.trace.append({'action': 'STOP', 'used': dict(self.counters)})
            return
        available = {a['id']: a for a in self.actions()}
        if action_id not in available:
            raise ValueError('Action is not available')
        if self.counters['expansions'] >= self.budget.expansions:
            self.reason = 'budget_exhausted'
            return
        action = available[action_id]
        rel = self.snapshot.relations[action_id]
        remaining = self.budget.statements - self.counters['statements']
        if remaining <= 0:
            self.reason = 'budget_exhausted'
            return
        facts = rel['statements'][:min(remaining, self.budget.per_relation)]
        self.counters['evidence_reads'] += 1
        self.counters['statements'] += len(facts)
        self.counters['statement_truncations'] += int(len(facts) < len(rel['statements']))
        for fact in facts:
            self.evidence[fact['uid']] = deepcopy(fact)
        self.selected.append(action_id)
        self.counters['expansions'] += 1
        target = action['traversal_to']
        self.depths.setdefault(target, action['depth'] + 1)
        self.opened.add(target)
        self._enumerate()
        self.trace.append({'action': action_id, 'relation': deepcopy(action),
                           'obtained_statement_ids': [s['uid'] for s in facts],
                           'used': dict(self.counters)})
        if self.counters['expansions'] >= self.budget.expansions:
            self.reason = 'budget_exhausted'
        elif not self.actions():
            self.reason = 'frontier_empty'

    def result(self):
        return {'evidence': deepcopy(list(self.evidence.values())),
                'relations': list(self.selected), 'reason': self.reason,
                'used': dict(self.counters), 'trace': deepcopy(self.trace),
                'snapshot_checksum': self.snapshot.checksum,
                'elapsed_seconds': time.monotonic() - self.started}
