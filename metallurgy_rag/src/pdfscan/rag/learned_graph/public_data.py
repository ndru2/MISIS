"""Metal-related MatKG slice and exact formal-query tasks with paired EN/RU surfaces.

Labels certify query execution on a bounded statistical association graph, NOT
scientific validity. Questions and Russian translations are authored templates,
not a pre-existing Russian gold QA dataset or a general question parser.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import csv
from hashlib import sha256
import random
import re

from .environment import Environment, Snapshot, relation_id

METAL = re.compile(r'\b(?:steel|alloys?|iron|copper|cobalt|nickel|alumin(?:i)?um|'
                   r'titanium|magnesium|zinc|brass|bronze)\b', re.I)
CHEMICALS = {'Fe', 'Cu', 'Co', 'Ni', 'Al', 'Ti', 'Mg', 'Zn'}
TYPES = {
    'CHM': ('material', 'вещество'), 'PRO': ('property', 'свойство'),
    'CMT': ('characterization method', 'метод исследования'),
    'DSC': ('descriptor', 'описатель'), 'SMT': ('synthesis method', 'метод синтеза'),
    'APL': ('application', 'применение'), 'SPL': ('symmetry label', 'метка симметрии'),
}


def surface(predicate, language):
    left, right = predicate.split('-')
    i = 0 if language == 'en' else 1
    a, b = TYPES[left][i], TYPES[right][i]
    return f'{a} associated with {b}' if i == 0 else f'ассоциация: {a} — {b}'


def read_slice(csv_path, *, roots_needed=102, per_root=12, seed=42):
    candidates = defaultdict(list)
    scanned = 0
    with open(csv_path, newline='', encoding='utf-8') as handle:
        for line, row in enumerate(csv.DictReader(handle), 2):
            scanned += 1
            subject, target = row['Subject'], row['Object']
            if not (subject in CHEMICALS or METAL.search(subject)):
                continue
            parts = row['Rel'].split('-')
            if (len(subject) > 70 or '%' in subject or subject == target
                    or len(parts) != 2 or any(p not in TYPES for p in parts)):
                continue
            key = relation_id(subject, row['Rel'], target)
            candidates[subject].append({
                'source': subject, 'target': target, 'predicate': row['Rel'],
                'count': int(row['Count']), 'id': key,
                'statements': [{'uid': f'matkg-v1.3-row-{line}',
                                'text': f'MatKG statistical association: {subject} '
                                        f'--{row["Rel"]}--> {target}; count={row["Count"]}.',
                                'doc_id': 'MatKG-1.3-SUBRELOBJ', 'page': None,
                                'sentence_uid': f'matkg-row-{line}'}]})
    filtered = {}
    for root, rels in candidates.items():
        unique = {r['id']: r for r in rels}
        ordered = sorted(unique.values(), key=lambda r: (-r['count'], r['id']))[:per_root]
        if len(ordered) >= 6 and len({r['predicate'] for r in ordered}) >= 2:
            filtered[root] = ordered
    aliases = dict(zip(('Fe', 'Cu', 'Co', 'Ni', 'Al', 'Ti', 'Mg', 'Zn'),
                       ('iron', 'copper', 'cobalt', 'nickel', 'aluminium', 'titanium',
                        'magnesium', 'zinc')))
    grouped = {}
    for root in sorted(filtered):
        group = aliases.get(root, root.casefold()).replace('aluminum', 'aluminium')
        grouped.setdefault(group, root)
    roots = sorted(grouped.values())
    random.Random(seed).shuffle(roots)
    if len(roots) < roots_needed:
        raise ValueError(f'Need {roots_needed} eligible roots, found {len(roots)}')
    roots = roots[:roots_needed]
    return roots, filtered, {'csv_rows_scanned': scanned, 'eligible_roots': len(filtered),
                             'selected_roots': len(roots), 'per_root': per_root,
                             'selection_seed': seed,
                             'selection': 'Metal-related subject regex, >=6 retained edges and >=2 types'}


def split_graph(roots, all_roots, lookup):
    """No edge incident to a held-out material root is visible during training."""
    allowed = set(roots)
    forbidden = set(all_roots) - allowed
    relations = [deepcopy(r) for root in roots for r in lookup[root]
                 if r['target'] not in forbidden]
    unique = {r['id']: r for r in relations}
    ids = {r[k] for r in unique.values() for k in ('source', 'target')}
    return {'nodes': [{'id': n, 'label': n, 'kind': 'term'} for n in sorted(ids)],
            'relations': list(unique.values())}


def make_tasks(graph, roots, *, split, seed=42, predicate_surface=None,
               origin='matkg_formal_query_execution', task_prefix='matkg'):
    snapshot = Snapshot(graph)
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for r in snapshot.relations.values():
        outgoing[r['source']].append(r); incoming[r['target']].append(r)
    rng = random.Random(seed)
    tasks = []
    for number, root in enumerate(roots):
        edges = outgoing[root]
        if not edges:
            continue
        shape = ('single', 'chain', 'branch')[number % 3]
        predicates = sorted({r['predicate'] for r in edges})
        first = rng.choice(predicates)
        paths, directions = [], {}
        if shape == 'branch' and len(predicates) >= 2:
            first, second = rng.sample(predicates, 2)
            paths = [[a['id'], b['id']] for a in edges for b in edges
                     if a['predicate'] == first and b['predicate'] == second]
            qedges = [('q0', first, 'q1'), ('q0', second, 'q2')]
            directions = {k: 'forward' for path in paths for k in path}
        elif shape == 'chain':
            choices = [(a, b) for a in edges for b in incoming[a['target']]
                       if b['source'] != root and b['id'] != a['id']]
            if choices:
                a, b = rng.choice(choices)
                first, second = a['predicate'], b['predicate']
                for a in edges:
                    if a['predicate'] != first:
                        continue
                    for b in incoming[a['target']]:
                        if b['source'] != root and b['predicate'] == second:
                            paths.append([a['id'], b['id']])
                            directions[a['id']] = 'forward'; directions[b['id']] = 'reverse'
                qedges = [('q0', first, 'q1'), ('q2', second, 'q1')]
            else:
                shape = 'single'
        if shape == 'single' or not paths:
            shape = 'single'
            paths = [[r['id']] for r in edges if r['predicate'] == first]
            qedges = [('q0', first, 'q1')]
            directions = {k: 'forward' for path in paths for k in path}
        uid_lookup = {r['id']: r['statements'][0]['uid'] for r in snapshot.relations.values()}
        task_id = sha256(root.encode()).hexdigest()[:12]
        core = {'task_id': f'{task_prefix}-{task_id}', 'root': root, 'split': split,
                'group': root.casefold(), 'shape': shape, 'graph': graph,
                'seeds': [root], 'origin': origin,
                'gold': {'relation_paths': paths, 'directions': directions,
                         'evidence_sets': [[uid_lookup[k] for k in path] for path in paths]},
                'training_eligible': split == 'train'}
        for language in ('en', 'ru'):
            task = deepcopy(core)
            qids = list(dict.fromkeys(n for a, _, b in qedges for n in (a, b)))
            variable = '?concept' if language == 'en' else '?понятие'
            task['query_graph'] = {
                'nodes': [{'id': n, 'label': snapshot.nodes[root]['label'] if n == 'q0' else variable,
                           'variable': n != 'q0'} for n in qids],
                'edges': [{'from': a, 'predicate': (predicate_surface or surface)(p, language), 'to': b}
                          for a, p, b in qedges], 'constraints': []}
            relation_text = '; '.join((predicate_surface or surface)(p, language) for _, p, _ in qedges)
            task['language'] = language
            task['question'] = (f'Find a {shape} association pattern from "{root}": {relation_text}.'
                                if language == 'en' else
                                f'Найди шаблон ассоциаций ({shape}) от «{root}»: {relation_text}.')
            tasks.append(task)
    return tasks


def label_states(tasks, budget):
    """Exhaustive exact labels over the declared slice, with all alternative paths."""
    records = []
    for task in tasks:
        if task.get('origin') not in ('matkg_formal_query_execution',
                                       'local_neo4j_formal_query_execution'):
            raise ValueError('Automatic labels are restricted to exact formal query tasks')
        if task['split'] != 'train' or not task['training_eligible']:
            raise ValueError('Only eligible train queries can produce training states')
        env = Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'], budget)
        paths = [set(p) for p in task['gold']['relation_paths']]
        goals = set.union(*paths)
        while True:
            complete = any(p <= set(env.selected) for p in paths)
            obs = env.observation()
            labels = [float(a['id'] in goals and a['direction'] ==
                            task['gold']['directions'][a['id']]) for a in obs['actions']]
            records.append({'task_id': task['task_id'], 'language': task['language'],
                            'observation': obs, 'action_labels': labels,
                            'stop_label': float(complete), 'split': 'train',
                            'training_eligible': True, 'review_decision': 'construction_verified',
                            'label_source': f'Exact formal query enumeration: {task["origin"]}; not scientific gold'})
            if complete or env.reason:
                break
            good = [a for a, label in zip(obs['actions'], labels) if label]
            if not good:
                raise ValueError('No correct continuation accessible under declared budget')
            # Prefer completing a valid alternative, without using shortest paths.
            good.sort(key=lambda a: (min(len(p - set(env.selected) - {a['id']}) for p in paths
                                        if a['id'] in p), a['id']))
            env.step(good[0]['id'])
    return records
