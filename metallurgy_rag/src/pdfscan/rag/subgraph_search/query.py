"""Strict question-to-graph boundary; never supplied answers or target identifiers."""
from __future__ import annotations

import json
import re
from itertools import permutations

from pdfscan.rag.learned_graph.own_data import PREDICATES


def predicate_label(value):
    value = re.sub(r'^(relation:|связь:)\s*', '', value).strip()
    return PREDICATES.get(value, (value, value))[0]


def equivalent(left, right):
    """Query isomorphism includes answer-variable and unknown-predicate semantics."""
    if (len(left['nodes']) != len(right['nodes']) or len(left['edges']) != len(right['edges'])
            or left['constraints'] != right['constraints']):
        return False
    # Used for the bounded <=3-node formal diagnostic, not arbitrary graph isomorphism.
    if len(left['nodes']) > 6:
        raise ValueError('Exact parser diagnostic supports at most six nodes')
    for ordering in permutations(right['nodes']):
        binding = {}
        for a, b in zip(left['nodes'], ordering):
            if bool(a.get('variable')) != bool(b.get('variable')):
                break
            if not a.get('variable') and a['label'].casefold() != b['label'].casefold():
                break
            binding[a['id']] = b['id']
        else:
            mapped = sorted((binding[e['from']], predicate_label(e['predicate']), binding[e['to']],
                             bool(e.get('predicate_variable'))) for e in left['edges'])
            target = sorted((e['from'], predicate_label(e['predicate']), e['to'],
                             bool(e.get('predicate_variable'))) for e in right['edges'])
            if mapped == target:
                return True
    return False


def validate(graph):
    if not isinstance(graph, dict) or set(graph) != {'nodes', 'edges', 'constraints'}:
        raise ValueError('Query graph must have nodes, edges and constraints only')
    if not isinstance(graph['nodes'], list) or not 1 <= len(graph['nodes']) <= 16:
        raise ValueError('Expected 1..16 query nodes')
    ids = set()
    for n in graph['nodes']:
        if (set(n) != {'id', 'label', 'variable'} or not isinstance(n['id'], str)
                or not isinstance(n['label'], str) or not isinstance(n['variable'], bool)
                or n['id'] in ids or not n['label'].strip()):
            raise ValueError('Invalid query node')
        ids.add(n['id'])
    if not isinstance(graph['edges'], list) or not 1 <= len(graph['edges']) <= 16:
        raise ValueError('Expected 1..16 query edges')
    for edge in graph['edges']:
        if isinstance(edge, dict) and {'from', 'to'} <= set(edge):
            missing = {edge['from'], edge['to']} - ids
            if missing:
                raise ValueError('Invalid query edge: undeclared nodes ' + ', '.join(sorted(missing)))
        if (not {'from', 'to', 'predicate'} <= set(edge) <=
                {'from', 'to', 'predicate', 'predicate_variable'}
                or edge['from'] not in ids or edge['to'] not in ids
                or not isinstance(edge['predicate'], str) or not edge['predicate'].strip()):
            raise ValueError('Invalid query edge')
    if not isinstance(graph['constraints'], list):
        raise ValueError('constraints must be a list')
    if len(json.dumps(graph, ensure_ascii=False)) > 12000:
        raise ValueError('Query graph too large')
    return graph


PROMPT = '''Translate the user's question into a directed semantic query graph.
Return ONLY JSON with exactly nodes, edges, constraints. No answers, KB IDs, explanations.
Each node: {"id":"q0","label":"phrase from question","variable":false}.
Each edge: {"from":"q0","predicate":"relation","to":"q1","predicate_variable":false}.
Unknown answer entities are variable:true, label:"?entity". Unknown relations are
predicate_variable:true, with an informative semantic predicate such as "influence".
Keep named entities, material composition and process context from the question.
Canonical predicates may be English even for Russian questions. Use subject -> object
direction. Do not invent a cause or an answer (e.g. do not replace "affect" with "decrease").
Preserve every number, unit, negation and contextual restriction in constraints as objects
with text and scope (a query node or edge); use [] if none. Do not silently drop conditions.
Use separate edges for a question requiring multiple relations. At most 16 nodes/edges.'''


SCHEMA = {'type': 'object', 'additionalProperties': False,
    'required': ['nodes', 'edges', 'constraints'], 'properties': {
        'nodes': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': {
            'type': 'object', 'additionalProperties': False, 'required': ['id', 'label', 'variable'],
            'properties': {'id': {'type': 'string', 'enum': [f'q{i}' for i in range(16)]},
                           'label': {'type': 'string'}, 'variable': {'type': 'boolean'}}}},
        'edges': {'type': 'array', 'minItems': 1, 'maxItems': 16, 'items': {
            'type': 'object', 'additionalProperties': False,
            'required': ['from', 'predicate', 'to', 'predicate_variable'], 'properties': {
                'from': {'type': 'string', 'enum': [f'q{i}' for i in range(16)]},
                'to': {'type': 'string', 'enum': [f'q{i}' for i in range(16)]},
                'predicate': {'type': 'string'}, 'predicate_variable': {'type': 'boolean'}}}},
        'constraints': {'type': 'array', 'items': {'type': 'object', 'additionalProperties': False,
            'required': ['text', 'scope'], 'properties': {
                'text': {'type': 'string'}, 'scope': {'type': 'string'}}}}}}


class QuestionParser:
    def __init__(self, llm):
        self.llm = llm

    def parse(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError('Question is empty')
        messages = [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': question}]
        self.attempts = []
        for attempt in range(2):
            raw = self.llm.generate(messages, temperature=0)
            cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', raw.strip())
            try:
                graph = validate(json.loads(cleaned))
                self.attempts.append({'raw_response': raw, 'validation_error': None})
                return graph
            except (ValueError, TypeError, KeyError) as exc:
                self.attempts.append({'raw_response': raw, 'validation_error': str(exc)})
                if attempt:
                    raise
                messages.extend([{'role': 'assistant', 'content': raw}, {'role': 'user', 'content':
                    'Your output failed structural validation: ' + str(exc) +
                    '. Translate the ORIGINAL question again. Declare every endpoint node '
                    'in nodes, before using its ID in edges. Keep all question conditions. '
                    'Do not answer the question. Return only the corrected complete JSON graph.'}])


def template_question(graph, language):
    """Transparent formal test surface; this is not unrestricted natural language."""
    nodes = {n['id']: n for n in graph['nodes']}
    clauses = []
    for edge in graph['edges']:
        a, b = nodes[edge['from']], nodes[edge['to']]
        pred = predicate_label(edge['predicate'])
        if language == 'ru':
            pred = PREDICATES.get(pred, (pred, pred))[1]
        left = f'?entity:{a["id"]}' if a.get('variable') else a['label']
        right = f'?entity:{b["id"]}' if b.get('variable') else b['label']
        clauses.append(f'«{left}» — «{pred}» → «{right}»')
    prefix = 'Найди подтверждения связей: ' if language == 'ru' else 'Find evidence for relations: '
    return prefix + '; '.join(clauses)


def parse_template(question):
    """Grammar baseline, explicit failure outside the supported formal surface."""
    pattern = r'«([^»]+)»\s*—\s*«([^»]+)»\s*→\s*«([^»]+)»'
    clauses = re.findall(pattern, question)
    if not clauses:
        raise ValueError('Question is outside the formal grammar; use QuestionParser')
    remainder = re.sub(pattern, '', question)
    remainder = remainder.replace('Найди подтверждения связей:', '').replace('Find evidence for relations:', '')
    if remainder.strip(' ;\n\t'):
        raise ValueError('Unsupported text or constraints outside the formal grammar')
    labels, edges = {}, []
    for a, p, b in clauses:
        for label in (a, b):
            if label not in labels:
                labels[label] = f'q{len(labels)}'
        edges.append({'from': labels[a], 'predicate': predicate_label(p), 'to': labels[b]})
    return validate({'nodes': [{'id': i, 'label': text, 'variable': text.startswith('?')}
                              for text, i in labels.items()], 'edges': edges, 'constraints': []})
