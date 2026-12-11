"""Conservative lexical clones and question-only enrichment, with explicit provenance."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import os
import re

import httpx

from pdfscan.rag.learned_graph.own_data import GLOSSARY
from pdfscan.rag.subgraph_search.query import QuestionParser, SCHEMA, validate

LEXICON_PROMPT = '''Create conservative lexical variants of the supplied graph labels.
Return {"items":[{"label":exact input,"alternatives":[...]}]}.
Only synonyms, translations or short equivalent paraphrases. No extra facts, examples,
causes, effects, materials, broader/narrower terms, numbers or properties. Preserve
chemical formulae, negation, direction and quantitative meaning. For ambiguous labels
return an empty list. At most two alternatives, each at most 80 characters.
These are unreviewed lexical training augmentations, not scientific facts.'''

EXPANSION_PROMPT = '''Expand the wording of a retrieval QUESTION, never answer it.
Return {"description":a faithful equivalent question,"terms":[{"term":an exact
contiguous phrase from the original question,"alternatives":[synonyms or equivalent
short paraphrases]}]}. At most 8 terms and 2 alternatives each. Preserve all original
entities, numbers, units, restrictions, negations and the unknown answer. Do not guess
the sign of an effect, add facts, related materials, examples, causal relations or
new conditions. Do not expand ?entity variables. An ambiguous term gets [].
The original question remains authoritative; alternatives are lexical hints only.'''


def schema_items(key, label):
    return {'type': 'object', 'required': [key], 'additionalProperties': False,
            'properties': {key: {'type': 'array', 'items': {'type': 'object',
            'required': [label, 'alternatives'], 'additionalProperties': False,
            'properties': {label: {'type': 'string'}, 'alternatives': {
                'type': 'array', 'maxItems': 2, 'items': {'type': 'string'}}}}}}}


EXPANSION_SCHEMA = schema_items('terms', 'term')
EXPANSION_SCHEMA['required'].append('description')
EXPANSION_SCHEMA['properties']['description'] = {'type': 'string'}


class LocalJSON:
    model = 'qwen3:8b'

    def __init__(self, schema, max_tokens=1000, *, base_url=None, model=None):
        self.schema, self.max_tokens, self.calls = schema, max_tokens, []
        self.base_url = (base_url or os.environ.get('RAG_GRAPH_PARSER_URL') or
                         os.environ.get('RAG_OLLAMA_URL') or 'http://127.0.0.1:11434').rstrip('/')
        self.model = model or os.environ.get('RAG_GRAPH_PARSER_MODEL') or 'qwen3:8b'

    def generate(self, messages, *, temperature=0):
        response = httpx.post(self.base_url + '/api/chat', json={
            'model': self.model, 'messages': messages, 'stream': False, 'think': False,
            'format': self.schema, 'options': {'temperature': temperature, 'seed': 2026,
            'num_predict': self.max_tokens}}, timeout=180)
        response.raise_for_status()
        data = response.json()
        self.calls.append({k: data.get(k) for k in ('model', 'total_duration',
            'prompt_eval_count', 'eval_count', 'done_reason')})
        self.last_response = data['message']['content']
        return self.last_response


def clean_alternatives(label, values):
    if not isinstance(values, list):
        raise ValueError('Alternatives must be a list')
    result = []
    for value in values[:2]:
        if not isinstance(value, str) or not value.strip() or len(value) > 80:
            continue
        # Never change numbers/formulae through unreviewed augmentation.
        if re.findall(r'\d+(?:[.,]\d+)?', label) != re.findall(r'\d+(?:[.,]\d+)?', value):
            continue
        if value.casefold() != label.casefold() and value not in result:
            result.append(value.strip())
    return result


def base_lexicon(documents):
    """Aliases come only from train labels and the pre-existing schema glossary."""
    if any(d['split'] != 'train' for d in documents):
        raise ValueError('Lexical training clones require train documents only')
    result = {}
    for d in documents:
        for n in d['graph']['nodes']:
            label = n['label']
            alternatives = [v.strip() for v in label.split(' / ') if v.strip() != label]
            result[label] = list(dict.fromkeys(alternatives))
    for en, ru in GLOSSARY:
        result.setdefault(en, []).append(ru)
        result.setdefault(ru, []).append(en)
    return result


def variant(label, lexicon, view):
    choices = lexicon.get(label, [])
    if not choices or view == 0:
        return label
    offset = int(sha256(label.encode()).hexdigest()[:8], 16)
    return choices[(offset + view - 1) % len(choices)]


def clone_graph(graph, lexicon, view):
    """Change attributes only; exact topology and original correspondence are retained."""
    result = deepcopy(graph)
    for node in result['nodes']:
        if not node.get('variable'):
            node['label'] = variant(node['label'], lexicon, view)
    for edge in result['edges']:
        edge['predicate'] = variant(edge['predicate'], lexicon, view)
    return result


def enrich(question, client):
    messages=[{'role': 'system', 'content': EXPANSION_PROMPT},
              {'role': 'user', 'content': question}]
    client.expansion_attempts=[]
    for attempt in range(2):
        raw=client.generate(messages)
        try:
            value=json.loads(raw)
            if set(value)!={'description','terms'} or not isinstance(value['description'],str):
                raise ValueError('Invalid expansion')
            terms=[]
            for item in value['terms']:
                if item['term'].casefold() not in question.casefold():
                    raise ValueError('Expansion term not in original question: '+item['term'])
                terms.append({'term':item['term'],'alternatives':clean_alternatives(
                    item['term'],item['alternatives'])})
            client.expansion_attempts.append({'raw':raw,'error':None})
            return {'original_question':question,'description':value['description'],'terms':terms,
                    'semantic_equivalence_verified':False}
        except (ValueError,TypeError,KeyError) as exc:
            client.expansion_attempts.append({'raw':raw,'error':str(exc)})
            if attempt:raise
            messages.extend([{'role':'assistant','content':raw},{'role':'user','content':
                'Validation error: '+str(exc)+'. Rebuild from the ORIGINAL question. '
                'Every term must be a verbatim contiguous substring, including original '
                'case endings; do not lemmatize term keys. Alternatives may be []. '
                'Preserve all numbers, units and negation. Do not answer the question.'}])


def parse_enriched(expansion, client):
    parser = QuestionParser(client)
    question = ('AUTHORITATIVE ORIGINAL QUESTION:\n' + expansion['original_question'] +
        '\nEquivalent wording and lexical hints (do not turn hints into extra facts):\n' +
        json.dumps({k: expansion[k] for k in ('description', 'terms')}, ensure_ascii=False))
    all_attempts=[]
    client.condition_attempts=[]
    for attempt in range(2):
        graph=validate(parser.parse(question))
        all_attempts.extend(parser.attempts)
        try:
            check_conditions(expansion['original_question'],graph)
            client.condition_attempts.append({'graph':graph,'error':None})
            return graph,all_attempts
        except ValueError as exc:
            client.condition_attempts.append({'graph':graph,'error':str(exc)})
            if attempt:raise
            question+='\nPrevious graph failed preservation validation: '+str(exc)+'. '
            question+='Rebuild the ORIGINAL query, with EVERY numeric restriction, unit and '
            question+='negation explicitly in constraints as {text,scope}. Do not infer an answer.'


def check_conditions(original,graph):
    protected=re.findall(r'(?<![\w])\d+(?:[.,]\d+)?(?![\w])',original)
    constraints=json.dumps(graph['constraints'],ensure_ascii=False).casefold()
    if any(number not in constraints for number in protected):
        raise ValueError('Parser did not retain numeric conditions explicitly')
    negation=r'\b(?:не|без|not|without|no)\b'
    if re.search(negation,original,re.I) and not re.search(negation,constraints,re.I):
        raise ValueError('Parser did not retain negation explicitly')
