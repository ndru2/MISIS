"""Add verified lexical hints without rewriting the question or inventing facts."""
from __future__ import annotations

from functools import lru_cache
import json
import re

from pdfscan.rag.graph_terms import normal_form
from pdfscan.rag.dual_gnn.augmentation import LocalJSON, check_conditions
from pdfscan.rag.subgraph_search.query import QuestionParser, SCHEMA


@lru_cache(maxsize=12000)
def tokens(text):
    return tuple(normal_form(v) for v in re.findall(r'[\w°%–—-]+',text.casefold()))


def lexical_entries(lexicon):
    entries={}
    for label,alternatives in lexicon.items():
        surfaces=list(dict.fromkeys(label.split(' / ')+alternatives))
        for surface in surfaces:
            identity=tokens(surface)
            if not identity or len(identity)>5:continue
            values=[v for v in surfaces if v.casefold()!=surface.casefold()]
            entries.setdefault(identity,[]).extend(values)
    return {k:list(dict.fromkeys(v))[:3] for k,v in entries.items()}


def expand(question,entries):
    if not isinstance(question,str) or not question.strip():raise ValueError('Question is empty')
    words=list(re.finditer(r'[\w°%–—-]+',question));forms=tokens(question);matches=[]
    for length in range(min(5,len(forms)),0,-1):
        for start in range(len(forms)-length+1):
            alternatives=entries.get(forms[start:start+length],[])
            if not alternatives:continue
            term=question[words[start].start():words[start+length-1].end()]
            # Numbers and formulae cannot be altered by lexical augmentation.
            alternatives=[v for v in alternatives if re.findall(r'\d+',v)==re.findall(r'\d+',term)]
            if alternatives:matches.append({'term':term,'alternatives':alternatives})
    hints=[];seen=set()
    for m in matches:
        if m['term'].casefold() not in seen:
            seen.add(m['term'].casefold());hints.append(m)
    hints=hints[:8]
    return {'original_question':question,'terms':hints,'description':question,
        'expanded_question':question+'\nЛексические эквиваленты (не новые факты): '+json.dumps(hints,ensure_ascii=False),
        'method':'train-only reviewed dictionary with morphological source-span matching',
        'original_question_preserved':True}


def attach_hints(graph,expansion):
    # Hints become attributes/context, not additional asserted relations.
    value=json.loads(json.dumps(graph,ensure_ascii=False))
    value['context']=expansion['expanded_question']
    value['original_question']=expansion['original_question']
    value['lexical_hints']=expansion['terms']
    return value


def parse(question,entries,*,llm=None):
    expansion=expand(question,entries)
    client=llm or LocalJSON(SCHEMA,max_tokens=1400)
    parser=QuestionParser(client)
    message=('AUTHORITATIVE ORIGINAL QUESTION:\n'+question+
        '\nLexical synonyms only (do not invent extra relationships):\n'+json.dumps(expansion['terms'],ensure_ascii=False)+
        '\nUse original named entities and scopes. Unknown effect/sign remains unknown. '
        'Keep every number/unit/negation explicitly in constraints. Lexical hints are aliases, not facts.')
    attempts=[]
    for attempt in range(2):
        graph=parser.parse(message);attempts.extend(parser.attempts)
        try:
            check_conditions(question,graph)
            return attach_hints(graph,expansion),expansion,attempts,getattr(client,'calls',[])
        except ValueError as exc:
            attempts.append({'condition_error':str(exc)})
            if attempt:raise
            message+='\nValidation error: '+str(exc)+'. Rebuild only from the original question, preserving constraints.'
