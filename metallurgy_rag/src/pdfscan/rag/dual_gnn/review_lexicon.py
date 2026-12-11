"""Conservative acceptance list: inspect train proposals before using clone labels.

Local Qwen proposed metal=alloy, copper=zinc, sulphate=sulphite and other
non-equivalences. They MUST NOT become positive correspondences. This small
lexical review is not a review of extracted scientific Statement truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from pdfscan.rag.learned_graph.data import save_json
from .augmentation import base_lexicon

ACCEPTED = {
    'метод / method':['способ / method'],
    'оксид / oxide':['окись / oxide'],
    'опыт / experiment':['эксперимент / experiment'],
    'анализ / analysis':['исследование / analysis'],
    'образование / formation':['формирование / formation'],
    'снижение / decrease':['уменьшение / decrease'],
    'свойство':['характеристика'],
    'производство / production':['изготовление / production'],
    'отношение / ratio':['соотношение / ratio'],
    'установка / installation':['установка / setup'],
    'microstructure':['microstructural arrangement'],
    'property':['characteristic'],
    'diagram':['chart'],
    'fraction':['portion'],
    'achieve':['attain'], 'affect':['influence','impact'],
    'allow':['permit','enable'], 'analyze':['examine'],
    'calculate':['compute'], 'cause':['result in','lead to'],
    'consist':['be made up of'], 'contain':['contain'],
    'control':['regulate'], 'decrease':['reduce','lower'],
    'determine':['establish'], 'develop':['develop'],
    'generate':['generate'], 'improve':['enhance'],
    'investigate':['investigate'], 'obtain':['acquire'],
    'perform':['execute','carry out'], 'produce':['produce'],
    'provide':['supply'], 'remove':['take away','eliminate'],
    'require':['need'], 'separate':['separate'],
    'show':['display'], 'use':['apply','employ'],
    'влиять':['оказывать влияние'], 'добавлять':['вносить'],
    'изучать':['изучать'], 'использовать':['применять'],
    'образовывать':['формировать'], 'показывать':['отображать'],
    'производить':['изготавливать'], 'разделять':['отделять'],
    'рассчитывать':['вычислять'], 'уменьшать':['снижать'],
}


def run(out_dir, documents_path):
    out=Path(out_dir)
    documents=json.loads(Path(documents_path).read_text())
    train=[d for d in documents if d['split']=='train']
    lexicon=base_lexicon(train)
    for label,values in ACCEPTED.items():
        if label in lexicon:
            lexicon[label]=list(dict.fromkeys(lexicon[label]+[v for v in values if v!=label]))
    proposed=json.loads((out/'lexicon.json').read_text())
    save_json(out/'lexicon-unreviewed.json',proposed)
    save_json(out/'lexicon.json',lexicon)
    save_json(out/'lexicon-review.json',{
        'scope':'Conservative lexical equivalence of train graph labels only; not scientific fact review',
        'accepted_extra_variants':ACCEPTED,
        'dropped_proposals':{k:[v for v in values if v not in lexicon.get(k,[])]
                             for k,values in proposed.items() if set(values)-set(lexicon.get(k,[]))},
        'source':'Existing bilingual train labels and existing relation glossary; manually restricted paraphrases',
        'test_or_pilot_labels_used':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--documents',default='reports/graph_search/own_benchmark_v1/documents.json')
    a=p.parse_args();run(a.out,a.documents)
