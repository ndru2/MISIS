"""Gold-independent Statement-frame index and synthetic question/source pairs."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from itertools import combinations
import json
import re

from pdfscan.rag.graph_core import render_slot
from pdfscan.rag.subgraph_search.query import predicate_label


def key(value):
    return sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:24]


def slot(statement,role):
    # Mask canonicalization is the existing explicit rendering view, not a graph edit.
    return render_slot(statement.get(role+'_frame')) or statement.get(role+'_text') or ''


def statement_graph(statement,relation,labels):
    subject=slot(statement,'subject') or labels[relation['source']]
    obj=slot(statement,'object') or labels[relation['target']]
    predicate=slot(statement,'predicate') or relation['predicate']
    negative=bool(re.search(r'\b(?:не|без|not|without|no)\b',predicate,re.I))
    return {'nodes':[{'id':'n0','label':subject,'variable':False},
                     {'id':'n1','label':obj,'variable':False}],
            'edges':[{'from':'n0','predicate':predicate,'to':'n1',
                      'canonical_predicate':predicate_label(relation['predicate']),
                      'polarity':'negative' if negative else 'unverified'}],
            'constraints':[{'scope':'edge:0','text':statement.get('sentence') or ''}],
            'context':statement.get('sentence') or '',
            'rendering':'original frames with explicit mask canonicalization; raw Statement retained separately'}


def merge_graphs(graphs):
    nodes=[];edges=[];constraints=[];labels={}
    for graph_number,graph in enumerate(graphs):
        mapping={}
        for n in graph['nodes']:
            # Two unresolved slots are not the same entity merely because their
            # placeholder labels match. Named entities can still connect frames.
            # Case distinguishes scientific identifiers (R/r, Co/CO). Do not
            # infer entity equality through case folding while merging facts.
            identity=('variable',graph_number,n['id']) if n.get('variable') else n['label']
            if identity not in labels:
                labels[identity]=f'n{len(nodes)}'
                nodes.append(dict(n,id=labels[identity]))
            mapping[n['id']]=labels[identity]
        offset=len(edges)
        edges.extend(dict(e,**{'from':mapping[e['from']],'to':mapping[e['to']]}) for e in graph['edges'])
        constraints.extend(dict(c,scope=f'edge:{offset}') for c in graph['constraints'])
    return {'nodes':nodes,'edges':edges,'constraints':constraints,
            'context':' '.join(dict.fromkeys(g['context'] for g in graphs))}


def build_index(documents,pairs_per_document=120):
    """All unique Statement units plus bounded connected pairs from a source sentence."""
    candidates=[];seen=set()
    for d in documents:
        labels={n['id']:n['label'] for n in d['graph']['nodes']}
        singles=[];by_sentence=defaultdict(list)
        for r in d['graph']['relations']:
            for s in sorted(r['statements'],key=lambda v:v['uid']):
                if s['uid'] in seen:continue
                seen.add(s['uid'])
                graph=statement_graph(s,r,labels)
                candidate={'id':key([d['doc_id'],s['uid']]),'doc_id':d['doc_id'],
                    'family':d['family'],'split':d['split'],'graph':graph,'statements':[s]}
                singles.append(candidate)
                by_sentence[s.get('sentence_uid') or s['uid']].append(candidate)
        candidates.extend(singles)
        pairs=[]
        for group in by_sentence.values():
            for a,b in combinations(sorted(group,key=lambda c:c['id']),2):
                shared={n['label'] for n in a['graph']['nodes'] if not n.get('variable')}&{n['label'] for n in b['graph']['nodes'] if not n.get('variable')}
                if not shared:continue
                pairs.append({'id':key([a['id'],b['id']]),'doc_id':d['doc_id'],'family':d['family'],
                    'split':d['split'],'graph':merge_graphs([a['graph'],b['graph']]),
                    'statements':a['statements']+b['statements']})
        candidates.extend(sorted(pairs,key=lambda c:c['id'])[:pairs_per_document])
    return sorted(candidates,key=lambda c:c['id'])


SURFACE={
    'contain':('Что содержит','Какие компоненты входят в состав'),
    'include':('Что включает','Какие компоненты входят в'),
    'form':('Что образует','Что формируется при участии'),
    'produce':('Что производит','Что получается при участии'),
    'require':('Что требуется для','Без чего невозможно'),
    'use':('Что использует','Что применяется при участии'),
    'remove':('Что удаляет','Удаление чего обеспечивает'),
    'provide':('Что обеспечивает','Что достигается благодаря'),
    'obtain':('Что позволяет получить','Что получают с помощью'),
    'recover':('Что извлекает','Что удаётся извлечь с помощью'),
}
CAUSAL={'affect','increase','decrease','improve','cause'}
SURFACE_EN={'contain':('What does','Which components does'),'include':('What does','Which components does'),
    'form':('What does','Which products does'),'produce':('What does','Which products does'),
    'require':('What does','Which inputs does'),'use':('What does','Which resources does'),
    'remove':('What does','Which components does'),'provide':('What does','What outcomes does'),
    'obtain':('What does','Which products does'),'recover':('What does','Which materials does')}


def natural_pairs(candidates,per_family=6):
    """Construct explicit source-grounded pairs. These are weak synthetic supervision.

    The known input graph is created from the words in the question, not returned
    source answers; target UID/positive candidate addresses live in a separate record.
    """
    grouped=defaultdict(list)
    for c in candidates:
        if c['split']=='pilot':continue
        g=c['graph']
        if len(g['edges'])!=1:continue
        e=g['edges'][0];nodes={n['id']:n for n in g['nodes']}
        a,b=nodes[e['from']]['label'],nodes[e['to']]['label']
        p=e['canonical_predicate']
        if not 3<=len(a)<=130 or not 3<=len(b)<=150:continue
        if re.search(r'QUANTITY[A-Z]|FORMULA[A-Z]|TABLE[A-Z]',a+b):continue
        if len(g['context'])<35 or len(g['context'])>900:continue
        ru=bool(re.search(r'[а-яё]',g['context'],re.I))
        if p in CAUSAL:
            questions=([f'Как «{a}» влияет на «{b}»?',f'Какое воздействие оказывает «{a}» на «{b}»?'] if ru else
                       [f'How does «{a}» affect «{b}»?',f'What effect does «{a}» have on «{b}»?'])
            graph={'nodes':[{'id':'q0','label':a,'variable':False},
                            {'id':'q1','label':b,'variable':False}],
                   'edges':[{'from':'q0','predicate':'influence','predicate_variable':True,'to':'q1'}],
                   'constraints':[]}
            shape='unknown_effect'
        elif p in SURFACE:
            # Quoted source phrases preserve cases; this is controlled natural wording.
            questions=([f'{prefix} «{a}»?' for prefix in SURFACE[p]] if ru else
                       [f'{prefix} «{a}» {p}?' for prefix in SURFACE_EN[p]])
            graph={'nodes':[{'id':'q0','label':a,'variable':False},
                            {'id':'q1','label':'?entity','variable':True}],
                   'edges':[{'from':'q0','predicate':p,'to':'q1','predicate_variable':False}],
                   'constraints':[]}
            shape='unknown_object'
        else:continue
        # Only restrictions actually present in the question enter its input.
        if re.search(r'\d|\bне\b|\bбез\b',questions[0],re.I):
            graph['constraints']=[{'text':a,'scope':'q0'}]
            if shape=='unknown_effect':graph['constraints'].append({'text':b,'scope':'q1'})
        grouped[c['family']].append((key([c['id'],shape]),c,questions,graph,shape,'ru' if ru else 'en'))
    inputs=[];gold=[]
    for family,items in sorted(grouped.items()):
        chosen=sorted(items,key=lambda v:v[0])[:per_family]
        for origin,c,questions,g,shape,language in chosen:
            for view,q in enumerate(questions):
                record_id=origin+f'-{view}'
                inputs.append({'id':record_id,'origin_group':origin,'family':family,'split':c['split'],
                    'question':q,'query_graph':deepcopy(g),'language':language,'shape':shape,
                    'query_graph_provenance':'constructed from named input phrases and explicit unknown slots',
                    'annotation_scope':'source-grounded synthetic correspondence; scientific sufficiency unreviewed'})
                gold.append({'id':record_id,'positive_candidate_ids':[c['id']],
                    'gold_sets':[[s['uid'] for s in c['statements']]],
                    'negative_candidate_ids':[], 'unlabelled_candidates':'unknown, excluded from supervised loss'})
    return inputs,gold
