"""Executable question -> dictionary -> query graph -> paired GNN first filter."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from .model import FrozenText,load,prepare_from_spec,spec
from .query import lexical_entries,parse
from .search import retrieve


class QuestionSubgraphSearch:
    def __init__(self,run_dir,checkpoint='paired_gat-0.pt'):
        started=time.monotonic();self.root=Path(run_dir)
        if Path(checkpoint).name!=checkpoint:raise ValueError('Checkpoint must be a filename in run_dir')
        manifest=json.loads((self.root/'manifest.json').read_text())
        if manifest['status']!='complete':raise ValueError('Question/subgraph index is incomplete')
        integrity=json.loads((self.root/'integrity.json').read_text())['sha256']
        for filename in ('candidates.json','lexicon.json',checkpoint,Path(checkpoint).stem+'-index.pt'):
            if integrity.get(filename)!=sha256((self.root/filename).read_bytes()).hexdigest():
                raise ValueError('Question/subgraph index checksum mismatch: '+filename)
        self.candidates=json.loads((self.root/'candidates.json').read_text())
        self.models,metadata=load(self.root/checkpoint)
        if metadata['candidate_sha256']!=manifest['candidate_sha256']:raise ValueError('Checkpoint index mismatch')
        self.vectors=torch.load(self.root/(Path(checkpoint).stem+'-index.pt'),weights_only=True)
        if any(len(v)!=len(self.candidates) for v in self.vectors.values()):raise ValueError('Index vector count mismatch')
        self.text=FrozenText(self.root/'frozen-text.pt')
        self.entries=lexical_entries(json.loads((self.root/'lexicon.json').read_text()))
        self.load_seconds=time.monotonic()-started;self.checkpoint=checkpoint

    def search(self,question,*,pool=128):
        if not isinstance(pool,int) or pool<1:raise ValueError('pool must be a positive integer')
        started=time.monotonic();graph,expansion,attempts,usage=parse(question,self.entries)
        parsed=time.monotonic();data=prepare_from_spec(spec(graph,question=question),self.text)
        encoded=time.monotonic()
        scores={kind:self.models[kind].encode([data],kind)@self.vectors[kind].t() for kind in self.models}
        result=retrieve(scores,self.candidates,pool=pool)
        result.update({'query_graph':graph,'expansion':expansion,'parser_attempts':attempts,
            'parser_usage':usage,'checkpoint':self.checkpoint,
            'constraints_status':'unverified' if graph['constraints'] else 'none_declared'})
        result['cost'].update({'index_loading_seconds':self.load_seconds,'dictionary_parse_seconds':parsed-started,
            'attribute_seconds':encoded-parsed,'graph_retrieval_seconds':time.monotonic()-encoded})
        return result


def search(query,*,candidates=256,config):
    if not isinstance(config,dict) or 'run_dir' not in config or set(config)-{'run_dir','checkpoint','pool','index_manifest'}:
        raise ValueError('query_subgraph_config requires run_dir and optional checkpoint/pool/index_manifest; gold/query graph forbidden')
    if 'index_manifest' in config:
        if 'checkpoint' in config:
            raise ValueError('Full index_manifest fixes its own checkpoint; do not pass checkpoint separately')
        from .full_index import FullQuestionSubgraphSearch
        engine=FullQuestionSubgraphSearch(config['run_dir'],config['index_manifest'])
    else:
        engine=QuestionSubgraphSearch(config['run_dir'],config.get('checkpoint','paired_gat-0.pt'))
    try:
        result=engine.search(query,pool=config.get('pool',128))
    finally:
        if hasattr(engine,'close'):engine.close()
    hits=[]
    # Deliberately preserve the entire union. Existing retrieval narrows it with its reranker.
    for entry in result['candidate_evidence']:
        fact=entry['statement'];page=fact.get('page')
        hits.append({'unit_id':'kg:'+fact['uid'],'unit_type':'graph_statement','doc_id':fact.get('doc_id'),
            'text':fact.get('text') or fact.get('sentence') or '',
            'pages':[int(page)] if str(page).isdigit() else [],'score':entry['score'],
            'graph':{'backend':'query_subgraph','execution_mode':('offline_full_question_subgraph_index'
                if 'index_manifest' in config else 'offline_question_subgraph_index'),
                'index_manifest':config.get('index_manifest'),
                'checkpoint':result['checkpoint'],'query_graph':result['query_graph'],
                'match_channels':entry['channels'],'matched_subgraphs':entry['subgraphs'],
                'constraints_status':result['constraints_status'],'scientific_sufficiency_verified':False,
                'stage':'first_filter_union_before_reranker','cost':result['cost']}})
    return hits


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--question',required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():p.error('Output exists')
    torch.set_num_threads(2)
    Path(a.out).write_text(json.dumps(QuestionSubgraphSearch(a.run).search(a.question),ensure_ascii=False,indent=2))
