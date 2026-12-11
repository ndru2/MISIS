"""Opt-in question enrichment -> graph -> two GNN indexes -> Evidence adapter."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from pdfscan.rag.subgraph_search.model import TextFeatures
from pdfscan.rag.subgraph_search.query import SCHEMA
from .augmentation import LocalJSON, EXPANSION_SCHEMA, enrich, parse_enriched
from .model import load, prepare
from .search import retrieve


class DualGNN:
    def __init__(self, run_dir, checkpoint='dual_gat-0.pt', *, expander=None, parser=None):
        started=time.monotonic()
        self.root=Path(run_dir)
        if Path(checkpoint).name != checkpoint:
            raise ValueError('Checkpoint must be a filename in run_dir')
        manifest=json.loads((self.root/'manifest.json').read_text())
        if manifest['status']!='complete':
            raise ValueError('Dual GNN run is incomplete')
        integrity=json.loads((self.root/'integrity.json').read_text())
        needed=('nodes.json','edges.json',checkpoint,Path(checkpoint).stem+'-index.pt')
        for filename in needed:
            if integrity['sha256'].get(filename)!=sha256((self.root/filename).read_bytes()).hexdigest():
                raise ValueError('Dual GNN index/checkpoint checksum mismatch: '+filename)
        self.nodes=json.loads((self.root/'nodes.json').read_text())
        self.edges=json.loads((self.root/'edges.json').read_text())
        self.models,metadata=load(self.root/checkpoint)
        if metadata['corpus_sha256']!=manifest['corpus_sha256']:
            raise ValueError('Checkpoint corpus mismatch')
        self.vectors=torch.load(self.root/(Path(checkpoint).stem+'-index.pt'),weights_only=True)
        if len(self.nodes)!=len(self.vectors['node']) or len(self.edges)!=len(self.vectors['edge']):
            raise ValueError('Dual GNN vector count mismatch')
        self.text=TextFeatures(self.root/'text-features.pt')
        self.expander=expander or LocalJSON(EXPANSION_SCHEMA)
        self.parser=parser or LocalJSON(SCHEMA)
        self.checkpoint=checkpoint
        self.load_seconds=time.monotonic()-started
        self.statement_occurrences_loaded=sum(len(e['statements']) for e in self.edges)

    def search(self, question, *, k=8, pool=128):
        if not isinstance(k,int) or not isinstance(pool,int) or min(k,pool)<1:
            raise ValueError('k and pool must be positive integers')
        started=time.monotonic()
        expansion=enrich(question,self.expander)
        graph,attempts=parse_enriched(expansion,self.parser)
        parsed=time.monotonic();data=prepare(graph,self.text);encoded=time.monotonic()
        result=retrieve(graph,data,self.vectors,self.nodes,self.edges,self.models,pool=max(k,pool))
        result.update({'query_graph':graph,'expansion':expansion,'parser_attempts':attempts,
                       'expansion_attempts':getattr(self.expander,'expansion_attempts',[]),
                       'condition_attempts':getattr(self.parser,'condition_attempts',[]),
                       'checkpoint':self.checkpoint,'evidence':result['combined_evidence'][:k]})
        result['cost'].update({'enrichment_parse_seconds':parsed-started,
            'index_loading_seconds':self.load_seconds,
            'statement_occurrences_loaded_from_offline_index':self.statement_occurrences_loaded,
            'attribute_encoding_seconds':encoded-parsed,'gnn_search_seconds':time.monotonic()-encoded})
        return result


def search(query, *, candidates=40, config):
    if not isinstance(config,dict) or 'run_dir' not in config or set(config)-{'run_dir','checkpoint','pool'}:
        raise ValueError('dual_gnn_config requires run_dir and optional checkpoint/pool; no query graph or gold')
    engine=DualGNN(config['run_dir'],config.get('checkpoint','dual_gat-0.pt'))
    result=engine.search(query,k=candidates,pool=config.get('pool',128))
    hits=[]
    for entry in result['evidence']:
        fact=entry['statement'];page=fact.get('page')
        hits.append({'unit_id':'kg:'+fact['uid'],'unit_type':'graph_statement',
            'doc_id':fact.get('doc_id'),'text':fact.get('text') or fact.get('sentence') or '',
            'pages':[int(page)] if str(page).isdigit() else [],'score':entry['score'],
            'graph':{'backend':'dual_gnn','execution_mode':'offline_dual_gnn_index',
                'checkpoint':result['checkpoint'],'match_channels':entry['channels'],
                'query_graph':result['query_graph'],'expansion':result['expansion'],
                'constraints_status':result['constraints_status'],
                'scientific_sufficiency_verified':False,'cost':result['cost']}})
    return hits


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True);parser.add_argument('--question',required=True)
    parser.add_argument('--out',required=True);parser.add_argument('--checkpoint',default='dual_gat-0.pt')
    args=parser.parse_args()
    if Path(args.out).exists():parser.error('Output exists')
    torch.set_num_threads(2)
    result=DualGNN(args.run,args.checkpoint).search(args.question)
    Path(args.out).write_text(json.dumps(result,ensure_ascii=False,indent=2))
