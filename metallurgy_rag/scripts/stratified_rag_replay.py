"""Replay cached real inputs through production retrieve(), without model/DB calls."""
import json
from pathlib import Path
from unittest.mock import patch

from pdfscan.rag import qdrant_index, graph, retrieval
from pdfscan.rag.benchmark_local.stratified import OUT
from pdfscan.rag.benchmark_local.protocol import atomic_json


def main():
    parents=json.loads((OUT/'parents.json').read_text());checked=[]
    for path in (OUT/'retrieval').glob('*.json'):
        r=json.loads(path.read_text());flat={k:v for k,v in r['raw'].items() if k not in ('gnn','graph')}
        def text(h):
            context=(parents.get(h.get('parent_chunk_id') or '') or h).get('text') or h.get('parent_text') or ''
            return (h.get('text') or '')+'\n'+context
        scores={}
        raw={h['unit_id']:h for k,hits in r['raw'].items() if k!='graph' for h in hits}
        for mode in ('VBN_RRF','VBN'):
            for h in r['modes'][mode]['rerank']:
                scores[text(raw[h['unit_id']])]=h['score']
        class Reranker:
            model_name='cached_real_BGE_scores'
            def score(self, query, texts):
                return [scores[t] for t in texts]
        for mode,policy in [('VBN_RRF','rrf'),('VBN','preserve_gnn')]:
            with patch.object(qdrant_index,'search',return_value=flat), \
                 patch.object(qdrant_index,'retrieve_units',return_value=parents), \
                 patch.object(graph,'search',return_value=r['raw']['gnn']):
                profile, evidence=retrieval.retrieve(r['question'],k=8,candidates=256,
                    methods=('vector','bm25','graph'),graph_backend='query_subgraph',
                    query_subgraph_config={'pool':128,'fusion_policy':policy},reranker=Reranker())
            assert [e.unit_id for e in evidence]==[e['unit_id'] for e in r['modes'][mode]['evidence']]
            assert profile.candidate_count==r['modes'][mode]['candidate_count']
            expected=r['modes'][mode]['fusion']['retained_channel_counts']
            actual=profile.candidate_selection['retained_channel_counts']
            assert actual['graph']==expected['gnn']
        checked.append(r['question'])
    assert len(checked)==30
    result=dict(status='passed',questions=30,policies=2,
        shared_pool_and_final_evidence_ids_match=True,new_llm_or_database_calls=0)
    atomic_json(OUT/'production-replay.json',result);print(json.dumps(result))


if __name__=='__main__':main()
