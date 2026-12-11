"""Bounded native-Russian RAG audit with the frozen full paired-GAT index.

This is a separate experiment, not a change to the API's default backend.
Gold is read by selection, coverage diagnostics, grading and offline analysis only.
Retrieval receives the question alone; generation receives question and Evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from .protocol import atomic_json, context_text, digest, read_jsonl

RUN = Path('reports/graph_search/full_corpus_20261201_v1')
DATA = Path('datasets/retrieval_audit/full_corpus_20261201_v1/native50')
OUT = Path('reports/rag_full_gnn_20261201_v1')
INDEX = 'expanded-0-index.json'
MODES = {
    'N': ('gnn',),
    'VB256': ('vector', 'bm25'),
    'VBN': ('vector', 'bm25', 'gnn'),
    'VBG256': ('vector', 'bm25', 'graph'),
}


def native_case(task, label, original, source):
    """Reject translated or cross-language tasks before any model sees them."""
    from pdfscan.rag.query_subgraph.full_corpus import normalized
    if (task.get('language') != 'ru' or original.get('language') != 'ru'
            or original.get('is_translation') is not False
            or original.get('origin') != 'native_russian_source_not_translation'
            or original.get('source_dataset') != 'native_ru_corpus'
            or task['question'] != original['question']):
        raise ValueError('Only unmodified native Russian questions are allowed')
    if not all(re.search('[а-яё]', text, re.I) for text in
               (task['question'], label['sentence'], source['text'])):
        raise ValueError('Russian question, source sentence and source context required')
    if normalized(label['doc_id']) != normalized(original['doc_id']):
        raise ValueError('Question and known source document do not match')
    return dict(original, id=task['id'], dataset='native_ru_full_gnn',
                original_id=original['id'], question_key=digest(task['question']),
                oracle_context=source['text'], gold=label)


def prepare(out, size=20):
    from pdfscan.rag.query_subgraph.full_corpus import checksum, normalized
    tasks = read_jsonl(DATA/'inputs.jsonl')
    if not 1 <= size <= len(tasks):
        raise ValueError('Invalid subset size')
    gold = {r['id']: r for r in read_jsonl(DATA/'gold.jsonl')}
    originals = {r['id']: r for r in read_jsonl('outputs/metallurgy_qa_native_v1/answers_ru.jsonl')}
    sources = {r['source_id']: r for r in read_jsonl('outputs/metallurgy_qa_native_v1/reference_sources.jsonl')}
    # Existing order is source-round-robin with hash ordering within documents.
    # No retrieval results, answers or judgments are consulted to choose a subset.
    cases = [native_case(t, gold[t['id']], originals[t['id'].removeprefix('N50-')],
                        sources[originals[t['id'].removeprefix('N50-')]['source_id']])
             for t in tasks[:size]]
    db = sqlite3.connect(f'file:{RUN / "corpus.sqlite"}?mode=ro', uri=True)
    for c in cases:
        split = db.execute('SELECT split FROM documents WHERE id=?', (c['gold']['doc_id'],)).fetchone()
        if split != ('test',):
            raise ValueError('Evaluation source must belong to held-out test documents')
    db.close()
    selected = dict(size=size, ids=[c['id'] for c in cases],
        source_documents=len({normalized(c['doc_id']) for c in cases}),
        source_sentences=len({normalized(c['gold']['sentence']) for c in cases}),
        question_language='ru', source_language='ru', is_translation=False,
        ru_to_en_tasks=0, selection_uses_retrieval_results=False,
        selection='First20 (or explicit size) of frozen native50 source-round-robin order',
        original_inputs_sha256=checksum(DATA/'inputs.jsonl'),
        original_gold_sha256=checksum(DATA/'gold.jsonl'),
        ids_sha256=digest([c['id'] for c in cases]))
    path = out/'selection.json'
    if path.exists() and json.loads(path.read_text()) != selected:
        raise ValueError('Subset changed; use a different output directory')
    atomic_json(path, selected)
    # Labels and reference answers stay separate from the searchable input file.
    for name, rows in [('inputs.jsonl', [dict(id=c['id'], question=c['question'], language='ru') for c in cases]),
                       ('gold.jsonl', [dict(id=c['id'], gold=c['gold'],
                            reference_answer=c['reference_answer'], oracle_context=c['oracle_context']) for c in cases])]:
        target=out/name
        content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
        if target.exists() and target.read_text()!=content:
            raise ValueError('Frozen dataset changed: '+name)
        target.write_text(content)
    return cases


class ReadDriver:
    """Existing graph_core adapter, with explicit READ_ACCESS on every session."""
    def __init__(self, driver):
        self.driver = driver

    def session(self, **kwargs):
        from neo4j import READ_ACCESS
        return self.driver.session(**dict(kwargs, default_access_mode=READ_ACCESS))

    def close(self):
        self.driver.close()


class FullRetrieval:
    modes = MODES
    protected_channels = {}

    def __init__(self, out, calls):
        import torch
        from dotenv import load_dotenv
        from neo4j import GraphDatabase
        from pdfscan.rag import qdrant_index as qi
        from pdfscan.rag.rerank import CrossEncoderReranker
        from pdfscan.rag.query_subgraph.full_index import FullQuestionSubgraphSearch
        load_dotenv('.env')
        torch.set_num_threads(2)
        self.calls, self.out = calls, out
        self.client = qi._client(qi.DEFAULT_URL)
        self.vocab = qi.SparseVocab.load()
        self.driver = ReadDriver(GraphDatabase.driver(os.getenv('NEO4J_URI', 'bolt://127.0.0.1:7690'),
            auth=(os.getenv('NEO4J_USER','neo4j'),os.getenv('NEO4J_PASSWORD','neo4jpass')),
            connection_timeout=10,max_transaction_retry_time=10))
        self.reranker = CrossEncoderReranker(device='mps',max_length=512,batch_size=16)
        self.engine = FullQuestionSubgraphSearch(RUN,INDEX)
        # New question embeddings are kept in this run's memory, not written to training artifacts.
        self.engine.text.flush = lambda: None

    def neural(self, question):
        import torch
        from pdfscan.rag.query_subgraph.query import parse
        from pdfscan.rag.subgraph_search.query import SCHEMA
        from pdfscan.rag.query_subgraph.model import prepare_from_spec, spec
        from pdfscan.rag.query_subgraph.full_index import rank, score_vectors
        graph, expansion, attempts, usage = parse(question,self.engine.entries,
            llm=self.calls.client(SCHEMA,1400))
        data = prepare_from_spec(spec(graph,question=question),self.engine.text)
        with torch.inference_mode():
            scores={k:score_vectors(m.encode([data],k).numpy(),self.engine.vectors[k])[0]
                    for k,m in self.engine.models.items()}
        result=rank(scores,self.engine.store,pool=128)
        result.update(query_graph=graph,expansion=expansion,parser_attempts=attempts,
                      parser_usage=usage,index_manifest=INDEX,
                      checkpoint=self.engine.manifest['name'],full_index=True)
        hits=[]
        for entry in result['candidate_evidence']:
            fact=entry['statement'];page=fact.get('page')
            hits.append(dict(unit_id='kg:'+fact['uid'],unit_type='graph_statement',
                doc_id=fact.get('doc_id'),text=fact.get('text') or fact.get('sentence') or '',
                pages=[int(page)] if str(page).isdigit() else [],score=entry['score'],
                graph=dict(backend='query_subgraph',execution_mode='offline_full_question_subgraph_index',
                    index_manifest=INDEX,checkpoint=result['checkpoint'],match_channels=entry['channels'],
                    matched_subgraphs=entry['subgraphs'],scientific_sufficiency_verified=False,
                    constraints_status='unverified' if graph.get('constraints') else 'none_declared')))
        return hits,result

    def search(self, question):
        from qdrant_client import models
        from pdfscan.rag import qdrant_index as qi, graph
        from pdfscan.rag.normalize import normalize_query
        from pdfscan.rag.retrieval import route_query, select_candidate_pool, _structured, Evidence
        from .run import selected_rankings, rerank_key, score_unique, E5
        import torch
        started=time.monotonic();query=normalize_query(question);profile=route_query(query)
        raw={};cost={}
        dense=qi._encode([query],E5,is_query=True)[0][0]
        channels={qi.VECTOR_NAMES[k]:dense for k in profile.vector_kinds}
        ids,values=self.vocab.encode(qi.domain_tokenize(query))
        channels['bm25']=models.SparseVector(indices=ids,values=values)
        for name,vector in channels.items():
            begin=time.monotonic()
            response=self.client.query_points(collection_name=qi.DEFAULT_COLLECTION,using=name,
                query=vector,query_filter=qi._filter(profile.filters),limit=256,with_payload=True)
            raw[name]=[dict(p.payload or {},score=float(p.score)) for p in response.points]
            cost[name]=time.monotonic()-begin
        begin=time.monotonic()
        raw['graph']=graph.search(query,candidates=256,driver=self.driver)
        cost['graph']=time.monotonic()-begin
        begin=time.monotonic();raw['gnn'],trace=self.neural(query);cost['gnn']=time.monotonic()-begin
        pools={};fusion={}
        for mode,methods in self.modes.items():
            rankings=selected_rankings(raw,methods)
            pools[mode],fusion[mode]=select_candidate_pool(rankings,256,
                protected_channels=self.protected_channels.get(mode,()))
        union={rerank_key(h):h for pool in pools.values() for h in pool}
        parents=qi.retrieve_units(list({h['parent_chunk_id'] for h in union.values() if h.get('parent_chunk_id')}),client=self.client)
        contexts={key:(parents.get(h.get('parent_chunk_id') or '') or h).get('text') or h.get('parent_text') or ''
                  for key,h in union.items()}
        keys=list(union);texts=[(union[key].get('text') or '')+'\n'+contexts[key] for key in keys]
        begin=time.monotonic();values,nunique=score_unique(self.reranker,question,texts)
        if self.reranker._failed:raise RuntimeError('Cross-encoder failed; fallback forbidden')
        cost['reranker_union']=time.monotonic()-begin
        relevance=dict(zip(keys,values))
        tokenizer=self.reranker._model.tokenizer
        token_lengths=[len(tokenizer(question,text,add_special_tokens=True,truncation=False)['input_ids']) for text in texts]
        lengths=dict(zip(keys,token_lengths))
        if torch.backends.mps.is_available():torch.mps.empty_cache()
        modes={}
        for mode,pool in pools.items():
            ordered=sorted(pool,key=lambda h:relevance[rerank_key(h)],reverse=True)
            accepted=[h for h in ordered if relevance[rerank_key(h)]>=.55][:8]
            evidence=[]
            for h in accepted:
                key=rerank_key(h)
                evidence.append(asdict(Evidence(unit_id=h['unit_id'],unit_type=h.get('unit_type') or 'chunk',
                    text=h.get('text') or '',context=contexts[key],parent_chunk_id=h.get('parent_chunk_id'),
                    document_id=h.get('doc_id'),pages=tuple(h.get('pages') or []),score=float(h['score']),
                    retrieval_channels=tuple(h.get('retrieval_channels',[])),structured=_structured(h),
                    relevance_score=round(float(relevance[key]),6))))
            modes[mode]=dict(candidate_count=len(pool),candidate_ids=[h['unit_id'] for h in pool],
                candidate_documents=[h.get('doc_id') for h in pool],evidence=evidence,
                context=context_text(evidence),backend_errors={},fusion=fusion[mode],
                rerank=[dict(unit_id=h['unit_id'],doc_id=h.get('doc_id'),score=float(relevance[rerank_key(h)]),
                    input_tokens=lengths[rerank_key(h)],input_truncated=lengths[rerank_key(h)]>512,
                    disposition='selected' if h in accepted else 'below_threshold' if relevance[rerank_key(h)]<.55 else 'outside_top8')
                    for h in ordered])
        return dict(question=question,search_query=query,router=asdict(profile),raw=raw,modes=modes,
            channel_counts={k:len(v) for k,v in raw.items()},gnn_trace=trace,costs_seconds=cost,
            seconds=time.monotonic()-started,reranker_pairs=len(union),reranker_unique_pairs=nunique,
            errors={},index_manifest=INDEX)

    def coverage(self,cases):
        """Gold-aware availability check; never feeds the search or generator."""
        from qdrant_client import models
        from pdfscan.rag import qdrant_index as qi
        from pdfscan.rag.query_subgraph.full_corpus import normalized
        result=[]
        for c in cases:
            doc=c['doc_id']
            filt=models.Filter(must=[models.FieldCondition(key='doc_id',match=models.MatchValue(value=doc))])
            count=self.client.count(qi.DEFAULT_COLLECTION,count_filter=filt,exact=True).count
            # Normalized graph and Qdrant document IDs can differ only by Unicode composition.
            if not count and doc!=c['gold']['doc_id']:
                filt=models.Filter(must=[models.FieldCondition(key='doc_id',match=models.MatchValue(value=c['gold']['doc_id']))])
                count=self.client.count(qi.DEFAULT_COLLECTION,count_filter=filt,exact=True).count
            known=False;offset=None
            while count and not known:
                points,offset=self.client.scroll(qi.DEFAULT_COLLECTION,scroll_filter=filt,limit=256,
                    offset=offset,with_payload=True,with_vectors=False)
                needle=normalized(c['gold']['sentence'])
                known=any(needle in normalized(' '.join(str((p.payload or {}).get(k) or '') for k in ('text','parent_text')))
                          for p in points)
                if offset is None:break
            result.append(dict(id=c['id'],qdrant_document_points=count,qdrant_source_sentence_present=known,
                               gnn_known_source_present=all(self.engine.store.statement(uid) for uid in c['gold']['source_statement_uids'])))
        return result

    def close(self):
        self.engine.close();self.driver.close();self.client.close()


def main():
    import httpx
    from .run import LocalCalls,process_case
    from pdfscan.rag.query_subgraph.full_corpus import checksum
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--size',type=int,default=20)
    p.add_argument('--stage',choices=['prepare','retrieval','answers','all'],default='all')
    args=p.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True)
    cases=prepare(out,args.size)
    if args.stage=='prepare':
        print(json.dumps(json.loads((out/'selection.json').read_text()),ensure_ascii=False));return
    tags=httpx.get('http://127.0.0.1:11434/api/tags',timeout=15).json()
    model=next(m for m in tags['models'] if m['name']=='qwen3:8b')
    config=dict(version=1,run=str(RUN),index_manifest=INDEX,index_sha256=checksum(RUN/INDEX),
        checkpoint_sha256=json.loads((RUN/INDEX).read_text())['checkpoint_sha256'],
        model=model['name'],model_digest=model['digest'],seed=2026,modes=MODES,
        pool_per_gnn_head=128,shared_candidate_budget=256,top_k=8,
        reranker='BAAI/bge-reranker-v2-m3',reranker_threshold=.55,reranker_max_length=512,
        context_chars=10000,per_evidence_chars=1600,adaptive_coverage_loop=False,
        oracle=True,question_translation=False,parser='question to graph, not language translation',
        generator_protocol_sha256=checksum(Path(__file__).with_name('protocol.py')),
        runner_sha256=checksum(Path(__file__)),baseline_runner_sha256=checksum(Path(__file__).with_name('run.py')),
        selection_sha256=checksum(out/'selection.json'))
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=json.loads(json.dumps(config)):
        raise ValueError('Experiment configuration changed; use a different output directory')
    atomic_json(out/'config.json',config)
    calls=LocalCalls(out,model['digest'])
    if args.stage in ('all','retrieval'):
        engine=FullRetrieval(out,calls)
        try:
            if not (out/'coverage.json').exists():atomic_json(out/'coverage.json',engine.coverage(cases))
            for i,c in enumerate(cases,1):
                path=out/'retrieval'/(c['question_key']+'.json')
                if not path.exists():atomic_json(path,engine.search(c['question']))
                print(json.dumps(dict(stage='retrieval',done=i,total=len(cases),id=c['id']),ensure_ascii=False),flush=True)
                atomic_json(out/'status.json',dict(stage='retrieval',done=i,total=len(cases),id=c['id']))
        finally:engine.close()
    if args.stage in ('all','answers'):
        for i,c in enumerate(cases,1):
            r=json.loads((out/'retrieval'/(c['question_key']+'.json')).read_text())
            process_case(c,r,calls,out,oracle=True)
            print(json.dumps(dict(stage='answers',done=i,total=len(cases),id=c['id']),ensure_ascii=False),flush=True)
            atomic_json(out/'status.json',dict(stage='answers',done=i,total=len(cases),id=c['id']))
    calls.db.close()


if __name__=='__main__':main()
