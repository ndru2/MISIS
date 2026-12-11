"""Original graph_core expansion/scoring on the full read-only snapshot.

Lexical seed adapter is the same explicit substring adapter as the earlier
diagnostic, not an emulation of Neo4j Alias/fulltext. No BFS substitution.
"""
from __future__ import annotations

import json
import time

from full_corpus_search import ROOT,RUN
from full_corpus_dataset import DATA
from full_corpus_experiment import record,targets
from pdfscan.rag import graph_core
from pdfscan.rag.query_subgraph.full_corpus import Store,lines,unpack,write_json,checksum
from pdfscan.rag.subgraph_search.benchmark import ExpansionSession


class FullExpansion(ExpansionSession):
    def __init__(self,store):
        self.store=store
        self.nodes={identity:unpack(blob) for identity,blob in store.db.execute('SELECT id,payload FROM nodes')}
        self.relations={}
        for source,predicate,target,blob in store.db.execute('SELECT source,predicate,target,payload FROM relations'):
            r=unpack(blob);r['count']=r.get('count') or 0
            self.relations[(source,predicate,target)]=r
        self.edges_read=self.statements_read=self.enumerated_relations=0

    def run(self,cypher,**params):
        if cypher==graph_core.CYPHER_STATEMENTS:
            rows=[]
            for identity in params['keys']:
                values=self.store.db.execute('''SELECT payload FROM statements
                    WHERE source=? AND predicate=? AND target=? ORDER BY uid LIMIT ?''',
                    (identity['from'],identity['predicate'],identity['to'],params['per_rel_fetch'])).fetchall()
                self.statements_read+=len(values)
                rows.extend(dict(unpack(r[0]),**identity) for r in values)
            return rows
        self.enumerated_relations+=len(self.relations)*(len(params['ids']) if cypher==graph_core.CYPHER_NEIGHBOURS else 1)
        return super().run(cypher,**params)


def run():
    store=Store(RUN/'corpus.sqlite');engine=FullExpansion(store)
    tasks=[dict(r,group='synthetic_'+r['split'],mode='auto') for r in lines(DATA/'inputs.jsonl') if r['split']!='train']
    tasks += [dict(r,group='native50_new_test_ru',mode='auto') for r in lines(DATA/'native50/inputs.jsonl')]
    tasks += [dict(r,group='regression50',mode='auto') for r in lines(
        ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/inputs.jsonl')]
    gold=targets(store,tasks);rows=[];start=time.monotonic()
    for i,t in enumerate(tasks):
        engine.enumerated_relations=0
        seconds=time.monotonic();facts,cost=engine.search(t['question'],k=256)
        cost.update(seconds=time.monotonic()-seconds,relations_enumerated=engine.enumerated_relations,
            note='Original graph_core expand/statements_for/score_path; substring seed adapter, depth1/path40/per_REL3; full REL graph.')
        rows.append(record(t,dict(candidate_evidence=[dict(statement=s) for s in facts],cost=cost),gold[t['id']],'old_graph_core',0))
        if (i+1)%10==0:print(json.dumps(dict(stage='graph_core',done=i+1,total=len(tasks))),flush=True)
    path=RUN/'graph-core-traces.jsonl'
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    write_json(RUN/'graph-core-evaluation.json',dict(status='complete',rows=len(rows),seconds=time.monotonic()-start,
        traces_sha256=checksum(path),limitations=['Substring seed adapter matches previous diagnostic, not live Neo4j Alias/fulltext.',
        'Output cutoffs do not equal database/read/vector preprocessing budgets.']))
    store.close()


if __name__=='__main__':run()
