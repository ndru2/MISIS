"""Actual graph_core.search with Alias/fulltext seeds on the existing database.

Only READ_ACCESS; start the existing stopped container temporarily, restore its
initial state in finally. No compose/up/restore/index creation or database edits.
"""
from __future__ import annotations

import json
import subprocess
import time

from dotenv import dotenv_values
from neo4j import GraphDatabase,READ_ACCESS

from full_corpus_search import ROOT,RUN
from full_corpus_dataset import DATA
from full_corpus_experiment import record,targets
from pdfscan.rag import graph_core
from pdfscan.rag.query_subgraph.full_corpus import Store,lines,write_json,checksum

CONTAINER='metallurgy_rag-neo4j-1'


class CountSession:
    def __init__(self,session):self.session=session;self.calls=[]
    def run(self,cypher,**params):
        started=time.monotonic();rows=[dict(r) for r in self.session.run(cypher,**params)]
        self.calls.append(dict(query_kind=('seed_exact' if cypher==graph_core.CYPHER_SEED_EXACT else
            'seed_fulltext' if cypher==graph_core.CYPHER_SEED_FULLTEXT else
            'statements' if cypher==graph_core.CYPHER_STATEMENTS else
            'neighbours' if cypher==graph_core.CYPHER_NEIGHBOURS else 'seed_pairs'),
            returned_records=len(rows),seconds=time.monotonic()-started))
        return rows


def run():
    # Avoid competing for memory with corpus E5 encoding.
    while not (RUN/'features.json').exists():time.sleep(30)
    initial=subprocess.check_output(['docker','inspect','--format','{{.State.Running}}',CONTAINER],text=True).strip()
    started_container=initial!='true'
    if started_container:subprocess.run(['docker','start',CONTAINER],check=True,capture_output=True)
    try:
        cfg=dotenv_values(ROOT/'.env')
        driver=GraphDatabase.driver('bolt://127.0.0.1:7690',auth=(cfg.get('NEO4J_USER') or 'neo4j',
            cfg.get('NEO4J_PASSWORD') or 'neo4jpass'))
        for attempt in range(30):
            try:driver.verify_connectivity();break
            except Exception:
                if attempt==29:raise
                time.sleep(2)
        store=Store(RUN/'corpus.sqlite')
        tasks=[dict(r,group='synthetic_'+r['split'],mode='auto') for r in lines(DATA/'inputs.jsonl') if r['split']!='train']
        tasks += [dict(r,group='native50_new_test_ru',mode='auto') for r in lines(DATA/'native50/inputs.jsonl')]
        tasks += [dict(r,group='regression50',mode='auto') for r in lines(
            ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/inputs.jsonl')]
        gold=targets(store,tasks);rows=[];start=time.monotonic()
        with driver.session(database=cfg.get('NEO4J_DATABASE') or 'neo4j',default_access_mode=READ_ACCESS) as session:
            counts=dict(session.run('MATCH (n) RETURN labels(n)[0],count(*)').values())
            if counts['Statement']!=554919:raise ValueError('Live source changed since full export')
            for i,t in enumerate(tasks):
                adapter=CountSession(session);seconds=time.monotonic()
                paths,seeds,forms=graph_core.search(adapter,t['question'],depth=1,paths_limit=40,use_vector=False)
                unique={}
                for p in paths:
                    for st in p['facts']:unique.setdefault(st['uid'],st)
                cost=dict(seconds=time.monotonic()-seconds,queries=adapter.calls,
                    seeds=[s['id'] for s in seeds],forms=forms,returned_paths=len(paths),
                    statement_rows_returned=sum(c['returned_records'] for c in adapter.calls if c['query_kind']=='statements'),
                    note='Actual graph_core.search; actual Alias/fulltext; depth1 paths40, per_REL3; returned records do not measure internal DB scans.')
                rows.append(record(t,dict(candidate_evidence=[dict(statement=s) for s in list(unique.values())[:256]],cost=cost),
                    gold[t['id']],'live_graph_core',0))
                if (i+1)%10==0:print(json.dumps(dict(stage='live_graph_core',done=i+1,total=len(tasks))),flush=True)
        path=RUN/'live-graph-core-traces.jsonl'
        path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
        write_json(RUN/'live-graph-core-evaluation.json',dict(status='complete',rows=len(rows),
            seconds=time.monotonic()-start,traces_sha256=checksum(path),database_counts=counts,
            database_access='READ_ACCESS',database_mutations=False,
            limitations=['Output cutoffs do not equal database/read/vector preprocessing budgets.',
                'Neo4j Statement LIMIT8 order is the existing implementation, not controlled by gold UID.']))
        store.close();driver.close()
    finally:
        if started_container:
            subprocess.run(['docker','stop',CONTAINER],check=True,capture_output=True)


if __name__=='__main__':run()
