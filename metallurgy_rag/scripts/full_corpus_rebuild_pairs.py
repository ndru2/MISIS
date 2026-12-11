"""Rebuild only corpus-derived connected pairs; singleton row IDs stay frozen.

Unknown extraction placeholders do not establish entity identity or connectivity.
No input questions or gold are read. Unused frozen text cache entries may remain.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import heapq
import json

from full_corpus_search import RUN
from pdfscan.rag.query_subgraph.corpus import key,merge_graphs
from pdfscan.rag.query_subgraph.full_corpus import Store,unpack,write_json,checksum


def run():
    store=Store(RUN/'corpus.sqlite')
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('intfloat/multilingual-e5-base',local_files_only=True)
    manifest=json.loads((RUN/'corpus.json').read_text());singles=manifest['counts']['singletons']
    store.db.execute('DELETE FROM candidates WHERE rowid>?',(singles,));store.db.commit()
    docs=[dict(doc_id=d,family=f,split=s) for d,f,s in store.db.execute('SELECT id,family,split FROM documents ORDER BY id')]
    total=0
    for d in docs:
        groups=defaultdict(list)
        for rowid,ublob in store.db.execute('SELECT rowid,uids FROM candidates WHERE doc=?',(d['doc_id'],)):
            st=store.statement(unpack(ublob)[0]);groups[st['sentence_uid'] or st['uid']].append(rowid)
        heap=[]
        for group in groups.values():
            if len(group)<2:continue
            cs=sorted([store.candidate(i) for i in group],key=lambda c:c['id'])
            for a,b in combinations(cs,2):
                if not ({n['label'] for n in a['graph']['nodes'] if not n.get('variable')} &
                        {n['label'] for n in b['graph']['nodes'] if not n.get('variable')}):continue
                cid=key([a['id'],b['id']]);value=(-int(cid,16),cid,a['id'],b['id'])
                if len(heap)<120:heapq.heappush(heap,value)
                elif value>heap[0]:heapq.heapreplace(heap,value)
        for _,cid,a,b in sorted(heap,key=lambda x:x[1]):
            ca,cb=[store.candidate(store.db.execute('SELECT rowid FROM candidates WHERE id=?',(v,)).fetchone()[0]) for v in (a,b)]
            store.add_candidate(dict(id=cid,graph=merge_graphs([ca['graph'],cb['graph']]),
                statements=ca['statements']+cb['statements'],**d));total+=1
        # A concurrent resumed encoder uses exact lengths; publish new texts
        # together with their lengths in the same transaction.
        rows=store.db.execute('SELECT rowid,text FROM texts WHERE tokens IS NULL').fetchall()
        if rows:
            lengths=tokenizer([r[1] for r in rows],truncation=False,return_length=True)['length']
            store.db.executemany('UPDATE texts SET tokens=? WHERE rowid=?',zip(lengths,[r[0] for r in rows]))
        store.db.commit()
    manifest['counts']['pairs']=total
    manifest['counts']['texts']=store.db.execute('SELECT count(*) FROM texts').fetchone()[0]
    manifest['documents']=[dict(doc_id=d,family=f,split=s,candidates=n) for d,f,s,n in
        store.db.execute('SELECT doc,family,split,count(*) FROM candidates GROUP BY doc ORDER BY doc')]
    manifest['connectivity']='A pair must share an exact non-variable rendered name. Case-sensitive scientific identifiers and unresolved slots remain distinct.'
    manifest['text_cache_note']='May retain unused frozen text entries from pair-construction verification; no learned vocabulary or gold access.'
    manifest['pair_builder_sha256']=checksum(__file__)
    write_json(RUN/'corpus.json',manifest);store.close()
    print(json.dumps(dict(status='complete',singletons=singles,pairs=total)),flush=True)


if __name__=='__main__':run()
