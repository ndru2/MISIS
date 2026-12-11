"""Post-run integrity and coverage checks; no setting or model selection."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
import torch

from full_corpus_search import ROOT,RUN,OLD,EXPORT
from full_corpus_dataset import DATA
from pdfscan.rag.query_subgraph.full_corpus import Store,lines,unpack,checksum,write_json
from pdfscan.rag.query_subgraph.full_index import mapping_checksum
from pdfscan.rag.query_subgraph.model import load


def run():
    assert json.loads((RUN/'experiment.json').read_text())['status']=='complete'
    for data in (DATA,DATA/'native50'):
        manifest=json.loads((data/'manifest.json').read_text())
        for name,value in manifest['files'].items():assert checksum(data/name)==value
    old_frozen=json.loads((ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/manifest.json').read_text())
    for name,value in old_frozen['checkpoints'].items():assert checksum(OLD/name)==value
    store=Store(RUN/'corpus.sqlite');corpus=json.loads((RUN/'corpus.json').read_text())
    candidate_count=corpus['counts']['singletons']+corpus['counts']['pairs']
    assert store.db.execute('SELECT count(*) FROM statements').fetchone()[0]==554919
    assert store.db.execute('SELECT count(*) FROM candidates').fetchone()[0]==candidate_count
    assert store.db.execute('SELECT count(DISTINCT doc) FROM statements').fetchone()[0]==289
    assert store.db.execute('SELECT count(*) FROM texts WHERE vector IS NULL').fetchone()[0]==0
    mapping=mapping_checksum(store);indices={}
    for name in ('frozen-0','expanded-0'):
        meta=json.loads((RUN/(name+'-index.json')).read_text())
        assert meta['mapping_sha256']==mapping and meta['status']=='complete'
        indices[name]={}
        for kind,item in meta['vectors'].items():
            path=RUN/item['filename'];assert checksum(path)==item['sha256']
            array=np.load(path,mmap_mode='r');assert array.shape==(candidate_count,768)
            sample=np.array(array[np.linspace(0,len(array)-1,4096,dtype=int)])
            assert np.isfinite(sample).all()
            norms=np.linalg.norm(sample,axis=1);assert np.max(np.abs(norms-1))<2e-6
            indices[name][kind]=dict(shape=list(array.shape),sampled_norm_min=float(norms.min()),sampled_norm_max=float(norms.max()))
    delta={}
    for seed in (0,1,2):
        old,_=load(OLD/f'paired_gat-{seed}.pt');new,_=load(RUN/f'expanded-{seed}.pt')
        values={k:float(sum((old[k].state_dict()[n]-v).square().sum() for n,v in new[k].state_dict().items()).sqrt()) for k in old}
        assert all(v>0 for v in values.values());delta[str(seed)]=values
    inputs=list(lines(DATA/'inputs.jsonl'));gold={r['id']:r for r in lines(DATA/'gold.jsonl')}
    qp=torch.load(RUN/'prepared-queries.pt',weights_only=True)['queries']
    train=[r for r in inputs if r['split']=='train' and qp[(r['id'],'auto')] is not None];train_docs=set();train_uids=set()
    for r in train:
        c=store.candidate(gold[r['id']]['positive_rowid'])
        assert c['split']=='train' and c['family']==r['family']
        train_docs.add(c['doc_id']);train_uids.update(s['uid'] for s in c['statements'])
        for st in c['statements']:
            sentence_hash,signature=store.db.execute('SELECT sentence_hash,signature FROM statements WHERE uid=?',
                                                       (st['uid'],)).fetchone()
            for column,value in [('sentence_hash',sentence_hash),('signature',signature)]:
                overlap=store.db.execute(f'''SELECT 1 FROM statements s JOIN documents d ON s.doc=d.id
                    WHERE s.{column}=? AND d.split<>'train' LIMIT 1''',(value,)).fetchone()
                assert overlap is None,'Held-out source content in training positive'
        # Every training target is absent from the model input specification.
        for uid in gold[r['id']]['gold_sets'][0]:assert uid not in json.dumps(r,ensure_ascii=False)
    scopes={split:{r['family'] for r in inputs if r['split']==split} for split in ('train','validation','test')}
    assert not scopes['train']&(scopes['validation']|scopes['test'])
    requests=0
    for name in ('parsed.jsonl','native50-parsed.jsonl'):
        for row in lines(RUN/name):
            for call in row['calls']:
                serialized=json.dumps(call['request'],ensure_ascii=False)
                assert not re.search(r'D\d{4}:P\d{4}:B\d{3}:U\d+:S\d+',serialized)
                requests+=1
    specs=json.loads((RUN/'query-specs.json').read_text())
    assert all(not re.search(r'D\d{4}:P\d{4}:B\d{3}:U\d+:S\d+',json.dumps(s['spec'],ensure_ascii=False)) for s in specs)
    # Pair connectivity / unknown-slot identity are also covered by focused tests.
    value=dict(status='passed',mapping_sha256=mapping,retained_indices=indices,
        e5_base_sha256=checksum(RUN/'e5-base.npy'),
        checkpoint_weight_change_l2=delta,original_checkpoints_unchanged=True,
        frozen_dataset_hashes_unchanged=True,indexed_statements=554919,indexed_documents=289,
        indexed_subgraphs=candidate_count,train_candidate_documents=len(train_docs),train_positive_statements=len(train_uids),
        train_available_document_families=store.db.execute("SELECT count(DISTINCT family) FROM candidates WHERE split='train'").fetchone()[0],
        llm_requests_checked=requests,query_specs_checked=len(specs),
        gold_uid_not_in_model_specs=True,source_family_split_verified=True,
        train_sentence_and_frame_overlap_with_heldout=0,
        database_access='Read-only export/control; separately verify container restored stopped.',
        notes=['Numerical norms are checked at 4096 deterministic rows per retained channel; SHA256 covers complete files.',
            'No claim of complete scientific relevance annotation or complete-answer sufficiency.'])
    write_json(RUN/'verification.json',value);store.close()
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
