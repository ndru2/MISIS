"""Post-hoc language diagnostic; fixed existing translations, no model selection."""
from __future__ import annotations

from collections import Counter
import json
import shutil

import numpy as np
import torch

from full_corpus_search import RUN,AUDIT
from full_corpus_dataset import DATA
from full_corpus_experiment import targets,record
from pdfscan.rag.query_subgraph.full_corpus import Store,lines,checksum,write_json
from pdfscan.rag.query_subgraph.full_index import DiskCandidates,score_vectors
from pdfscan.rag.query_subgraph.model import FrozenText
from pdfscan.rag.query_subgraph.benchmark import baseline_result


def run():
    torch.set_num_threads(2)
    store=Store(RUN/'corpus.sqlite')
    previous=json.loads((AUDIT/'language_probe.json').read_text())
    tasks=[dict(id=r['id'],question=r['question_en'],group='regression50_en_language_diagnostic',mode='english_raw')
           for r in previous['rows']]
    gold=targets(store,tasks)
    cache=RUN/'language-probe-text.pt'
    if not cache.exists():shutil.copyfile(AUDIT/'language-probe-text.pt',cache)
    text=FrozenText(cache)
    q=text.vector(['query: '+t['question'] for t in tasks])
    scores=score_vectors(q.numpy(),np.load(RUN/'e5-base.npy',mmap_mode='r'))
    candidates=DiskCandidates(store);rows=[]
    for i,t in enumerate(tasks):
        result=baseline_result(torch.from_numpy(scores[i]),candidates)
        rows.append(record(t,result,gold[t['id']],'e5_raw_english_diagnostic',0))
    path=RUN/'language-probe-traces.jsonl'
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    qp=torch.load(RUN/'prepared-queries.pt',weights_only=True)['queries']
    inputs=[r for r in lines(DATA/'inputs.jsonl') if r['split']=='train' and qp[(r['id'],'auto')] is not None]
    positive={r['id']:r for r in lines(DATA/'gold.jsonl')}
    cross=Counter()
    for r in inputs:
        st=store.statement(positive[r['id']]['gold_sets'][0][0])
        cross[r['language']+'->'+st['lang']]+=1
    output=dict(scope='Post-hoc diagnosis on the same20 existing EN-source questions; fixed assistant translations from previous diagnostic, not new independent tasks.',
        method='Frozen E5 raw English query on the same full frame index; no Qwen calls or weight/threshold changes.',
        n=len(rows),hits={k:sum(r[k] for r in rows) for k in ('hit_at_1','hit_at_8','hit_at_128','hit_at_256')},
        training_question_to_source_language=dict(cross),
        previous_translation_artifact_sha256=checksum(AUDIT/'language_probe.json'),
        traces_sha256=checksum(path),
        limitations=['Translations were authored for earlier post-hoc diagnostics; this is not a validated production translation pipeline.',
            'Source language is inherited from Statement.lang; no new expert language annotation.',
            'This result is diagnostic only and does not change primary test/model choice.'])
    write_json(RUN/'language-probe.json',output);store.close();print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
