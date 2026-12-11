"""Apply one fixed local reranker to the same union of compared first-filter pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
import time

import torch

from pdfscan.rag.graph_core import render_slot
from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.rerank import CrossEncoderReranker


def run(run_dir):
    root=Path(run_dir);torch.set_num_threads(2)
    tasks=[r for r in json.loads((root/'evaluation-inputs.json').read_text()) if r['split']=='pilot']
    gold={r['id']:r for r in json.loads((root/'evaluation-gold.json').read_text())}
    candidates=json.loads((root/'candidates.json').read_text())
    statements={s['uid']:s for c in candidates for s in c['statements']}
    files={'paired_gat':'pilot_parsed-paired_gat-0-traces.json',
           'e5_frames':'pilot_parsed-e5_frames-0-traces.json',
           'e5_heads':'pilot_parsed-e5_heads-0-traces.json',
           'old_graph_core':'pilot-old_graph_core-traces.json'}
    traces={m:{r['id']:r for r in json.loads((root/f).read_text())} for m,f in files.items()}
    reranker=CrossEncoderReranker(max_length=512,batch_size=8,device='cpu')
    cache_path=root/'reranker-cache.json';cache=json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows=[]
    for task in tasks:
        started=time.monotonic();i=task['id'];pools={m:traces[m][i]['union_uids'][:256] for m in traces}
        union=list(dict.fromkeys(u for pool in pools.values() for u in pool))
        values=cache.setdefault(i,{})
        missing=[u for u in union if u not in values]
        if missing:
            texts=[]
            for uid in missing:
                s=statements[uid]
                focus=' | '.join(render_slot(s.get(role+'_frame')) or s.get(role+'_text') or s.get('predicate','')
                                  for role in ('subject','predicate','object'))
                texts.append((s.get('sentence') or '')+'\nStatement: '+focus)
            scores=reranker.score(task['question'],texts)
            if reranker._failed:raise RuntimeError('Required local BGE reranker unavailable; lexical fallback forbidden in benchmark')
            values.update(zip(missing,map(float,scores)));save_json(cache_path,cache)
        sets=[set(g) for g in gold[i]['gold_sets']]
        for method,pool in pools.items():
            ranked=sorted(pool,key=lambda u:-values[u]);found=set(ranked[:8])
            rows.append({'id':i,'method':method,'reranked_uids':ranked[:8],
                'known_success_at_8':any(g<=found for g in sets),
                'known_recall_at_8':max(len(g&found)/len(g) for g in sets),
                'first_filter_size':len(pool),'first_filter_known_success':any(g<=set(pool) for g in sets),
                'question_union_scored':len(union),'question_seconds':time.monotonic()-started})
        save_json(root/'reranker-traces.json',rows)
        print(f'Reranked {i}: {len(union)} unique source records across all methods',flush=True)
    results=[{'method':m,'questions':len(tasks),'known_success_at_8':mean(r['known_success_at_8'] for r in rows if r['method']==m),
              'known_recall_at_8':mean(r['known_recall_at_8'] for r in rows if r['method']==m)} for m in files]
    save_json(root/'reranker-results.json',{'model':reranker.model_name,'max_length':512,'batch_size':8,
        'device':'cpu','threshold':None,'lexical_fallback':False,'scope':'known UID diagnostic on inspected pilot; not answer truth',
        'results':results})
    for r in results:print(json.dumps(r),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    a=p.parse_args();run(a.run)
