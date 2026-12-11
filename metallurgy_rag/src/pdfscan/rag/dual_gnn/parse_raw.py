"""Contemporaneous control: identical parser/input wrapper with no expansion hints."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.subgraph_search.query import SCHEMA
from .augmentation import LocalJSON, parse_enriched


def run(run_dir):
    root=Path(run_dir);out=root/'raw-parser';out.mkdir(exist_ok=True)
    # Original input records come from the source, not from successfully parsed subset.
    records=[]
    source=Path('reports/graph_search/subgraph_retrieval_v1')
    for split in ('test',):
        for r in json.loads((source/f'{split}-tasks.json').read_text()):
            records.append({k:r[k] for k in ('task_id','language','question')}|{'split':split})
    for line in Path('datasets/graph_annotation/pilot_v1/annotations.jsonl').read_text().splitlines():
        r=json.loads(line);records.append({'task_id':r['id'],'language':'ru','question':r['question'],'split':'pilot'})
    cache=out/'questions.json';results=json.loads(cache.read_text()) if cache.exists() else []
    validation=[r for r in results if r['split']=='validation']
    if validation:save_json(out/'unused-validation-preflight.json',validation)
    results=[r for r in results if r['split']!='validation']
    done={(r['split'],r['task_id'],r['language']) for r in results}
    def process(record):
        client=LocalJSON(SCHEMA);started=time.monotonic();graph=None;attempts=[]
        try:
            graph,attempts=parse_enriched({'original_question':record['question'],
                'description':record['question'],'terms':[]},client)
            status,error='ok',None
        except Exception as exc:status,error='error',str(exc)[:300]
        return record|{'query_graph':graph,'attempts':attempts,'status':status,'error':error,
                       'condition_attempts':getattr(client,'condition_attempts',[]),
                       'seconds':time.monotonic()-started,'usage':client.calls}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r in pool.map(process,[r for r in records if (r['split'],r['task_id'],r['language']) not in done]):
            results.append(r);save_json(cache,results)
            print(f'Raw control {len(results)}/{len(records)} {r["status"]}',flush=True)
    save_json(out/'manifest.json',{'status':'complete','records':len(results),
        'model':LocalJSON.model,'max_tokens':1000,'seed':2026,'temperature':0,
        'control':'Same parser, wrapper, validation and token budget; description=original, terms=[]'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    a=p.parse_args();run(a.run)
