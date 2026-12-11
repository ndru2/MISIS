"""Versioned bounded validation retries; frozen networks and successful parses stay intact."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import time

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.subgraph_search.query import SCHEMA
from .augmentation import LocalJSON, EXPANSION_SCHEMA, check_conditions, enrich, parse_enriched


def run(source,out_dir):
    root,out=Path(source),Path(out_dir)
    if out.exists():raise ValueError('Choose a new repair directory')
    out.mkdir()
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Parent benchmark must be complete')
    for p in root.iterdir():
        if p.is_file() and (p.suffix=='.pt' or p.name in ('nodes.json','edges.json','lexicon.json',
                'lexicon-review.json','lexicon-generation.json','frozen-checkpoints.json')
                or p.name.endswith('-training.json') or p.name.endswith('-cost.json')):
            shutil.copyfile(p,out/p.name)
    shutil.copytree(root/'implementation',out/'implementation')
    manifest.update({'status':'running','parent_run':str(root),
        'parser_repair':'One explicit validation-feedback retry for lexical source spans and condition preservation; no gold or manual fallback',
        'checkpoints_frozen':True})
    save_json(out/'manifest.json',manifest)
    (out/'raw-parser').mkdir()
    for mode,path in (('enriched',root/'questions.json'),('raw',root/'raw-parser/questions.json')):
        records=json.loads(path.read_text());final=[];pending=[]
        for r in records:
            if r['status']=='ok':
                try:check_conditions(r['question'],r['query_graph'])
                except ValueError:r=dict(r,status='error',error='condition preservation')
            (final if r['status']=='ok' else pending).append(r)
        def retry(record):
            started=time.monotonic();exp_client=LocalJSON(EXPANSION_SCHEMA);client=LocalJSON(SCHEMA)
            expansion=record.get('expansion');graph=None;attempts=[]
            try:
                if mode=='raw':
                    expansion={'original_question':record['question'],'description':record['question'],'terms':[]}
                elif expansion is None:expansion=enrich(record['question'],exp_client)
                graph,attempts=parse_enriched(expansion,client)
                status,error='ok',None
            except Exception as exc:status,error='error',str(exc)[:300]
            return record|{'query_graph':graph,'expansion':expansion,'attempts':attempts,
                'status':status,'error':error,'parent_status':record['status'],'parent_error':record.get('error'),
                'seconds':record.get('seconds',0)+time.monotonic()-started,
                'retry_usage':exp_client.calls+client.calls,
                'expansion_attempts':getattr(exp_client,'expansion_attempts',[]),
                'condition_attempts':getattr(client,'condition_attempts',[])}
        with ThreadPoolExecutor(max_workers=2) as pool:
            for r in pool.map(retry,pending):
                final.append(r);print(f'{mode} repair {r["task_id"]} {r["status"]}',flush=True)
        target=out/'questions.json' if mode=='enriched' else out/'raw-parser/questions.json'
        save_json(target,final)
        prep_path=root/'preparation-manifest.json' if mode=='enriched' else root/'raw-parser/manifest.json'
        prep=json.loads(prep_path.read_text());prep.update({'errors':sum(r['status']!='ok' for r in final),
            'retry_records':len(pending),'successful_parses_reused':len(final)-len(pending),
            'parent_run':str(root),'bounded_validation_feedback_retry':True})
        save_json(out/'preparation-manifest.json' if mode=='enriched' else out/'raw-parser/manifest.json',prep)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();run(a.source,a.out)
