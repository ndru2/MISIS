"""Prepare query/source pairs before training; source-family split precedes variants."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

from pdfscan.rag.learned_graph.data import save_json
from .corpus import build_index,natural_pairs
from .query import lexical_entries,parse


def run(out_dir,corpus,lexicon,reuse_parser=None):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    documents=json.loads(Path(corpus).read_text())
    if not (out/'candidates.json').exists():
        candidates=build_index(documents)
        save_json(out/'candidates.json',candidates)
        inputs,gold=natural_pairs(candidates,per_family=3)
        # Keep one base question per validation/test family, with both variants.
        first={}
        for r in inputs:
            if r['split'] in ('validation','test'):first.setdefault(r['family'],r['origin_group'])
        inputs=[r for r in inputs if r['split']=='train' or r['origin_group']==first[r['family']]]
        ids={r['id'] for r in inputs};gold=[r for r in gold if r['id'] in ids]
        save_json(out/'inputs.json',inputs);save_json(out/'gold.json',gold)
        shutil.copyfile(lexicon,out/'lexicon.json')
        source=out/'source-documents.json';shutil.copyfile(corpus,source)
    inputs=json.loads((out/'inputs.json').read_text())
    records=[r for r in inputs if r['id'].endswith('-0')]
    for line in Path('datasets/graph_annotation/pilot_v1/annotations.jsonl').read_text().splitlines():
        r=json.loads(line);records.append({'id':r['id'],'question':r['question'],'split':'pilot'})
    entries=lexical_entries(json.loads((out/'lexicon.json').read_text()))
    cache=out/'parsed.json';results=json.loads(cache.read_text()) if cache.exists() else []
    if reuse_parser and not results:
        expected={r['id']:r['question'] for r in records}
        results=[r for r in json.loads(Path(reuse_parser).read_text())
                 if r['status']=='ok' and expected.get(r['id'])==r['question']]
    done={r['id'] for r in results}
    def process(record):
        started=time.monotonic()
        try:
            g,e,attempts,usage=parse(record['question'],entries)
            value={'graph':g,'expansion':e,'attempts':attempts,'usage':usage,'status':'ok'}
        except Exception as exc:value={'graph':None,'status':'error','error':type(exc).__name__+': '+str(exc)[:350]}
        return {k:record[k] for k in ('id','question','split')}|value|{'seconds':time.monotonic()-started}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for r in pool.map(process,[r for r in records if r['id'] not in done]):
            results.append(r);save_json(cache,results)
            print(f'Question/source parsing {len(results)}/{len(records)} {r["split"]} {r["status"]}',flush=True)
    save_json(out/'preparation.json',{'status':'complete','corpus_sha256':sha256(Path(corpus).read_bytes()).hexdigest(),
        'lexicon_sha256':sha256((out/'lexicon.json').read_bytes()).hexdigest(),
        'input_counts':{s:sum(r['split']==s for r in inputs) for s in ('train','validation','test')},
        'base_parse_count':len(records),'errors':sum(r['status']!='ok' for r in results),
        'model':'qwen3:8b','endpoint':'localhost Ollama','seed':2026,'temperature':0,
        'max_tokens':1400,'question_expansion':'reviewed train-only synonyms; no LLM rewrite',
        'query_graphs':'LLM receives question and dictionary hints only, no source/gold',
        'labels':'constructed weak question/source positives; all unknown candidates excluded from supervised loss',
        'variant_parser':'same parsed graph for controlled equivalent template variants; question embedding computed per variant'})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--corpus',default='reports/graph_search/subgraph_pipeline_final_v1/documents.json')
    p.add_argument('--lexicon',default='reports/graph_search/dual_gnn_v2/lexicon.json')
    p.add_argument('--reuse-parser')
    a=p.parse_args();run(a.out,a.corpus,a.lexicon,a.reuse_parser)
