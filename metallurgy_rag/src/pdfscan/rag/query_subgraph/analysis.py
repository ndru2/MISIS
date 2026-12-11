"""Controlled source-head/frame baseline, provenance audit and paired diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
from statistics import mean,pstdev
import subprocess

import torch

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.learned_graph.own_data import sentence_hash
from pdfscan.rag.subgraph_search.query import predicate_label
from .benchmark import baseline_result,summary
from .model import FrozenText,load,spec
from .query import attach_hints,expand,lexical_entries
from .search import metrics


def bootstrap(left,right,metric='union_success_at_8'):
    def grouped(rows):
        values=defaultdict(list)
        for r in rows:values[(r['family'],r['origin_group'])].append(float(r[metric]))
        return {k:mean(v) for k,v in values.items()}
    a,b=grouped(left),grouped(right)
    if a.keys()!=b.keys():raise ValueError('Compared task groups differ')
    differences=defaultdict(list)
    for k in a:differences[k[0]].append(a[k]-b[k])
    families=sorted(differences);rng=random.Random(2026);samples=[]
    for _ in range(5000):
        samples.append(mean(x for family in rng.choices(families,k=len(families)) for x in differences[family]))
    samples.sort()
    return {'difference':mean(a[k]-b[k] for k in a),'source_groups':len(families),
        'origin_questions':len(a),'bootstrap_95':[samples[125],samples[4874]],
        'interpretation':'Small constructed source-held-out test; not independent scientific QA validation'}


def run(run_dir):
    root=Path(run_dir);torch.set_num_threads(2)
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Training/evaluation is incomplete')
    for name,checksum in manifest['checkpoints_frozen'].items():
        if sha256((root/name).read_bytes()).hexdigest()!=checksum:raise ValueError('Frozen checkpoint changed')
    candidates=json.loads((root/'candidates.json').read_text())
    documents=json.loads((root/'source-documents.json').read_text())
    tasks=json.loads((root/'evaluation-inputs.json').read_text())
    gold={r['id']:r for r in json.loads((root/'evaluation-gold.json').read_text())}
    parsed={r['id']:r for r in json.loads((root/'parsed.json').read_text())}
    text=FrozenText(root/'frozen-text.pt');entries=lexical_entries(json.loads((root/'lexicon.json').read_text()))
    heads={}
    for d in documents:
        labels={n['id']:n['label'] for n in d['graph']['nodes']}
        for r in d['graph']['relations']:
            line=labels[r['source']]+' '+predicate_label(r['predicate'])+' '+labels[r['target']]
            heads.update({s['uid']:line for s in r['statements']})
    head_text=['passage: '+'; '.join(heads[s['uid']] for s in c['statements']) for c in candidates]
    vectors=text.vector(head_text)
    results=[r for r in json.loads((root/'results.json').read_text()) if r['method']!='e5_heads']
    for split in ('test','pilot'):
        rows=[]
        for r in tasks:
            if r['split']!=split:continue
            source=parsed[r['origin_group']+'-0'] if split=='test' else parsed[r['id']]
            graph=source['graph']
            if graph:
                g=attach_hints(graph,expand(r['question'],entries));q=text.vector([spec(g,question=r['question'])['base']])[0]
                result=baseline_result(q@vectors.t(),candidates)
            else:result={}
            rows.append(metrics(r,gold[r['id']],result))
        save_json(root/f'{split}_parsed-e5_heads-0-traces.json',rows)
        results.append({'scope':split+'_parsed','method':'e5_heads','seed':0,'queries':len(rows),**summary(rows)})
    save_json(root/'results.json',results)
    grouped=defaultdict(list)
    for r in results:grouped[(r['scope'],r['method'])].append(r)
    summaries=[{'scope':s,'method':m,'seeds':len(rows),
        **{k:{'mean':mean(float(r[k]) for r in rows),'seed_std':pstdev(float(r[k]) for r in rows),
               'values':[float(r[k]) for r in rows]}
           for k in rows[0] if '_success_at_' in k or '_recall_at_' in k}} for (s,m),rows in grouped.items()]
    paired=[r for seed in (0,1,2) for r in json.loads((root/f'test_parsed-paired_gat-{seed}-traces.json').read_text())]
    e5=json.loads((root/'test_parsed-e5_frames-0-traces.json').read_text())
    no_messages=[r for seed in (0,1,2) for r in json.loads((root/f'test_parsed-paired_no_messages-{seed}-traces.json').read_text())]
    groups={split:{kind:set() for kind in ('families','uids','sentences')} for split in ('train','validation','test','pilot')}
    for d in documents:
        target=groups[d['split']];target['families'].add(d['family'])
        for rel in d['graph']['relations']:
            for s in rel['statements']:
                target['uids'].add(s['uid'])
                if s.get('sentence'):target['sentences'].add(sentence_hash(s['sentence']))
    audit={a+'__'+b:{kind:len(groups[a][kind]&groups[b][kind]) for kind in groups[a]}
           for a,b in (('train','validation'),('train','test'),('train','pilot'),('validation','test'))}
    models,_=load(root/'paired_gat-0.pt')
    from transformers import AutoConfig
    config=AutoConfig.from_pretrained(FrozenText.model_name,local_files_only=True)
    provenance={'python':platform.python_version(),'dependencies':{n:version(n) for n in ('torch','transformers','numpy','httpx','pymorphy3')},
        'e5_model':FrozenText.model_name,'e5_revision':getattr(config,'_commit_hash',None),
        'git_revision':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'git_dirty':bool(subprocess.check_output(['git','status','--porcelain','--','.'],text=True).strip()),
        'runtime_source_checksums':{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')}}
    analysis={'summary':summaries,'split_audit':audit,'provenance':provenance,
        'architecture':{k:{'config':m.config,'parameters':sum(p.numel() for p in m.parameters())} for k,m in models.items()},
        'gat_minus_frozen_e5':bootstrap(paired,e5),'gat_minus_no_messages':bootstrap(paired,no_messages),
        'scientific_sufficiency_verified':False,'limits':manifest['limits']}
    save_json(root/'analysis.json',analysis)
    for r in summaries:
        if r['scope'] in ('test_parsed','pilot_parsed','test_raw','pilot_raw'):
            print(r['scope'],r['method'],'success8',r['union_success_at_8']['mean'],
                  'success256',r['union_success_at_256']['mean'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    a=p.parse_args();run(a.run)
