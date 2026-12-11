"""Seal immutable index artifacts and summarize paired, source-grouped diagnostics."""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import mean, pstdev

import torch

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.subgraph_search.model import TextFeatures
from pdfscan.rag.subgraph_search.query import predicate_label
from .search import fact_ranking, metrics


def question_text_control(root,manifest,results):
    """Untrained original-question E5 against the exact same directed REL items."""
    nodes=json.loads((root/'nodes.json').read_text());edges=json.loads((root/'edges.json').read_text())
    text=TextFeatures(root/'text-features.pt')
    triple_text=['passage: '+nodes[e['source']]['label']+' '+predicate_label(e['predicate'])+
                 ' '+nodes[e['target']]['label'] for e in edges]
    vectors=text.vector(triple_text)
    test=json.loads((Path(manifest['source_run'])/'test-tasks.json').read_text())
    pilot=[]
    for line in Path('datasets/graph_annotation/pilot_v1/annotations.jsonl').read_text().splitlines():
        t=json.loads(line)
        pilot.append({'task_id':t['id'],'question':t['question'],'language':'ru',
            'family':'previously_inspected_cobalt_book','gold_sets':[[s['statement_uid']
                for s in t['candidate_statements'] if s.get('exists_in_rel_graph')]]})
    results=[r for r in results if r['method']!='text_question_e5']
    for split,tasks in (('test',test),('pilot',pilot)):
        q=text.vector(['query: '+t['question'] for t in tasks]);scores=q@vectors.t();rows=[]
        for t,values in zip(tasks,scores):
            ranked=torch.argsort(values,descending=True,stable=True)[:256].tolist()
            facts=fact_ranking(ranked,edges,128)
            rows.append(metrics(t,{'combined_evidence':facts,'edge_evidence':facts}))
        save_json(root/f'{split}-text_question_e5-traces.json',rows)
        for lang in sorted({r['language'] for r in rows}):
            selected=[r for r in rows if r['language']==lang]
            results.append({'scope':split+'_raw','method':'text_question_e5','seed':0,'language':lang,
                'queries':len(selected),**{key:mean(float(r[key]) for r in selected)
                    for key in selected[0] if '_success_at_' in key or '_recall_at_' in key}})
    return results


def summarize_results(results):
    grouped=defaultdict(list)
    for row in results:
        grouped[(row['scope'],row['method'],row['language'])].append(row)
    return [{'scope':scope,'method':method,'language':lang,'seeds':len(rows),
        **{metric:{'mean':mean(float(r[metric]) for r in rows),
                   'seed_std':pstdev(float(r[metric]) for r in rows),
                   'per_seed':[float(r[metric]) for r in rows]}
           for metric in rows[0] if '_success_at_' in metric or '_recall_at_' in metric}}
        for (scope,method,lang),rows in grouped.items()]


def paired_bootstrap(left,right,metric,seed=2026):
    # Average training seeds and EN/RU views within the original task first.
    def collapse(rows):
        grouped=defaultdict(list)
        for r in rows:grouped[(r['family'],r['task_id'])].append(float(r[metric]))
        return {key:mean(values) for key,values in grouped.items()}
    a,b=collapse(left),collapse(right)
    if a.keys()!=b.keys():raise ValueError('Paired benchmark questions differ')
    groups=defaultdict(list)
    for key in a:groups[key[0]].append(a[key]-b[key])
    families=sorted(groups);rng=random.Random(seed);samples=[]
    for _ in range(5000):
        drawn=rng.choices(families,k=len(families))
        samples.append(mean(v for family in drawn for v in groups[family]))
    samples.sort()
    return {'difference':mean(a[k]-b[k] for k in a),
        'source_groups':len(families),'independent_formal_tasks':len(a),
        'bootstrap_95_interval':[samples[125],samples[4874]],
        'scope':'Conditional on observed seeds; previously inspected small formal test, not scientific QA validation'}


def run(run_dir):
    root=Path(run_dir)
    manifest=json.loads((root/'manifest.json').read_text())
    if manifest['status']!='complete':raise ValueError('Benchmark is incomplete')
    files=['nodes.json','edges.json']+[p.name for p in root.glob('*.pt') if p.name!='text-features.pt']
    save_json(root/'integrity.json',{'sha256':{f:sha256((root/f).read_bytes()).hexdigest() for f in files},
        'source_corpus_sha256':manifest['corpus_sha256'],
        'runtime_source_sha256':{p.name:sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        'dependencies':{name:version(name) for name in ('torch','transformers','httpx','numpy')}})
    torch.set_num_threads(2)
    results=question_text_control(root,manifest,json.loads((root/'results.json').read_text()))
    save_json(root/'results.json',results)
    quality=json.loads((root/'parser-quality.json').read_text())
    checks={}
    for mode in ('raw','enriched'):
        selected=[r for r in quality if r['mode']==mode]
        checks[mode]={'total':len(selected),'valid':sum(r['schema_valid'] for r in selected),
                      'exact':sum(r['exact'] for r in selected)}
    comparisons={}
    for mode in ('exact','raw','enriched'):
        gat=[r for seed in (0,1,2) for r in json.loads((root/f'test_{mode}-dual_gat-{seed}-traces.json').read_text())]
        baseline=json.loads((root/'test-old_graph_core-traces.json').read_text())
        ablation=[r for seed in (0,1,2) for r in json.loads((root/f'test_{mode}-no_structure-{seed}-traces.json').read_text())]
        for k in (8,128):
            metric=f'combined_success_at_{k}'
            comparisons[f'{mode}_gat_minus_legacy_at_{k}']=paired_bootstrap(gat,baseline,metric)
            comparisons[f'{mode}_gat_minus_no_structure_at_{k}']=paired_bootstrap(gat,ablation,metric)
    costs={p.stem:json.loads(p.read_text()) for p in root.glob('*-cost.json')}
    prep=json.loads((root/'preparation-manifest.json').read_text())
    edges=json.loads((root/'edges.json').read_text())
    coverage={'index_edges':len(edges),'index_node_count':manifest['index_node_count'],
        'retained_statement_occurrences':sum(len(e['statements']) for e in edges),
        'source_statement_occurrences':sum(e['statements_total'] for e in edges),
        'retained_unique_uids':len({s['uid'] for e in edges for s in e['statements']}),
        'known_gold_coverage':manifest['index_known_statement_coverage']}
    analysis={'summary':summarize_results(results),'parser':checks,'paired_comparisons':comparisons,
        'costs':costs,'preparation':prep,'coverage':coverage,
        'caveats':manifest['limitations'],
        'cost_note':'All vectors and edge metadata are scanned. Unique materialized RELs and accessed Statement records are counted separately by channel; offline index loading and LLM time are separate.'}
    save_json(root/'analysis.json',analysis)
    print(json.dumps({k:v for k,v in analysis.items() if k in ('parser','coverage')},ensure_ascii=False))
    for row in analysis['summary']:
        print(row['scope'],row['method'],row['language'],
            'success8',round(row['combined_success_at_8']['mean'],4),
            'success128',round(row['combined_success_at_128']['mean'],4))
    return analysis


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',required=True)
    args=parser.parse_args();run(args.run)
