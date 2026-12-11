"""Summarize completed frozen/full and adapted/full retrieval, never select a model."""
from __future__ import annotations

from collections import defaultdict,Counter
import json
from pathlib import Path
from statistics import mean,pstdev

from full_corpus_search import ROOT,RUN
from full_corpus_dataset import DATA
from pdfscan.rag.query_subgraph.full_corpus import lines,write_json,checksum


def aggregate(rows):
    n=len(rows)
    overlaps=[len(set(r['node_uids'])&set(r['edge_uids'])) for r in rows if r['node_uids']]
    return dict(n=n,source_covered=sum(r['source_in_index'] for r in rows),
        hit1=sum(r['hit_at_1'] for r in rows),hit8=sum(r['hit_at_8'] for r in rows),
        hit128=sum(r['hit_at_128'] for r in rows),hit_pool=sum(r['hit_at_256'] for r in rows),
        mrr256=mean(r['reciprocal_rank_at_256'] for r in rows),
        parser_errors=sum(r['parser_error'] for r in rows),
        mean_returned=mean(r['returned_count'] for r in rows),
        sentence_dedup_hit8=sum(r['sentence_dedup']['hit_at_8'] for r in rows),
        mean_head_overlap=mean(overlaps) if overlaps else None,
        node_hit8=sum(r['node']['hit_at_8'] for r in rows),
        edge_hit8=sum(r['edge']['hit_at_8'] for r in rows))


def run():
    assert json.loads((RUN/'experiment.json').read_text())['status']=='complete'
    files=[RUN/'small-frozen-traces.jsonl',RUN/'graph-core-traces.jsonl',RUN/'live-graph-core-traces.jsonl']
    files += [RUN/f'{kind}-{seed}-traces.jsonl' for kind in ('frozen','expanded') for seed in (0,1,2)]
    rows=[r for p in files for r in lines(p)]
    access=json.loads((RUN/'source-access-coverage.json').read_text())
    rel_bound={r['id'] for r in access['native50']['rows'] if r['can_be_reached_through_existing_REL']}
    groups=defaultdict(list)
    for r in rows:
        scopes=[r['group']]
        if r['group']=='regression50':scopes+=['regression50_'+r['source_language']]
        if r['group']=='native50_new_test_ru':
            scopes+=['native50_REL_bound' if r['id'] in rel_bound else 'native50_frame_only']
        for scope in scopes:groups[(scope,r['mode'],r['method'],r['seed'])].append(r)
    aggregates=[dict(group=g,mode=mode,method=m,seed=s,**aggregate(rs)) for (g,mode,m,s),rs in sorted(groups.items())]
    spread=[]
    multi=defaultdict(list)
    for r in aggregates:multi[(r['group'],r['mode'],r['method'])].append(r)
    for (g,mode,m),values in sorted(multi.items()):
        spread.append(dict(group=g,mode=mode,method=m,seeds=[v['seed'] for v in values],n=values[0]['n'],
            **{metric:dict(mean=mean(v[metric] for v in values),min=min(v[metric] for v in values),
                          max=max(v[metric] for v in values),std=pstdev(v[metric] for v in values))
               for metric in ('hit8','hit_pool','source_covered','mean_returned','mrr256')}))
    lookup={(r['group'],r['mode'],r['method'],r['seed'],r['id']):r for r in rows}
    changes=[]
    for group in ('native50_new_test_ru','regression50','synthetic_test'):
        for seed in (0,1,2):
            old=[r for r in rows if r['group']==group and r['mode']=='auto' and r['method']=='frozen' and r['seed']==seed]
            gains=[];losses=[];poolgains=[];poollosses=[]
            for a in old:
                b=lookup[(group,'auto','expanded',seed,a['id'])]
                if b['hit_at_8'] and not a['hit_at_8']:gains.append(a['id'])
                if a['hit_at_8'] and not b['hit_at_8']:losses.append(a['id'])
                if b['hit_at_256'] and not a['hit_at_256']:poolgains.append(a['id'])
                if a['hit_at_256'] and not b['hit_at_256']:poollosses.append(a['id'])
            changes.append(dict(group=group,seed=seed,top8_gains=gains,top8_losses=losses,
                                pool_gains=poolgains,pool_losses=poollosses))
    examples=[]
    for task in lines(DATA/'native50/inputs.jsonl'):
        variants={}
        for method,seed in [('small_frozen',0),('frozen',0),('expanded',0),('e5_raw',0),('e5_hints',0),('live_graph_core',0)]:
            r=lookup[('native50_new_test_ru','auto',method,seed,task['id'])]
            variants[method]={k:r[k] for k in ('hit_at_8','hit_at_256','first_source_rank','source_in_index',
                                               'parser_error','returned_count','top_evidence')}
        examples.append(dict(id=task['id'],question=task['question'],methods=variants))
    corpus=json.loads((RUN/'corpus.json').read_text())
    report=dict(status='complete',date='2026-12-01',
        corpus=corpus,features=json.loads((RUN/'features.json').read_text()),
        training=json.loads((RUN/'training.json').read_text()),
        protocol=json.loads((RUN/'training-protocol.json').read_text()),
        native50=json.loads((DATA/'native50/manifest.json').read_text()),
        source_access_coverage=access,
        source_review=json.loads((DATA/'native50/review-notes.json').read_text()),
        language_probe=json.loads((RUN/'language-probe.json').read_text()),
        residual_probe=json.loads((RUN/'residual-probe.json').read_text()),
        verification=json.loads((RUN/'verification.json').read_text()),
        aggregates=aggregates,seed_spread=spread,changes=changes,examples=examples,
        input_traces={p.name:checksum(p) for p in files},
        limitations=['Known source-fragment hit is not complete scientific evidence or answer accuracy.',
            'New native50 has 50 questions/47 Sentence targets/12 documents; seven source-scope caveats are retained in denominator.',
            'Test reference sources are selected for exact Sentence/quote alignment; full-corpus unknown relevance and missing-source tasks are not measured.',
            'Three training seeds do not replace independent expert annotation or source-group uncertainty.',
            'Positive-only bounded residual training; comparison to E5 does not isolate a causal benefit of graph message passing.',
            'Index/training/raw collection sizes differ; full index does not mean gradients on every Statement.',
            'Per-channel128 and union up to256 are actual output pools, often much smaller than256 because of overlap.',
            'No reranker or generated RAG answers are evaluated.'])
    write_json(RUN/'report.json',report)
    print(json.dumps([r for r in aggregates if r['group']=='native50_new_test_ru' and r['mode']=='auto'],ensure_ascii=False,indent=2))


if __name__=='__main__':run()
