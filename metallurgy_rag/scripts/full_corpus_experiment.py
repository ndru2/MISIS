"""Frozen weights/full index -> fixed-budget train-only adaptation -> comparison.

Run once; decisions are in training-protocol.json before test retrieval. No
reranker, answer generator or judge. Large vectors stay ignored local artifacts.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil
from statistics import mean
import time

import numpy as np
import torch

from full_corpus_search import OLD, ROOT, RUN, AUDIT
from full_corpus_dataset import DATA
from retrieval_audit50 import source_metrics
from pdfscan.rag.query_subgraph.full_corpus import (
    Store, checksum, encode_texts, key, lines, normalized, unpack, write_json)
from pdfscan.rag.query_subgraph.full_index import DiskCandidates, build_vectors, rank, score_vectors
from pdfscan.rag.query_subgraph.model import load, paired_loss, prepare_from_spec, save, spec
from pdfscan.rag.query_subgraph.query import attach_hints, expand, lexical_entries
from pdfscan.rag.query_subgraph.benchmark import baseline_result
from pdfscan.rag.query_subgraph.search import retrieve


def read(path):
    return json.loads(Path(path).read_text())


def prepare_queries():
    """Gold never enters spec/tensor construction, including synthetic unknowns."""
    store=Store(RUN/'corpus.sqlite')
    entries=lexical_entries(read(OLD/'lexicon.json'))
    tasks=list(lines(DATA/'inputs.jsonl'))
    parsed={r['id']:r for r in lines(RUN/'parsed.jsonl')}
    native=list(lines(DATA/'native50/inputs.jsonl'))
    native_parsed={r['id']:r for r in lines(RUN/'native50-parsed.jsonl')}
    regression=list(lines(ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/inputs.jsonl'))
    regression_parsed={r['id']:r for r in lines(AUDIT/'parsed.jsonl')}
    regression_manual={r['id']:r['query_graph'] for r in lines(
        ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/manual_query_graphs.jsonl')}
    query_specs={}; evaluations=[]
    for r in tasks:
        p=parsed[r['origin_group']+'-0']
        expansion=expand(r['question'],entries)
        graph=attach_hints(p['graph'],expansion) if p['graph'] is not None else None
        query_specs[(r['id'],'auto')]=spec(graph,question=r['question']) if graph else None
        if r['split']!='train':
            teacher=attach_hints(r['query_graph'],expansion)
            query_specs[(r['id'],'manual')]=spec(teacher,question=r['question'])
            for mode in ('auto','manual'):
                evaluations.append(dict(r,group='synthetic_'+r['split'],mode=mode))
    for r in native:
        graph=native_parsed[r['id']]['graph']
        query_specs[(r['id'],'auto')]=spec(graph,question=r['question']) if graph else None
        evaluations.append(dict(r,group='native50_new_test_ru',mode='auto'))
    for r in regression:
        for mode,graph in [('auto',regression_parsed[r['id']]['graph']),
                           ('manual',attach_hints(regression_manual[r['id']],expand(r['question'],entries)))]:
            query_specs[(r['id'],mode)]=spec(graph,question=r['question']) if graph else None
            evaluations.append(dict(r,group='regression50',mode=mode))
    for s in query_specs.values():
        if s:
            store.add_texts(s['texts']+[s['base']])
    store.add_texts(['query: '+r['question'] for r in evaluations])
    hinted=[]
    for r in evaluations:
        value='query: '+r['question'];hints=expand(r['question'],entries)['terms']
        if hints:value+=' '+'; '.join(' / '.join([h['term']]+h['alternatives']) for h in hints)
        hinted.append(value)
    store.add_texts(hinted)
    store.db.commit()
    feature_value=encode_texts(store,device='mps',caches=[AUDIT/'frozen-text.pt'])
    write_json(RUN/'query-features.json',feature_value)
    qp={k:prepare_from_spec(s,store) if s else None for k,s in query_specs.items()}
    raw={r['id']:store.vector(['query: '+r['question']])[0] for r in evaluations}
    torch.save(dict(queries=qp,raw=raw),RUN/'prepared-queries.pt')
    write_json(RUN/'evaluation-inputs.json',evaluations)
    write_json(RUN/'query-specs.json',[dict(id=i,mode=m,spec=s) for (i,m),s in query_specs.items()])
    shutil.copyfile(OLD/'lexicon.json',RUN/'lexicon.json')
    store.close()


def train():
    store=Store(RUN/'corpus.sqlite')
    inputs=list(lines(DATA/'inputs.jsonl'))
    gold={r['id']:r for r in lines(DATA/'gold.jsonl')}
    qp=torch.load(RUN/'prepared-queries.pt',weights_only=True)['queries']
    train=[r for r in inputs if r['split']=='train' and qp[(r['id'],'auto')] is not None]
    assert not {r['family'] for r in train}&{r['family'] for r in inputs if r['split']!='train'}
    # Recheck source isolation against the complete corpus, not only task rows.
    for r in train:
        rowid=gold[r['id']]['positive_rowid']
        family,split=store.db.execute('SELECT family,split FROM candidates WHERE rowid=?',(rowid,)).fetchone()
        assert family==r['family'] and split=='train'
    positives={r['id']:store.prepared([gold[r['id']]['positive_rowid']])[0] for r in train}
    manifest=dict(status='training',train_inputs_used=len(train),
        train_origin_groups=len({r['origin_group'] for r in train}),
        train_families=len({r['family'] for r in train}),
        train_languages=dict(Counter(r['language'] for r in train)),
        parser_failed_inputs_excluded=sum(r['split']=='train' for r in inputs)-len(train),
        protocol_sha256=checksum(RUN/'training-protocol.json'),
        dataset_manifest_sha256=checksum(DATA/'manifest.json'),
        test_used_for_training_or_selection=False,source_isolation_verified=True)
    write_json(RUN/'training.json',manifest)
    for seed in (0,1,2):
        output=RUN/f'expanded-{seed}.pt'
        if output.exists():
            continue
        torch.manual_seed(seed);rng=random.Random(seed)
        models,_=load(OLD/f'paired_gat-{seed}.pt')
        optim={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001) for k,m in models.items()}
        history=[];started=time.monotonic()
        for epoch in range(12):
            order=train.copy();rng.shuffle(order);losses=defaultdict(list)
            for start in range(0,len(order),8):
                batch=order[start:start+8]
                qs=[qp[(r['id'],'auto')] for r in batch]
                cs=[positives[r['id']] for r in batch]
                for kind,model in models.items():
                    model.train();q,qd=model(qs,kind);c,cd=model(cs,kind)
                    loss=paired_loss(q,c,qd,cd)
                    if not torch.isfinite(loss):raise ValueError('Nonfinite paired loss')
                    optim[kind].zero_grad();loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                    optim[kind].step();losses[kind].append(float(loss.detach()))
            history.append(dict(epoch=epoch+1,**{k+'_loss':mean(v) for k,v in losses.items()}))
            write_json(RUN/f'expanded-{seed}-training.json',history)
            print(json.dumps(dict(stage='training',seed=seed,**history[-1])),flush=True)
        save(output,models,dict(seed=seed,epoch=12,full_corpus=True,
            initialization_sha256=checksum(OLD/f'paired_gat-{seed}.pt'),
            training_protocol_sha256=manifest['protocol_sha256']))
        manifest.setdefault('seeds',{})[str(seed)]=dict(checkpoint_sha256=checksum(output),
            seconds=time.monotonic()-started,epoch=12)
        write_json(RUN/'training.json',manifest)
    manifest['status']='complete';write_json(RUN/'training.json',manifest)
    store.close()


def targets(store,tasks):
    synthetic={r['id']:r for r in lines(DATA/'gold.jsonl')}
    native={r['id']:r for r in lines(DATA/'native50/gold.jsonl')}
    old={r['id']:r for r in lines(ROOT/'datasets/retrieval_audit/diagnostic50_20261129_v1/gold.jsonl')}
    result={}
    for t in tasks:
        qid=t['id']
        if qid in result:continue
        if qid in native:
            sentence=native[qid]['sentence'];strict=native[qid]['source_statement_uids'];lang='ru'
        elif qid in old:
            sentence=old[qid]['source_text'];strict=old[qid]['source_statement_uids'];lang=old[qid]['source_language']
        else:
            strict=synthetic[qid]['gold_sets'][0]
            st=store.statement(strict[0]);sentence=st['sentence'];lang=st['lang']
        accepted=[u for (u,) in store.db.execute('SELECT uid FROM statements WHERE sentence_hash=?',
                                                (key(normalized(sentence)),))]
        result[qid]=dict(accepted=accepted,strict=strict,source_language=lang,
            source_in_index=bool(accepted),sentence=sentence)
    return result


def record(task,result,gold,method,seed):
    ordered=[e['statement']['uid'] for e in result.get('candidate_evidence',[])]
    unique={}
    for e in result.get('candidate_evidence',[]):
        unique.setdefault(normalized(e['statement']['sentence']),e['statement']['uid'])
    return dict(id=task['id'],question=task['question'],group=task['group'],mode=task['mode'],
        method=method,seed=seed,source_language=gold['source_language'],
        source_in_index=gold['source_in_index'],parser_error=task.get('parser_error',False),
        **source_metrics(ordered,gold['accepted']),
        strict_uid=source_metrics(ordered,gold['strict']),
        sentence_dedup=source_metrics(list(unique.values()),gold['accepted']),
        returned_uids=ordered,returned_count=len(ordered),cost=result.get('cost',{}),
        node=source_metrics([e['statement']['uid'] for e in result.get('node_evidence',[])],gold['accepted']),
        edge=source_metrics([e['statement']['uid'] for e in result.get('edge_evidence',[])],gold['accepted']),
        node_uids=[e['statement']['uid'] for e in result.get('node_evidence',[])],
        edge_uids=[e['statement']['uid'] for e in result.get('edge_evidence',[])],
        top_evidence=[dict(uid=e['statement']['uid'],sentence=e['statement']['sentence'],
            doc_id=e['statement']['doc_id'],page=e['statement']['page'],
            target=e['statement']['uid'] in gold['accepted']) for e in result.get('candidate_evidence',[])[:12]])


def evaluate_vectors(name,checkpoint,*,controls=False):
    manifest=build_vectors(RUN,checkpoint,name,save_base=controls)
    store=Store(RUN/'corpus.sqlite');candidates=DiskCandidates(store)
    tasks=read(RUN/'evaluation-inputs.json');gold=targets(store,tasks)
    data=torch.load(RUN/'prepared-queries.pt',weights_only=True);qp=data['queries']
    models,_=load(checkpoint);rows=[];started=time.monotonic()
    score_arrays={}
    for kind,model in models.items():
        prepared=[qp[(t['id'],t['mode'])] for t in tasks]
        valid=[i for i,p in enumerate(prepared) if p is not None]
        q=torch.zeros(len(tasks),768)
        with torch.inference_mode():q[valid]=model.encode([prepared[i] for i in valid],kind)
        score_arrays[kind]=score_vectors(q.numpy(),np.load(RUN/manifest['vectors'][kind]['filename'],mmap_mode='r'))
    for i,t in enumerate(tasks):
        error=qp[(t['id'],t['mode'])] is None
        result={} if error else rank({k:v[i] for k,v in score_arrays.items()},store)
        rows.append(record(dict(t,parser_error=error),result,gold[t['id']],name.rsplit('-',1)[0],int(name.rsplit('-',1)[1])))
    del score_arrays
    if controls:
        # E5 is compared with the same full frame candidates, once per question.
        auto=[t for t in tasks if t['mode']=='auto']
        entries=lexical_entries(read(OLD/'lexicon.json'))
        for variant in ('raw','hints'):
            qs=[]
            for t in auto:
                if variant=='raw':qs.append(data['raw'][t['id']])
                else:
                    text='query: '+t['question'];hints=expand(t['question'],entries)['terms']
                    if hints:text+=' '+'; '.join(' / '.join([h['term']]+h['alternatives']) for h in hints)
                    qs.append(store.vector([text])[0])
            scores=score_vectors(torch.stack(qs).numpy(),np.load(RUN/'e5-base.npy',mmap_mode='r'))
            for i,t in enumerate(auto):
                result=baseline_result(torch.from_numpy(scores[i]),candidates)
                rows.append(record(t,result,gold[t['id']],'e5_'+variant,0))
            del scores
    path=RUN/(name+'-traces.jsonl')
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    write_json(RUN/(name+'-evaluation.json'),dict(status='complete',rows=len(rows),seconds=time.monotonic()-started,
        source_metric='Any indexed Statement with the exact normalized known source Sentence; scientific sufficiency unverified.',
        target_coverage=sum(g['source_in_index'] for g in gold.values()),unique_tasks=len(gold),
        checkpoint_sha256=checksum(checkpoint),traces_sha256=checksum(path)))
    store.close()
    print(json.dumps(dict(stage='evaluation_complete',name=name,rows=len(rows))),flush=True)


def discard_vectors(name):
    path=RUN/(name+'-index.json');manifest=read(path)
    for r in manifest['vectors'].values():(RUN/r['filename']).unlink()
    manifest['status']='evaluated_vectors_discarded'
    manifest['retention']='Weight/checksum/traces retained; rebuild_vectors recreates transient seed1/2 vectors.'
    write_json(path,manifest)


def evaluate_small():
    """Same frozen model/query tensors against the previous 9,503 candidates."""
    store=Store(RUN/'corpus.sqlite')
    tasks=[t for t in read(RUN/'evaluation-inputs.json') if t['group'] in ('regression50','native50_new_test_ru')]
    gold=targets(store,tasks)
    cp=read(OLD/'candidates.json')
    covered={s['uid'] for c in cp for s in c['statements']}
    qp=torch.load(RUN/'prepared-queries.pt',weights_only=True)['queries']
    rows=[]
    for seed in (0,1,2):
        models,_=load(OLD/f'paired_gat-{seed}.pt')
        vectors=torch.load(OLD/f'paired_gat-{seed}-index.pt',weights_only=True)
        for t in tasks:
            data=qp[(t['id'],t['mode'])]
            with torch.inference_mode():
                result=retrieve({k:m.encode([data],k)@vectors[k].t() for k,m in models.items()},cp) if data else {}
            target=dict(gold[t['id']],source_in_index=bool(set(gold[t['id']]['accepted'])&covered))
            rows.append(record(dict(t,parser_error=data is None),result,target,'small_frozen',seed))
    path=RUN/'small-frozen-traces.jsonl'
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    write_json(RUN/'small-frozen-evaluation.json',dict(status='complete',rows=len(rows),
        candidate_count=len(cp),traces_sha256=checksum(path)))
    store.close()


def run():
    torch.set_num_threads(2)
    while not (RUN/'features.json').exists():
        print('Waiting for complete frozen E5 corpus attributes',flush=True);time.sleep(30)
    expected=len({r['origin_group'] for r in lines(DATA/'inputs.jsonl')})
    while not (RUN/'parsed.jsonl').exists() or len(list(lines(RUN/'parsed.jsonl')))<expected:
        print('Waiting for question-only parsing',flush=True);time.sleep(30)
    while not (RUN/'native50-parsed.jsonl').exists() or len(list(lines(RUN/'native50-parsed.jsonl')))<50:
        print('Waiting for native50 question-only parsing',flush=True);time.sleep(30)
    if not (RUN/'prepared-queries.pt').exists():prepare_queries()
    if not (RUN/'small-frozen-evaluation.json').exists():evaluate_small()
    # Frozen run finishes before any adaptation. Do not select settings by test.
    for seed in (0,1,2):
        name=f'frozen-{seed}'
        if not (RUN/(name+'-evaluation.json')).exists():
            evaluate_vectors(name,OLD/f'paired_gat-{seed}.pt',controls=seed==0)
            if seed:discard_vectors(name)
    if not (RUN/'training.json').exists() or read(RUN/'training.json')['status']!='complete':train()
    for seed in (0,1,2):
        name=f'expanded-{seed}'
        if not (RUN/(name+'-evaluation.json')).exists():
            evaluate_vectors(name,RUN/f'expanded-{seed}.pt')
            if seed:discard_vectors(name)
    write_json(RUN/'experiment.json',dict(status='complete',
        protocol_sha256=checksum(RUN/'training-protocol.json'),
        dataset_manifest_sha256=checksum(DATA/'manifest.json'),
        native50_manifest_sha256=checksum(DATA/'native50/manifest.json'),
        corpus_manifest_sha256=checksum(RUN/'corpus.json'),
        seeds=[0,1,2],reranker=False,answer_generation=False))


if __name__=='__main__':
    run()
