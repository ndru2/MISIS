"""Train question/subgraph positives, freeze by validation, then evaluate retrieval."""
from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
import shutil
from statistics import mean
import time

import torch

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.subgraph_search.benchmark import ExpansionSession
from .model import FrozenText,PairEncoder,load,paired_loss,prepare_from_spec,save,spec
from .query import attach_hints,expand,lexical_entries
from .search import materialize,metrics,retrieve


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):return ' '.join(text.casefold().split())


def summary(rows):
    if not rows:return {}
    return {k:mean(float(r[k]) for r in rows) for k in rows[0] if '_success_at_' in k or '_recall_at_' in k}


def baseline_result(values,candidates):
    order=torch.argsort(values,descending=True,stable=True).tolist()
    facts,cost=materialize(order,values,candidates,256)
    return {'node_evidence':facts[:128],'edge_evidence':facts[:128],
            'candidate_evidence':facts,'cost':cost|{'subgraph_vectors_scored':len(candidates)}}


def run(run_dir,epochs=12):
    root=Path(run_dir);manifest_path=root/'manifest.json'
    if manifest_path.exists():raise ValueError('Refusing to overwrite a training run')
    while not (root/'features-ready.json').exists() or not (root/'preparation.json').exists():
        print('Waiting for frozen attributes and question-only parsing',flush=True);time.sleep(30)
    torch.set_num_threads(2)
    candidates=json.loads((root/'candidates.json').read_text())
    inputs=json.loads((root/'inputs.json').read_text());gold={r['id']:r for r in json.loads((root/'gold.json').read_text())}
    parsed={r['id']:r for r in json.loads((root/'parsed.json').read_text())}
    documents=json.loads((root/'source-documents.json').read_text())
    entries=lexical_entries(json.loads((root/'lexicon.json').read_text()))
    cp=torch.load(root/'prepared-index.pt',weights_only=True)
    teacher=torch.load(root/'prepared-teacher.pt',weights_only=True)
    text=FrozenText(root/'frozen-text.pt')
    uid_sets=[{s['uid'] for s in c['statements']} for c in candidates]
    candidate_ids={c['id']:i for i,c in enumerate(candidates)}
    positives={r['id']:[i for i,c in enumerate(candidates) if c['split']=='train' and
        any(set(g)<=uid_sets[i] for g in gold[r['id']]['gold_sets'])] for r in inputs if r['split']=='train'}
    groups=defaultdict(set)
    for r in inputs:groups[r['split']].add(r['family'])
    if groups['train']&(groups['validation']|groups['test']):raise ValueError('Source family leakage')
    # Text and framed-triple decontamination uses source content, never retrieval outcomes.
    held_questions={normalized(r['question']) for r in inputs if r['split']!='train'}
    held_signatures={normalized(n['label'])+'|'+e.get('canonical_predicate',e['predicate'])+'|'+normalized(
        {x['id']:x for x in c['graph']['nodes']}[e['to']]['label'])
        for c in candidates if c['split']!='train' for e in c['graph']['edges']
        for n in c['graph']['nodes'] if n['id']==e['from']}
    banned_origins=set()
    for r in inputs:
        if r['split']!='train':continue
        source=candidates[candidate_ids[gold[r['id']]['positive_candidate_ids'][0]]]
        g=source['graph'];labels={n['id']:n['label'] for n in g['nodes']}
        signatures={normalized(labels[e['from']])+'|'+e.get('canonical_predicate',e['predicate'])+'|'+normalized(labels[e['to']]) for e in g['edges']}
        if normalized(r['question']) in held_questions or signatures&held_signatures:
            banned_origins.add(r['origin_group'])
    qp={};query_specs={}
    for r in inputs:
        base=parsed[r['origin_group']+'-0'];g=base['graph']
        if g is None:qp[r['id']]=None;continue
        # Equivalent controlled question variants share parsed topology; no source answer is supplied.
        value=attach_hints(g,expand(r['question'],entries))
        query_specs[r['id']]=spec(value,question=r['question'])
    text.ensure([t for s in query_specs.values() for t in s['texts']+[s['base']]])
    qp.update({i:prepare_from_spec(s,text) for i,s in query_specs.items()})
    train=[r for r in inputs if r['split']=='train' and r['origin_group'] not in banned_origins
           and qp[r['id']] is not None and positives[r['id']]]
    val=[r for r in inputs if r['split']=='validation']
    val_ids=[i for i,c in enumerate(candidates) if c['split'] in ('train','validation')]
    manifest={'status':'running','training_objective':'known positive question/subgraph alignment; no graph clone loss',
        'negative_labels':'none; every unlabelled candidate is unknown and excluded from supervised loss',
        'residual_geometry':'frozen E5 base plus bounded graph residual, norm bound 0.25',
        'query_and_index_share_weights':True,'node_and_edge_architecture_identical':True,
        'epochs':epochs,'seeds':[0,1,2],'learning_rate':0.001,'batch_size':8,
        'validation_selection':'known evidence recall@256 then known success@8, using automatic graphs',
        'train_inputs_used':len(train),'train_origin_groups':len({r['origin_group'] for r in train}),
        'train_families':len({r['family'] for r in train}),'excluded_origin_groups':sorted(banned_origins),
        'inputs_by_split':{s:sum(r['split']==s for r in inputs) for s in groups},
        'candidate_count':len(candidates),'index_singletons':sum(len(c['statements'])==1 for c in candidates),
        'index_pairs':sum(len(c['statements'])==2 for c in candidates),
        'candidate_sha256':digest(root/'candidates.json'),'corpus_sha256':digest(root/'source-documents.json'),
        'data_checksums':{name:digest(root/name) for name in ('inputs.json','gold.json','parsed.json','lexicon.json')},
        'features':json.loads((root/'features-ready.json').read_text()),
        'limits':['Natural-language templates and constructed weak source correspondences; not human scientific gold.',
                  'Previously inspected eight-question pilot; not an independent new scientific test.',
                  'Repeated sentence text across Statement units does not establish a multi-hop task.',
                  'E5 frozen; bounded residual prevents unrestricted destruction of its semantic geometry.',
                  'Scientific conditions are preserved as text, not automatically verified.']}
    save_json(manifest_path,manifest)
    impl=root/'implementation';impl.mkdir()
    for p in Path(__file__).parent.glob('*.py'):shutil.copyfile(p,impl/p.name)
    manifest['source_checksums']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    def evaluate(ts,qdata,models,vectors,scope,method,seed,cs=candidates):
        rows=[]
        for r in ts:
            start=time.monotonic();q=qdata.get(r['id'])
            if q is None:result={}
            elif models is None:
                result=baseline_result(q['base']@vectors['node'].t(),cs)
            else:
                with torch.no_grad():scores={k:models[k].encode([q],k)@vectors[k].t() for k in models}
                result=retrieve(scores,cs)
            row=metrics(r,gold[r['id']],result);row['parse_error']=q is None
            row['seconds']=time.monotonic()-start;rows.append(row)
        if scope is not None:
            save_json(root/f'{scope}-{method}-{seed}-traces.json',rows)
        return rows
    costs={}
    for structure in (True,False):
        method='paired_gat' if structure else 'paired_no_messages'
        for seed in (0,1,2):
            torch.manual_seed(seed);rng=random.Random(seed)
            models={k:PairEncoder(structure=structure) for k in ('node','edge')}
            assert sum(p.numel() for p in models['node'].parameters())==sum(p.numel() for p in models['edge'].parameters())
            optim={k:torch.optim.AdamW(m.parameters(),lr=0.001,weight_decay=0.0001) for k,m in models.items()}
            best=(-1.,-1.);history=[];started=time.monotonic()
            for epoch in range(epochs):
                order=train.copy();rng.shuffle(order);losses={k:[] for k in models}
                for start in range(0,len(order),8):
                    batch=order[start:start+8]
                    qs=[qp[r['id']] for r in batch]
                    selected=[rng.choice(positives[r['id']]) for r in batch]
                    cs=[cp[i] for i in selected]
                    for kind,model in models.items():
                        model.train();q,qd=model(qs,kind);c,cd=model(cs,kind)
                        loss=paired_loss(q,c,qd,cd)
                        if not torch.isfinite(loss):raise ValueError('Nonfinite paired loss')
                        optim[kind].zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optim[kind].step();losses[kind].append(float(loss.detach()))
                vectors={k:models[k].encode([cp[i] for i in val_ids],k) for k in models}
                rows=evaluate(val,qp,models,vectors,None,method,seed,[candidates[i] for i in val_ids])
                score=(mean(r['union_recall_at_256'] for r in rows),mean(r['union_success_at_8'] for r in rows))
                history.append({'epoch':epoch+1,'node_loss':mean(losses['node']),'edge_loss':mean(losses['edge']),
                                'val_recall256':score[0],'val_success8':score[1]})
                if score>best:
                    best=score;save(root/f'{method}-{seed}.pt',models,{'seed':seed,'epoch':epoch+1,
                        'candidate_sha256':manifest['candidate_sha256']})
                print(f'{method} seed={seed} epoch={epoch+1} validation={score}',flush=True)
            save_json(root/f'{method}-{seed}-training.json',history)
            models,meta=load(root/f'{method}-{seed}.pt')
            costs[f'{method}-{seed}']={'training_validation_seconds':time.monotonic()-started,'selected_epoch':meta['epoch']}
            vectors={k:models[k].encode(cp,k) for k in models}
            torch.save(vectors,root/f'{method}-{seed}-index.pt')
    # All model selection is finished before test or the old pilot is evaluated.
    manifest['checkpoints_frozen']={p.name:digest(p) for p in root.glob('paired*.pt')}
    manifest['costs']=costs;save_json(manifest_path,manifest)
    pilot=[]
    for line in Path('datasets/graph_annotation/pilot_v1/annotations.jsonl').read_text().splitlines():
        a=json.loads(line);r={'id':a['id'],'question':a['question'],'split':'pilot','language':'ru',
                            'family':'previously_inspected_cobalt_book','origin_group':a['id']}
        pilot.append(r);gold[r['id']]={'gold_sets':[[s['statement_uid'] for s in a['candidate_statements'] if s.get('exists_in_rel_graph')]]}
        base=parsed[r['id']]['graph']
        qp[r['id']]=prepare_from_spec(spec(base,question=r['question']),text) if base else None
        teacher[r['id']]=prepare_from_spec(spec(attach_hints(a['query_graph_draft'],expand(r['question'],entries)),question=r['question']),text)
    test=[r for r in inputs if r['split']=='test'];results=[]
    for method in ('e5_frames','paired_gat','paired_no_messages'):
        for seed in ((0,) if method=='e5_frames' else (0,1,2)):
            if method=='e5_frames':models=None;vectors={'node':torch.stack([p['base'] for p in cp])}
            else:models,_=load(root/f'{method}-{seed}.pt');vectors=torch.load(root/f'{method}-{seed}-index.pt',weights_only=True)
            for scope,ts,data in (('test_parsed',test,qp),('test_teacher',test,teacher),
                                  ('pilot_parsed',pilot,qp),('pilot_manual',pilot,teacher)):
                rows=evaluate(ts,data,models,vectors,scope,method,seed)
                results.append({'scope':scope,'method':method,'seed':seed,'queries':len(rows),**summary(rows)})
    # Lexical original traversal remains a separate read-counted baseline on the same source corpus.
    legacy=ExpansionSession(documents)
    for scope,ts in (('test',test),('pilot',pilot)):
        rows=[]
        for r in ts:
            facts,cost=legacy.search(r['question'],k=256)
            row=metrics(r,gold[r['id']],{'candidate_evidence':[{'statement':s} for s in facts],'cost':cost})
            rows.append(row)
        save_json(root/f'{scope}-old_graph_core-traces.json',rows)
        results.append({'scope':scope+'_raw','method':'old_graph_core','seed':0,'queries':len(rows),**summary(rows)})
    # Frozen old dual-GAT traces are recorded separately, not mixed into new-index causal claims.
    save_json(root/'results.json',results)
    save_json(root/'evaluation-gold.json',[{'id':i,**g} for i,g in gold.items()])
    save_json(root/'evaluation-inputs.json',test+pilot)
    manifest['status']='complete';save_json(manifest_path,manifest)
    save_json(root/'integrity.json',{'sha256':{p.name:digest(p) for p in root.glob('paired*.pt')}|
                                   {name:digest(root/name) for name in ('candidates.json','lexicon.json')}})
    for r in results:print(json.dumps(r),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);p.add_argument('--epochs',type=int,default=12)
    a=p.parse_args();run(a.run,a.epochs)
