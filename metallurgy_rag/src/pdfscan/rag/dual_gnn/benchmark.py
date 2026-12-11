"""Train lexical-clone GNNs on local train documents and benchmark frozen retrieval."""
from __future__ import annotations

import argparse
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
from pdfscan.rag.subgraph_search.model import TextFeatures
from pdfscan.rag.subgraph_search.query import equivalent, predicate_label
from .augmentation import clone_graph
from .model import ItemEncoder, alignment_loss, document_graph, load, prepare, save, semantic_keys
from .search import encode_index, feature_index, index_entries, metrics, retrieve


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def aggregate(rows):
    keys = [k for k in rows[0] if '_success_at_' in k or '_recall_at_' in k]
    return {k: mean(float(r[k]) for r in rows) for k in keys}


def query_alignment(query, graph, qv, cv, kind):
    qnodes = {n['id']: n for n in query['nodes']}
    gnodes = {n['id']: n for n in graph['nodes']}
    if kind == 'node':
        selected = [i for i,n in enumerate(query['nodes']) if not n.get('variable')]
        masks = [[query['nodes'][i]['label'].casefold() == n['label'].casefold()
                  for n in graph['nodes']] for i in selected]
    else:
        selected, masks = [], []
        for i,q in enumerate(query['edges']):
            row = []
            for e in graph['edges']:
                matches = q.get('predicate_variable') or predicate_label(q['predicate']) == predicate_label(e['predicate'])
                for role in ('from','to'):
                    matches = matches and (qnodes[q[role]].get('variable') or
                        qnodes[q[role]]['label'].casefold() == gnodes[e[role]]['label'].casefold())
                row.append(bool(matches))
            selected.append(i); masks.append(row)
    usable = [i for i,m in enumerate(masks) if any(m)]
    if not usable:
        return None
    mask = torch.tensor([masks[i] for i in usable])
    logits = qv[[selected[i] for i in usable]] @ cv.t() / 0.1
    return (torch.logsumexp(logits,1) - torch.logsumexp(logits.masked_fill(~mask,-torch.inf),1)).mean()


def audit(documents):
    groups = {}
    for split in ('train','validation','test','pilot'):
        ds = [d for d in documents if d['split'] == split]
        groups[split] = {
            'families': {d['family'] for d in ds},
            'uids': {s['uid'] for d in ds for r in d['graph']['relations'] for s in r['statements']},
            'relations': {key for d in ds for key in semantic_keys(document_graph(d),'edge')}}
    overlaps = {}
    for a,b in (('train','validation'),('train','test'),('train','pilot'),('validation','test')):
        overlaps[a+'__'+b] = {k:len(groups[a][k]&groups[b][k]) for k in groups[a]}
    if any(v['families'] or v['uids'] for v in overlaps.values()):
        raise ValueError('Document family or Statement leakage')
    return overlaps


def run(out_dir, *, source='reports/graph_search/subgraph_retrieval_v1',
        corpus='reports/graph_search/subgraph_pipeline_final_v1/documents.json',
        raw_parser=None, epochs=12, seeds=(0,1,2), resume_frozen=False):
    out, root = Path(out_dir), Path(source)
    previous=json.loads((out/'manifest.json').read_text()) if (out/'manifest.json').exists() else None
    if previous and not resume_frozen:
        raise ValueError('Refusing to overwrite an existing training run')
    if resume_frozen and (not previous or not previous.get('checkpoints_frozen') or previous['status']=='complete'):
        raise ValueError('Can only resume evaluation of a frozen, incomplete run')
    if previous:
        frozen=json.loads((out/'frozen-checkpoints.json').read_text())
        if any(digest(out/name)!=checksum for name,checksum in frozen.items()):
            raise ValueError('Frozen checkpoint bytes changed')
    raw_parser=Path(raw_parser) if raw_parser else out/'raw-parser'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    documents = json.loads(Path(corpus).read_text())
    empty_documents=[d['doc_id'] for d in documents if not d['graph']['relations']]
    documents=[d for d in documents if d['graph']['relations']]
    lexicon = json.loads((out/'lexicon.json').read_text())
    tasks = {s:json.loads((root/f'{s}-tasks.json').read_text()) for s in ('train','validation','test')}
    # Gold remains in this evaluation layer, never in graph tensors or LLM payloads.
    pilot = []
    for line in Path('datasets/graph_annotation/pilot_v1/annotations.jsonl').read_text().splitlines():
        t = json.loads(line)
        pilot.append({'task_id':t['id'],'question':t['question'],'language':'ru',
            'family':'previously_inspected_cobalt_book','query_graph':t['query_graph_draft'],
            'gold_sets':[[s['statement_uid'] for s in t['candidate_statements'] if s.get('exists_in_rel_graph')]]})
    manifest = {'status':'running','epochs':epochs,'seeds':list(seeds),
        'source_run':str(root),'corpus':str(corpus),'corpus_sha256':digest(corpus),
        'empty_documents_excluded_from_encoding':empty_documents,
        'lexicon_sha256':digest(out/'lexicon.json'),'split_audit':audit(documents),
        'text_encoder':TextFeatures.model_name,'hidden':64,'layers':2,'heads':4,
        'loss':'bidirectional clone alignment plus formal train-query alignment, equal weight',
        'learning_rate':0.001,'weight_decay':0.0001,'temperature':0.1,
        'selection':'validation exact-query combined known success@8, then recall@8',
        'pool':128,'node_matches':64,'edge_matches':256,'statements_per_rel':8,
        'synthetic_views':2,'train_split_only':True,
        'scientific_sufficiency_verified':False,'constraints_verified':False,
        'limitations':['Existing inspected 19-question formal test and 8-question single-book pilot.',
            'Lexical equivalence is not human verified; no new scientific facts are synthesized.',
            'Node/edge contrastive negatives concern closed formal matching only.',
            'Equal output size is not equal online/offline read cost.',
            'Constraints retained in graph; candidate scientific conditions are unverified.']}
    if previous:
        if previous['corpus_sha256']!=manifest['corpus_sha256'] or previous['lexicon_sha256']!=manifest['lexicon_sha256']:
            raise ValueError('Frozen run inputs changed')
        manifest=previous
        manifest['evaluation_source_checksums']={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    else:
        save_json(out/'manifest.json',manifest)
        implementation = out/'implementation'; implementation.mkdir()
        for p in Path(__file__).parent.glob('*.py'):
            shutil.copyfile(p,implementation/p.name)
        manifest['source_checksums'] = {p.name:digest(p) for p in Path(__file__).parent.glob('*.py')}
    import platform, subprocess
    manifest['python'] = platform.python_version(); manifest['torch'] = str(torch.__version__)
    manifest['git_revision'] = subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    manifest['git_dirty'] = bool(subprocess.check_output(['git','status','--porcelain','--','.'],text=True).strip())
    graphs = [document_graph(d) for d in documents]
    train_ids = [i for i,d in enumerate(documents) if d['split']=='train']
    val_ids = [i for i,d in enumerate(documents) if d['split'] in ('train','validation')]
    # Canonicalizing bilingual predicates reveals duplicates that raw REL IDs miss.
    # Decontaminate supervision by graph content, without inspecting question gold.
    held_out_keys={k for i,g in enumerate(graphs) if i not in train_ids for k in semantic_keys(g,'edge')}
    train_graphs={i:deepcopy(graphs[i]) for i in train_ids}
    for i,g in train_graphs.items():
        g['edges']=[e for e,k in zip(g['edges'],semantic_keys(g,'edge')) if k not in held_out_keys]
    manifest['canonical_relations_excluded_from_training']=sum(len(graphs[i]['edges'])-len(g['edges'])
                                                               for i,g in train_graphs.items())
    clones = {i:[clone_graph(train_graphs[i],lexicon,v) for v in (1,2)] for i in train_ids}
    manifest['synthetic_clone_counts'] = {
        'documents':len(train_ids)*2,
        'node_occurrences':sum(len(graphs[i]['nodes']) for i in train_ids)*2,
        'edge_occurrences':sum(len(train_graphs[i]['edges']) for i in train_ids)*2,
        'changed_node_labels':sum(a['label']!=b['label'] for i in train_ids for c in clones[i]
                                  for a,b in zip(graphs[i]['nodes'],c['nodes'])),
        'changed_edge_labels':sum(a['predicate']!=b['predicate'] for i in train_ids for c in clones[i]
                                  for a,b in zip(train_graphs[i]['edges'],c['edges']))}
    cache = out/'text-features.pt'
    if not cache.exists():
        shutil.copyfile(root/'text-features.pt',cache)
    text = TextFeatures(cache)
    started = time.monotonic()
    # Batch all missing frozen attributes before creating graph tensors.
    all_graphs = graphs + list(train_graphs.values()) + [g for values in clones.values() for g in values]
    all_graphs += [t['query_graph'] for ts in tasks.values() for t in ts] + [t['query_graph'] for t in pilot]
    text.prepare(all_graphs)
    prepared = [prepare(g,text) for g in graphs]
    tprepared = {i:prepare(g,text) for i,g in train_graphs.items()}
    cprepared = {i:[prepare(g,text) for g in clones[i]] for i in train_ids}
    qprepared = {s:[prepare(t['query_graph'],text) for t in ts] for s,ts in tasks.items()}
    train_queries = {i:[j for j,t in enumerate(tasks['train']) if t['family']==documents[i]['family']]
                     for i in train_ids}
    if not previous:
        manifest['attribute_preparation_seconds'] = time.monotonic()-started
    manifest['line_message_counts'] = {k:sum(p['line_cost'][k] for p in prepared)
                                      for k in ('proposed_line_messages','kept_line_messages')}
    nodes,edges = index_entries(documents)
    save_json(out/'nodes.json',nodes); save_json(out/'edges.json',edges)
    manifest['index_node_count'],manifest['index_edge_count'] = len(nodes),len(edges)
    manifest['index_known_statement_coverage'] = {s:mean(any(set(g)<={st['uid'] for e in edges for st in e['statements']}
        for g in t['gold_sets']) for t in ts) for s,ts in (('test',tasks['test']),('pilot',pilot))}
    save_json(out/'manifest.json',manifest)
    val_docs = [documents[i] for i in val_ids]; vn,ve = index_entries(val_docs)
    val_data = [prepared[i] for i in val_ids]
    results=[]
    for structure in (True,False):
        method = 'dual_gat' if structure else 'no_structure'
        for seed in seeds:
            if previous:
                # No retraining or selection after freezing; verify exact checkpoint bytes.
                path=out/f'{method}-{seed}.pt'
                if not path.exists():raise ValueError('Missing frozen checkpoint')
                continue
            torch.manual_seed(seed); rng=random.Random(seed)
            models={k:ItemEncoder(prepared[0][k][0].shape[1],structure=structure) for k in ('node','edge')}
            optimizers={k:torch.optim.AdamW(m.parameters(),lr=0.001,weight_decay=0.0001) for k,m in models.items()}
            best=(-1.,-1.); history=[]; started=time.monotonic()
            for epoch in range(epochs):
                order=train_ids.copy();rng.shuffle(order); losses={k:[] for k in models}
                for i in order:
                    view=(epoch+seed)%2
                    for kind,model in models.items():
                        model.train();count=tprepared[i][kind+'_count']
                        original=model(tprepared[i][kind])[:count]
                        clone=model(cprepared[i][view][kind])[:count]
                        keys=semantic_keys(train_graphs[i],kind)
                        chosen=rng.sample(range(count),min(96,count))
                        loss=(alignment_loss(clone,original,keys,chosen)+alignment_loss(original,clone,keys,chosen))/2
                        if train_queries[i]:
                            j=rng.choice(train_queries[i])
                            q=model(qprepared['train'][j][kind])[:qprepared['train'][j][kind+'_count']]
                            qloss=query_alignment(tasks['train'][j]['query_graph'],train_graphs[i],q,original,kind)
                            if qloss is not None: loss=(loss+qloss)/2
                        if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
                        optimizers[kind].zero_grad();loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizers[kind].step();losses[kind].append(float(loss.detach()))
                vectors=encode_index(models,val_data)
                rows=[metrics(t,retrieve(t['query_graph'],q,vectors,vn,ve,models))
                      for t,q in zip(tasks['validation'],qprepared['validation'])]
                score=(mean(r['combined_success_at_8'] for r in rows),mean(r['combined_recall_at_8'] for r in rows))
                history.append({'epoch':epoch+1,**{k+'_loss':mean(v) for k,v in losses.items()},
                                'validation_success_at_8':score[0],'validation_recall_at_8':score[1]})
                if score>best:
                    best=score; save(out/f'{method}-{seed}.pt',models,{'seed':seed,'epoch':epoch+1,
                        'corpus_sha256':manifest['corpus_sha256'],'lexicon_sha256':manifest['lexicon_sha256']})
                print(f'{method} seed={seed} epoch={epoch+1} validation={score}',flush=True)
            save_json(out/f'{method}-{seed}-training.json',history)
            models,metadata=load(out/f'{method}-{seed}.pt')
            duration=time.monotonic()-started;started=time.monotonic()
            vectors=encode_index(models,prepared);torch.save(vectors,out/f'{method}-{seed}-index.pt')
            save_json(out/f'{method}-{seed}-cost.json',{'training_validation_seconds':duration,
                'index_encoding_seconds':time.monotonic()-started,'selected_epoch':metadata['epoch']})
    # Freeze every checkpoint before examining either test or pilot outcomes.
    manifest['checkpoints_frozen']=True;save_json(out/'manifest.json',manifest)
    if not previous:
        save_json(out/'frozen-checkpoints.json',{p.name:digest(p) for p in out.glob('*.pt')
            if p.name!='text-features.pt'})
    while not (out/'preparation-manifest.json').exists():
        print('Checkpoints frozen; waiting for complete question enrichment run',flush=True)
        time.sleep(30)
    while not (Path(raw_parser)/'manifest.json').exists():
        print('Checkpoints frozen; waiting for contemporaneous raw parser control',flush=True)
        time.sleep(30)
    manifest['raw_parser_run']=str(raw_parser)
    parsed_raw=json.loads((Path(raw_parser)/'questions.json').read_text())
    parsed_enriched=json.loads((out/'questions.json').read_text())
    parser_quality=[]
    for mode,records in (('raw',parsed_raw),('enriched',parsed_enriched)):
        lookup={(r['split'],r['task_id'],r['language']):r for r in records}
        for split,ts in (('test',tasks['test']),('pilot',pilot)):
            gs=[]
            for t in ts:
                r=lookup[(split,t['task_id'],t['language'])];g=r['query_graph']
                gs.append(g)
                if split=='test':
                    try: exact=bool(g and equivalent(t['query_graph'],g))
                    except ValueError: exact=False
                    parser_quality.append({'mode':mode,'task_id':t['task_id'],'language':t['language'],
                        'schema_valid':g is not None,'exact':exact})
            all_graphs.extend(g for g in gs if g)
    text.prepare(all_graphs)
    save_json(out/'parser-quality.json',parser_quality)

    def evaluate(scope,ts,query_graphs,models,vectors,method,seed):
        rows=[];started=time.monotonic()
        for t,g in zip(ts,query_graphs):
            query_started=time.monotonic()
            result=retrieve(g,prepare(g,text),vectors,nodes,edges,models) if g else {}
            result.setdefault('cost',{})['retrieval_seconds']=time.monotonic()-query_started
            row=metrics(t,result);row['parse_error']=g is None;rows.append(row)
        save_json(out/f'{scope}-{method}-{seed}-traces.json',rows)
        for language in sorted({t['language'] for t in ts}):
            selected=[r for r in rows if r['language']==language]
            results.append({'scope':scope,'method':method,'seed':seed,'language':language,
                'queries':len(selected),'retrieval_seconds_total':time.monotonic()-started,**aggregate(selected)})
        save_json(out/'results.json',results)

    for method in ('dual_gat','no_structure','text_e5'):
        for seed in seeds if method!='text_e5' else (0,):
            if method=='text_e5':
                models=None;vectors=feature_index(prepared)
            else:
                models,_=load(out/f'{method}-{seed}.pt')
                vectors=torch.load(out/f'{method}-{seed}-index.pt',weights_only=True)
            for split,ts in (('test',tasks['test']),('pilot',pilot)):
                evaluate(split+'_exact',ts,[t['query_graph'] for t in ts],models,vectors,method,seed)
                for mode,records in (('raw',parsed_raw),('enriched',parsed_enriched)):
                    lookup={(r['split'],r['task_id'],r['language']):r for r in records}
                    evaluate(split+'_'+mode,ts,[lookup[(split,t['task_id'],t['language'])]['query_graph']
                                              for t in ts],models,vectors,method,seed)
    legacy=ExpansionSession(documents)
    for split,ts in (('test',tasks['test']),('pilot',pilot)):
        rows=[]
        for t in ts:
            started=time.monotonic();facts,cost=legacy.search(t['question'],k=128)
            entries=[{'statement':f} for f in facts]
            row=metrics(t,{'combined_evidence':entries});row['cost']=cost|{'seconds':time.monotonic()-started};rows.append(row)
        save_json(out/f'{split}-old_graph_core-traces.json',rows)
        for language in sorted({t['language'] for t in ts}):
            selected=[r for r in rows if r['language']==language]
            results.append({'scope':split+'_raw','method':'old_graph_core','seed':0,'language':language,
                'queries':len(selected),**aggregate(selected)})
    manifest['status']='complete'
    manifest['checkpoint_sha256']={p.name:digest(p) for p in out.glob('*.pt') if '-index' not in p.name and p.name!='text-features.pt'}
    save_json(out/'manifest.json',manifest);save_json(out/'results.json',results)
    for r in results:print(json.dumps(r),flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--epochs',type=int,default=12)
    parser.add_argument('--resume-frozen',action='store_true')
    args=parser.parse_args();run(args.out,epochs=args.epochs,resume_frozen=args.resume_frozen)
