"""Post-hoc inspect the bounded GNN correction, without fitting or selecting."""
from __future__ import annotations

import json

import numpy as np
import torch

from full_corpus_search import RUN,OLD
from pdfscan.rag.query_subgraph.full_corpus import Store,lines,write_json
from pdfscan.rag.query_subgraph.model import load


def stats(values):
    values=values.double()
    energy=values.square().sum(1).mean()
    common=values.mean(0).square().sum()
    return dict(n=len(values),mean_norm=float(values.norm(dim=1).mean()),
        norm_of_mean=float(common.sqrt()),common_component_energy_fraction=float(common/energy),
        centered_rms_norm=float((energy-common).clamp_min(0).sqrt()))


def run():
    torch.set_num_threads(2)
    store=Store(RUN/'corpus.sqlite')
    n=store.db.execute('SELECT count(*) FROM candidates').fetchone()[0]
    sample=np.linspace(1,n,2048,dtype=int).tolist()
    source=store.prepared(sample)
    qp=torch.load(RUN/'prepared-queries.pt',weights_only=True)['queries']
    tasks=json.loads((RUN/'evaluation-inputs.json').read_text())
    native=[qp[(r['id'],'auto')] for r in tasks if r['group']=='native50_new_test_ru' and r['mode']=='auto']
    out={};deltas={}
    for name,path in [('frozen',OLD/'paired_gat-0.pt'),('expanded',RUN/'expanded-0.pt')]:
        models,_=load(path);out[name]={};deltas[name]={}
        for kind,model in models.items():
            delta=[]
            with torch.inference_mode():
                for start in range(0,len(source),128):delta.append(model(source[start:start+128],kind)[1])
                qd=model(native,kind)[1]
            delta=torch.cat(delta);deltas[name][kind]=delta
            out[name][kind]=dict(source=stats(delta),native_queries=stats(qd))
    overlaps={}
    for name in ('frozen','expanded'):
        rows=[r for r in lines(RUN/(name+'-0-traces.jsonl')) if r['group']=='native50_new_test_ru'
              and r['mode']=='auto' and r['method']==name]
        overlaps[name]=dict(mean_head_intersection=float(np.mean([len(set(r['node_uids'])&set(r['edge_uids'])) for r in rows])),
            mean_union=float(np.mean([r['returned_count'] for r in rows])),
            mean_fraction_shared_per_head=float(np.mean([len(set(r['node_uids'])&set(r['edge_uids']))/128 for r in rows])))
    value=dict(scope='Post-hoc seed0 diagnostic; 2048 evenly spaced corpus rows plus50 native automatic query graphs; no targets used for delta statistics.',
        residual=out,heads=overlaps,
        note='Common-component fraction is ||mean(delta)||² / mean(||delta||²). A high fraction indicates nearly shared correction, not a causal message-passing ablation.',
        settings_changed=False)
    write_json(RUN/'residual-probe.json',value);store.close();print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':run()
