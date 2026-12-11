"""Shared-query/index graph encoders with frozen E5 geometry and paired learning."""
from __future__ import annotations

import math
import os
from pathlib import Path
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from pdfscan.rag.learned_graph.features import EDGE_DIM
from pdfscan.rag.learned_graph.policy import GATLayer

FORMAT='question-subgraph-positive-pairs-v1'


class FrozenText:
    model_name='intfloat/multilingual-e5-base'
    max_length=512

    def __init__(self,path):
        self.path=Path(path);self.values={};self.model=self.tokenizer=None
        self.stats={'new_texts_encoded':0,'texts_truncated':0}
        if self.path.exists():
            data=torch.load(self.path,weights_only=True)
            if data['max_length']!=self.max_length or data['model']!=self.model_name:
                raise ValueError('Frozen E5 preprocessing mismatch')
            self.values=data['values'];self.stats=data['stats']

    def ensure(self,texts):
        missing=sorted(set(texts)-self.values.keys())
        if not missing:return
        if self.model is None:
            from transformers import AutoModel,AutoTokenizer
            self.tokenizer=AutoTokenizer.from_pretrained(self.model_name,local_files_only=True)
            self.model=AutoModel.from_pretrained(self.model_name,local_files_only=True).eval()
        for start in range(0,len(missing),24):
            chunk=missing[start:start+24]
            encoded=self.tokenizer(chunk,padding=True,truncation=True,max_length=self.max_length,return_tensors='pt')
            lengths=self.tokenizer(chunk,truncation=False)['input_ids']
            self.stats['texts_truncated']+=sum(len(v)>self.max_length for v in lengths)
            with torch.no_grad():
                hidden=self.model(**encoded).last_hidden_state
                mask=encoded['attention_mask'].unsqueeze(-1)
                vectors=F.normalize((hidden*mask).sum(1)/mask.sum(1),dim=-1)
            self.values.update(zip(chunk,vectors.cpu()));self.stats['new_texts_encoded']+=len(chunk)
            if start%240==0:
                print(f'Frozen E5 {start}/{len(missing)}',flush=True)
                self.flush()
        self.flush()

    def flush(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        # Readers must see either complete version, including concurrent requests.
        fd,temporary=tempfile.mkstemp(dir=self.path.parent,prefix=self.path.name+'.',suffix='.tmp')
        os.close(fd)
        try:
            torch.save({'model':self.model_name,'max_length':self.max_length,
                        'values':self.values,'stats':self.stats},temporary)
            os.replace(temporary,self.path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def vector(self,texts):
        self.ensure(texts)
        return torch.stack([self.values[v] for v in texts])


def spec(graph,*,question=None):
    """Only semantic attributes enter tensors. Storage IDs/gold fields are ignored."""
    texts=[];flags=[];links=[];kinds=[];entity=[];relations=[]
    idx={n['id']:i for i,n in enumerate(graph['nodes'])}
    for i,n in enumerate(graph['nodes']):
        texts.append('' if n.get('variable') else n['label'])
        flags.append([1.,0.,float(n.get('variable',False)),0.])
        if not n.get('variable'):entity.append(i)
    for edge in graph['edges']:
        i=len(texts);relations.append(i)
        texts.append(edge['predicate']+' [polarity: '+edge.get('polarity','unknown')+']')
        flags.append([0.,1.,float(edge.get('predicate_variable',False)),0.])
        for a,b,kind in ((idx[edge['from']],i,0),(i,idx[edge['to']],1),
                         (i,idx[edge['from']],2),(idx[edge['to']],i,3)):
            links.append([a,b]);kinds.append(kind)
    for constraint in graph.get('constraints',[]):
        if not constraint.get('text'):continue
        i=len(texts);texts.append(constraint['text']);flags.append([0.,0.,0.,1.])
        scope=constraint.get('scope','')
        targets=[idx[scope]] if scope in idx else (
            [relations[int(scope.split(':')[1])]] if scope.startswith('edge:') and
            scope.split(':')[1].isdigit() and int(scope.split(':')[1])<len(relations) else relations)
        for j in targets:links.extend([[i,j],[j,i]]);kinds.extend([4,4])
    context=graph.get('context','')
    if context:
        i=len(texts);texts.append(context);flags.append([0.,0.,0.,1.])
        for j in relations:links.extend([[i,j],[j,i]]);kinds.extend([4,4])
    for i in range(len(texts)):links.append([i,i]);kinds.append(5)
    if question is not None:
        # Correct E5 retrieval roles share exactly the same frozen model weights.
        base='query: '+question
        hints=graph.get('lexical_hints',[])
        if hints:base+=' '+ '; '.join(' / '.join([h['term']]+h['alternatives']) for h in hints)
    else:
        nodes={n['id']:n['label'] for n in graph['nodes']}
        triples='; '.join(nodes[e['from']]+' '+e.get('canonical_predicate',e['predicate'])+' '+nodes[e['to']]
                         for e in graph['edges'])
        base='passage: '+(context+'\n'+triples if context else triples)
    return {'texts':['passage: '+t for t in texts],'flags':flags,'links':links,'kinds':kinds,
            'node':entity or relations,'edge':relations,'base':base}


def prepare_from_spec(s,text):
    attrs=torch.zeros(len(s['links']),EDGE_DIM)
    for i,kind in enumerate(s['kinds']):attrs[i,kind]=1.
    return {'x':torch.cat([text.vector(s['texts']),torch.tensor(s['flags'])],1),
            'links':torch.tensor(s['links']).t().long(),'attrs':attrs,
            'node':torch.tensor(s['node']).long(),'edge':torch.tensor(s['edge']).long(),
            'base':text.vector([s['base']])[0]}


def pack(graphs,kind,structure):
    xs=[];edges=[];attrs=[];selected=[];groups=[];offset=0
    for i,g in enumerate(graphs):
        xs.append(g['x']);selected.extend((g[kind]+offset).tolist());groups.extend([i]*len(g[kind]))
        if structure:edges.append(g['links']+offset);attrs.append(g['attrs'])
        else:
            edges.append(torch.arange(len(g['x'])).repeat(2,1)+offset)
            attrs.append(torch.zeros(len(g['x']),EDGE_DIM))
        offset+=len(g['x'])
    return torch.cat(xs),torch.cat(edges,1),torch.cat(attrs),torch.tensor(selected),torch.tensor(groups)


class PairEncoder(nn.Module):
    def __init__(self,input_dim=772,hidden=64,output_dim=768,structure=True,residual_bound=0.25):
        super().__init__()
        self.config=dict(input_dim=input_dim,hidden=hidden,output_dim=output_dim,
                         structure=structure,residual_bound=residual_bound)
        self.project=nn.Linear(input_dim,hidden)
        self.layers=nn.ModuleList([GATLayer(hidden,4,0.1) for _ in range(2)])
        self.norms=nn.ModuleList([nn.LayerNorm(hidden) for _ in range(2)])
        self.readout=nn.Linear(hidden,output_dim)
        nn.init.normal_(self.readout.weight,std=0.005);nn.init.zeros_(self.readout.bias)

    def forward(self,graphs,kind):
        x,edges,attrs,selected,groups=pack(graphs,kind,self.config['structure'])
        h=F.elu(self.project(x))
        for layer,norm in zip(self.layers,self.norms):h=norm(h+F.elu(layer(h,edges,attrs)))
        pooled=h.new_zeros(len(graphs),h.shape[1]).index_add_(0,groups,h[selected])
        pooled=pooled/torch.bincount(groups,minlength=len(graphs)).clamp_min(1).unsqueeze(1)
        delta=self.config['residual_bound']*torch.tanh(self.readout(pooled))/math.sqrt(self.config['output_dim'])
        base=torch.stack([g['base'] for g in graphs])
        return F.normalize(base+delta,dim=-1),delta

    @torch.no_grad()
    def encode(self,graphs,kind,batch_size=64):
        self.eval()
        return torch.cat([self(graphs[i:i+batch_size],kind)[0] for i in range(0,len(graphs),batch_size)])


def paired_loss(q,c,qd,cd):
    # Only explicitly constructed positive question/source pairs are supervised.
    # Other retrieved candidates remain unknown, never implicit false negatives.
    attraction=(1-(q*c).sum(-1)).mean()
    anchor=0.1*(qd.square().sum(-1).mean()+cd.square().sum(-1).mean())
    return attraction+anchor


def save(path,models,metadata):
    torch.save({'format':FORMAT,'models':{k:{'config':m.config,'weights':m.state_dict()}
        for k,m in models.items()},'metadata':metadata},path)


def load(path):
    value=torch.load(path,weights_only=True,map_location='cpu')
    if value['format']!=FORMAT:raise ValueError('Wrong question/subgraph checkpoint format')
    models={}
    for kind,item in value['models'].items():
        model=PairEncoder(**item['config']);model.load_state_dict(item['weights']);model.eval();models[kind]=model
    if models['node'].config!=models['edge'].config:raise ValueError('Node/edge architecture mismatch')
    return models,value['metadata']
