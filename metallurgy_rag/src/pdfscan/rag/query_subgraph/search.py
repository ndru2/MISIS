"""Two graph-embedding rankings; retain their full union until the second stage."""
from __future__ import annotations

from collections import defaultdict

import torch


def materialize(order,scores,candidates,pool):
    found={};candidate_reads=statement_reads=0
    for i in order:
        candidate_reads+=1;c=candidates[i]
        for statement in c['statements']:
            statement_reads+=1;uid=statement['uid']
            entry=found.setdefault(uid,{'statement':statement,'score':float(scores[i]),'subgraphs':[]})
            if c['id'] not in entry['subgraphs']:entry['subgraphs'].append(c['id'])
            if len(found)>=pool:
                return list(found.values()),{'candidate_records_read':candidate_reads,'statement_records_read':statement_reads}
    return list(found.values()),{'candidate_records_read':candidate_reads,'statement_records_read':statement_reads}


def retrieve(scores,candidates,*,pool=128):
    lists={};cost={};matches={}
    for kind in ('node','edge'):
        values=scores[kind].flatten();order=torch.argsort(values,descending=True,stable=True).tolist()
        lists[kind],cost[kind]=materialize(order,values,candidates,pool)
        matches[kind]=[{'subgraph_id':candidates[i]['id'],'score':float(values[i])} for i in order[:pool]]
    union={};channels=defaultdict(list)
    for kind,entries in lists.items():
        for rank,item in enumerate(entries,1):
            uid=item['statement']['uid']
            entry=union.setdefault(uid,dict(item,score=0.,subgraphs=[]))
            entry['score']+=1/(60+rank)
            for candidate_id in item['subgraphs']:
                if candidate_id not in entry['subgraphs']:entry['subgraphs'].append(candidate_id)
            channels[uid].append(kind)
    combined=sorted(union.values(),key=lambda v:-v['score'])
    for entry in combined:entry['channels']=channels[entry['statement']['uid']]
    return {'node_evidence':lists['node'],'edge_evidence':lists['edge'],
            'candidate_evidence':combined,'node_matches':matches['node'],'edge_matches':matches['edge'],
            'cost':{'index_subgraphs_scored_per_channel':len(candidates),'pool_per_channel':pool,
                    'union_statements':len(combined),'channel_materialization':cost},
            'scientific_sufficiency_verified':False}


def metrics(task,gold,result):
    sets=[set(g) for g in gold['gold_sets']]
    row={'id':task['id'],'family':task['family'],'origin_group':task.get('origin_group',task['id']),
         'language':task.get('language','ru'),'split':task['split']}
    for channel,key in (('node','node_evidence'),('edge','edge_evidence'),('union','candidate_evidence')):
        ordered=[item['statement']['uid'] for item in result.get(key,[])]
        row[channel+'_uids']=ordered
        for k in (8,128,256):
            found=set(ordered[:k]);row[f'{channel}_success_at_{k}']=any(g<=found for g in sets)
            row[f'{channel}_recall_at_{k}']=max((len(g&found)/len(g) for g in sets),default=0.)
    row['cost']=result.get('cost',{})
    return row
