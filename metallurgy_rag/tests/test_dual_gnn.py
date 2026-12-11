from copy import deepcopy
from hashlib import sha256
import json

import pytest
import torch

from pdfscan.rag.dual_gnn.augmentation import base_lexicon, clone_graph, enrich, parse_enriched
from pdfscan.rag.dual_gnn.model import (ItemEncoder, alignment_loss, document_graph,
    line_links, load, prepare, save)
from pdfscan.rag.dual_gnn.search import encode_index, fact_ranking, index_entries, metrics, retrieve
from pdfscan.rag.subgraph_search.model import TextFeatures


def graph():
    return {'nodes':[{'id':'a','label':'iron','variable':False},
                     {'id':'b','label':'carbon','variable':False},
                     {'id':'c','label':'steel','variable':False}],
            'edges':[{'from':'a','predicate':'contain','to':'b'},
                     {'from':'c','predicate':'contain','to':'b'}],
            'constraints':[]}


def document():
    return {'doc_id':'book','family':'family','split':'train',
        'graph':{'nodes':[{'id':n['id'],'label':n['label']} for n in graph()['nodes']],
                 'relations':[{'source':e['from'],'target':e['to'],'predicate':e['predicate'],
                     'statements':[{'uid':str(i),'text':'fact','doc_id':'book','page':3}]}
                     for i,e in enumerate(graph()['edges'])]}}


def features():
    value=TextFeatures.__new__(TextFeatures)
    value.values={'passage: '+s:torch.eye(4)[i] for i,s in enumerate(['iron','carbon','steel','contain'])}
    value.values['passage: ']=torch.zeros(4)
    return value


class Client:
    def __init__(self,value):self.value=value;self.messages=[]
    def generate(self,messages,**kwargs):
        self.messages.append(messages)
        return json.dumps(self.value)


class SequenceClient(Client):
    def __init__(self,values):self.values=iter(values);self.messages=[]
    def generate(self,messages,**kwargs):
        self.messages.append(deepcopy(messages))
        return json.dumps(next(self.values))


def test_clones_keep_topology_constraints_and_do_not_modify_source():
    g=graph();g['constraints']=[{'text':'not above 900 C','scope':'a'}]
    copy=clone_graph(g,{'iron':['ferrous metal'],'contain':['include']},1)
    assert copy['nodes'][0]['label']=='ferrous metal'
    assert [(e['from'],e['to']) for e in copy['edges']]==[(e['from'],e['to']) for e in g['edges']]
    assert copy['constraints']==g['constraints']
    assert g['nodes'][0]['label']=='iron'
    with pytest.raises(ValueError,match='train'):
        base_lexicon([dict(document(),split='test')])


def test_document_model_input_has_no_gold_storage_or_statement_fields():
    d=document();d['answer']='secret';d['gold_sets']=[['0']]
    d['graph']['relations'][0]['statements'][0]['text']='secret'
    encoded=document_graph(d)
    assert 'secret' not in json.dumps(encoded)
    assert set(encoded)=={'nodes','edges','constraints'}
    assert 'uid' not in json.dumps(encoded)


def test_line_graph_encodes_endpoint_roles_and_never_drops_relation_items():
    g=graph();links,cost=line_links(g,max_incident=1)
    assert (0,1,3) in links # shared object -> shared object
    g['edges'][1]={'from':'b','predicate':'contain','to':'c'}
    other,_=line_links(g,max_incident=1)
    assert (0,1,2) in other # object -> subject
    assert {(i,i,4) for i in range(2)}<=set(links)


def test_node_and_edge_models_are_independent_and_receive_gradients():
    p=prepare(graph(),features())
    models={k:ItemEncoder(p[k][0].shape[1],hidden=16) for k in ('node','edge')}
    assert not ({id(x) for x in models['node'].parameters()} & {id(x) for x in models['edge'].parameters()})
    for kind,m in models.items():
        out=m(p[kind])[:p[kind+'_count']]
        loss=alignment_loss(out,out,list(range(len(out))),list(range(len(out))))
        loss.backward()
        assert any(x.grad is not None and x.grad.abs().sum()>0 for x in m.parameters())


def test_duplicate_semantic_items_are_multiple_positives():
    x=torch.tensor([[1.,0.],[1.,0.]],requires_grad=True)
    loss=alignment_loss(x,x,['same','same'],[0,1])
    assert loss.item()==pytest.approx(0.)


def test_structure_changes_entity_outputs():
    torch.manual_seed(12)
    p=prepare(graph(),features())
    model=ItemEncoder(8,hidden=16).eval()
    no_structure=ItemEncoder(8,hidden=16,structure=False).eval()
    no_structure.load_state_dict(model.state_dict())
    assert not torch.allclose(model(p['node']),no_structure(p['node']))


def test_round_robin_facts_and_limits_do_not_drop_unique_first_realizations():
    edges=[{'statements':[{'uid':'a'},{'uid':'b'}]},
           {'statements':[{'uid':'c'},{'uid':'a'}]}]
    result=fact_ranking([0,1],edges,3)
    assert [x['statement']['uid'] for x in result]==['a','c','b']
    _,cost=fact_ranking([0,1],edges,3,with_cost=True)
    assert cost['unique_relations_read']==2 and cost['statement_records_read']==3


def test_edge_scores_cannot_change_the_separate_node_channel():
    d=document();g=document_graph(d);p=prepare(g,features());nodes,edges=index_entries([d])
    vectors={'node':torch.nn.functional.normalize(p['node'][0][:3,:-4],dim=1),
             'edge':torch.nn.functional.normalize(p['edge'][0][:,:-4],dim=1)}
    first=retrieve(g,p,vectors,nodes,edges,models=None,pool=2)
    vectors['edge']=vectors['edge'].flip(0)
    second=retrieve(g,p,vectors,nodes,edges,models=None,pool=2)
    assert first['node_matches']==second['node_matches']
    assert first['node_evidence']==second['node_evidence']
    assert first['scientific_sufficiency_verified'] is False


def test_expansion_keeps_verbatim_original_and_rejects_foreign_terms():
    original='iron without carbon above 900 C'
    result=enrich(original,Client({'description':'Find iron at temperature','terms':[
        {'term':'iron','alternatives':['ferrous metal']}]}))
    assert result['original_question']==original
    assert result['semantic_equivalence_verified'] is False
    with pytest.raises(ValueError,match='not in original'):
        enrich(original,Client({'description':original,'terms':[{'term':'zinc','alternatives':[]}]}))


def test_numeric_and_negation_conditions_cannot_silently_disappear():
    value={'original_question':'iron above 900 C','description':'iron','terms':[]}
    with pytest.raises(ValueError,match='numeric'):
        parse_enriched(value,Client(graph()))
    value['original_question']='iron without carbon'
    with pytest.raises(ValueError,match='negation'):
        parse_enriched(value,Client(graph()))
    value['original_question']='iron -> ?entity:q1'
    assert parse_enriched(value,Client(graph()))[0]==graph()


def test_expansion_retry_corrects_contract_without_answer_or_gold():
    client=SequenceClient([{'description':'iron','terms':[{'term':'zinc','alternatives':[]}]},
                           {'description':'iron','terms':[{'term':'iron','alternatives':[]}]}])
    result=enrich('iron',client)
    assert result['original_question']=='iron' and len(client.messages)==2
    assert 'Validation error' in client.messages[1][-1]['content']
    assert len(client.expansion_attempts)==2 and client.expansion_attempts[0]['error']


def test_numeric_preservation_retry_is_bounded_and_explicit():
    fixed=graph();fixed['constraints']=[{'text':'above 900 C','scope':'a'}]
    client=SequenceClient([graph(),fixed])
    result,attempts=parse_enriched({'original_question':'iron above 900 C',
        'description':'iron above 900 C','terms':[]},client)
    assert result==fixed and len(attempts)==2
    assert client.condition_attempts[0]['error']
    assert 'failed preservation validation' in client.messages[1][-1]['content']


def test_other_constraints_do_not_hide_missing_negation():
    wrong=graph();wrong['constraints']=[{'text':'temperature','scope':'a'}]
    with pytest.raises(ValueError,match='negation'):
        parse_enriched({'original_question':'iron without carbon','description':'iron','terms':[]},Client(wrong))


def test_failed_parse_is_counted_as_zero_retrieval():
    task={'task_id':'x','language':'en','family':'f','gold_sets':[['a']]}
    result=metrics(task,{})
    assert result['combined_success_at_8'] is False
    assert result['combined_recall_at_128']==0


def test_bootstrap_groups_seeds_and_language_views_as_one_task():
    from pdfscan.rag.dual_gnn.analysis import paired_bootstrap
    left=[{'family':'f','task_id':'one','score':v} for v in [0.,1.,0.,1.]]
    right=[{'family':'f','task_id':'one','score':0.}]
    result=paired_bootstrap(left,right,'score')
    assert result['independent_formal_tasks']==1
    assert result['difference']==0.5
    assert result['bootstrap_95_interval']==[0.5,0.5]


def test_bootstrap_rejects_different_question_denominators():
    from pdfscan.rag.dual_gnn.analysis import paired_bootstrap
    with pytest.raises(ValueError,match='differ'):
        paired_bootstrap([{'family':'f','task_id':'one','score':1.}],
                         [{'family':'f','task_id':'two','score':1.}],'score')


def test_engine_replays_separate_channels_and_rejects_modified_index(tmp_path,monkeypatch):
    from pdfscan.rag.dual_gnn import engine
    d=document();g=document_graph(d);p=prepare(g,features());nodes,edges=index_entries([d])
    models={k:ItemEncoder(p[k][0].shape[1],hidden=16).eval() for k in ('node','edge')}
    save(tmp_path/'dual_gat-0.pt',models,{'corpus_sha256':'corpus'})
    torch.save(encode_index(models,[p]),tmp_path/'dual_gat-0-index.pt')
    for filename,value in [('nodes.json',nodes),('edges.json',edges),
                           ('manifest.json',{'status':'complete','corpus_sha256':'corpus'})]:
        (tmp_path/filename).write_text(json.dumps(value))
    filenames=['nodes.json','edges.json','dual_gat-0.pt','dual_gat-0-index.pt']
    (tmp_path/'integrity.json').write_text(json.dumps({'sha256':{
        f:sha256((tmp_path/f).read_bytes()).hexdigest() for f in filenames}}))
    monkeypatch.setattr(engine,'TextFeatures',lambda path:features())
    search=engine.DualGNN(tmp_path,expander=Client({'description':'iron','terms':[]}),parser=Client(g))
    result=search.search('iron',k=1,pool=2)
    assert result['node_matches'] and result['edge_matches']
    assert len(result['evidence'])==1
    assert result['evidence'][0]['statement']['page']==3
    (tmp_path/'edges.json').write_text('[]')
    with pytest.raises(ValueError,match='checksum'):
        engine.DualGNN(tmp_path)


def test_dual_backend_config_and_evidence_integration(monkeypatch):
    from pdfscan.rag import graph as adapter,retrieval
    class Reranker:
        def score(self,query,texts):return [0.9]*len(texts)
    def fake(query,**kwargs):
        assert kwargs['backend']=='dual_gnn'
        return [{'unit_id':'kg:one','unit_type':'graph_statement','doc_id':'book','pages':[3],
                 'text':'iron contains carbon','score':0.03,
                 'graph':{'backend':'dual_gnn','scientific_sufficiency_verified':False}}]
    monkeypatch.setattr(adapter,'search',fake)
    profile,evidence=retrieval.retrieve('iron',methods=['graph'],graph_backend='dual_gnn',
        dual_gnn_config={'run_dir':'local'},reranker=Reranker())
    assert profile.graph_settings['execution_mode']=='offline_dual_gnn_index'
    assert profile.graph_settings['checkpoint']=='dual_gat-0.pt'
    assert evidence[0].unit_id=='kg:one' and evidence[0].pages==(3,)
    with pytest.raises(ValueError,match='dual_gnn_config'):
        retrieval.retrieve('iron',methods=['graph'],graph_backend='dual_gnn')
    from pdfscan.rag.dual_gnn.engine import search
    with pytest.raises(ValueError,match='no query graph or gold'):
        search('iron',config={'run_dir':'x','gold_sets':[]})
def test_local_parser_uses_configured_host_and_model(monkeypatch):
    import httpx
    from pdfscan.rag.dual_gnn.augmentation import LocalJSON

    calls = []
    def post(url, *, json, **kwargs):
        calls.append((url, json))
        return httpx.Response(200, request=httpx.Request('POST', url), json={
            'model': json['model'], 'message': {'content': '{}'}})
    monkeypatch.setattr(httpx, 'post', post)
    monkeypatch.setenv('RAG_GRAPH_PARSER_URL', 'http://host.docker.internal:11434/')
    monkeypatch.setenv('RAG_GRAPH_PARSER_MODEL', 'parser-model')
    assert LocalJSON({}).generate([]) == '{}'
    assert calls[-1][0] == 'http://host.docker.internal:11434/api/chat'
    assert calls[-1][1]['model'] == 'parser-model'
    monkeypatch.delenv('RAG_GRAPH_PARSER_URL')
    monkeypatch.setenv('RAG_OLLAMA_URL', 'http://ollama:11434')
    LocalJSON({}).generate([])
    assert calls[-1][0] == 'http://ollama:11434/api/chat'
