from copy import deepcopy
import json

import pytest
import torch

from pdfscan.rag.query_subgraph.corpus import build_index,natural_pairs,statement_graph
from pdfscan.rag.query_subgraph.model import PairEncoder,paired_loss,prepare_from_spec,spec
from pdfscan.rag.query_subgraph.query import attach_hints,expand,lexical_entries
from pdfscan.rag.query_subgraph.search import retrieve


def document():
    statement={'uid':'source-1','sentence_uid':'sentence-1','doc_id':'book','page':7,
        'subject_frame':json.dumps({'text':'углерод','frame':[]}),
        'predicate_frame':json.dumps({'text':'снижает','frame':[]}),
        'object_frame':json.dumps({'text':'температуру плавления','frame':[]}),
        'sentence':'Углерод снижает температуру плавления исследуемого металлического сплава.',
        'text':'Углерод снижает температуру плавления.'}
    return {'doc_id':'book','family':'family','split':'train','graph':{
        'nodes':[{'id':'a','label':'присутствие'},{'id':'b','label':'температура'}],
        'relations':[{'source':'a','target':'b','predicate':'decrease','statements':[statement]}]}}


def graph():return build_index([document()])[0]['graph']


class TinyText:
    def vector(self,texts):
        values=[]
        for text in texts:
            value=torch.tensor([float(sum(text.encode())%11+1),1.,2.,3.])
            values.append(torch.nn.functional.normalize(value,dim=0))
        return torch.stack(values)


def test_source_index_keeps_qualifiers_direction_and_provenance_without_gold():
    d=document();before=deepcopy(d);index=build_index([d])
    assert d==before
    c=index[0]
    assert c['graph']['nodes'][0]['label']=='углерод'
    assert c['graph']['nodes'][1]['label']=='температуру плавления'
    assert c['statements'][0]['uid']=='source-1'
    assert c['graph']['edges'][0]['from']=='n0'


def test_polarity_and_quantity_are_explicit_rendering_views():
    d=document();r=d['graph']['relations'][0];s=r['statements'][0]
    s['predicate_frame']=json.dumps({'text':'не снижает','frame':[]})
    s['subject_frame']=json.dumps({'text':'сплав','frame':[{'text':'QUANTITYA','frame':[],
        'mask':{'kind':'quantity','canonical':'20 % Ni'}}]})
    g=statement_graph(s,r,{'a':'a','b':'b'})
    assert g['edges'][0]['polarity']=='negative'
    assert '20 % Ni' in g['nodes'][0]['label']
    assert 'QUANTITYA' in s['subject_frame']


def test_pairs_use_a_question_and_hide_the_unknown_effect_from_input():
    inputs,gold=natural_pairs(build_index([document()]))
    assert len(inputs)==2 and inputs[0]['query_graph']['edges'][0]['predicate_variable']
    assert 'снижает' not in inputs[0]['question']
    assert 'source-1' not in json.dumps(inputs)
    assert gold[0]['gold_sets']==[['source-1']]
    assert gold[0]['negative_candidate_ids']==[]


def test_pair_language_is_stored_per_source_not_last_processed_document():
    ru=document();ru['family']='b-russian'
    en=deepcopy(ru);en['family']='a-english';en['doc_id']='other'
    s=en['graph']['relations'][0]['statements'][0];s['uid']='english-1'
    s['subject_frame']=json.dumps({'text':'carbon','frame':[]})
    s['object_frame']=json.dumps({'text':'melting temperature','frame':[]})
    s['sentence']='Carbon decreases the melting temperature of the investigated metallic alloy.'
    inputs,_=natural_pairs(build_index([en,ru]))
    assert {r['language'] for r in inputs if r['question'].startswith('How')}=={'en'}
    assert {r['language'] for r in inputs if r['question'].startswith('Как')}=={'ru'}


def test_morphological_synonyms_preserve_verbatim_numbers_and_negation():
    entries=lexical_entries({'углерод / carbon':['углерод','carbon']})
    question='Как присутствие углерода не влияет на сплав при 900 °C?'
    result=expand(question,entries)
    assert result['original_question']==question
    assert result['terms'][0]['term']=='углерода'
    assert 'carbon' in result['terms'][0]['alternatives']
    assert question in result['expanded_question']


def test_gold_and_storage_addresses_are_not_model_features():
    g=graph();original=spec(g,question='Как влияет углерод?')
    g['gold_sets']=[['secret']];g['answer']='secret';g['target_uid']='secret'
    g['nodes'][0]['source_uid']='secret'
    assert spec(g,question='Как влияет углерод?')==original
    assert 'secret' not in json.dumps(original)


def test_two_encoders_have_identical_architecture_and_receive_pair_gradients():
    data=prepare_from_spec(spec(graph()),TinyText())
    models={k:PairEncoder(input_dim=8,hidden=16,output_dim=4) for k in ('node','edge')}
    assert models['node'].config==models['edge'].config
    assert sum(p.numel() for p in models['node'].parameters())==sum(p.numel() for p in models['edge'].parameters())
    for kind,model in models.items():
        q,qd=model([data],kind);c,cd=model([data],kind)
        loss=paired_loss(q,c,qd,cd);loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in model.parameters())
        assert torch.linalg.vector_norm(qd,dim=1).max()<=0.25
        assert torch.linalg.vector_norm(q,dim=1).item()==pytest.approx(1.)


def test_positive_only_objective_does_not_repel_duplicate_valid_pairs():
    vectors=torch.tensor([[1.,0.],[1.,0.]])
    assert paired_loss(vectors,vectors,torch.zeros_like(vectors),torch.zeros_like(vectors)).item()==0.


def test_role_messages_preserve_edge_direction():
    g=graph();forward=spec(g)
    g['edges'][0]['from'],g['edges'][0]['to']='n1','n0'
    reverse=spec(g)
    assert forward['links']!=reverse['links']
    assert forward['kinds']==reverse['kinds']


def test_first_filter_preserves_union_even_when_fusion_rank_changes():
    candidates=[{'id':'a','statements':[{'uid':'a'}]},{'id':'b','statements':[{'uid':'b'}]}]
    result=retrieve({'node':torch.tensor([2.,1.]),'edge':torch.tensor([1.,2.])},candidates,pool=1)
    assert {r['statement']['uid'] for r in result['candidate_evidence']}=={'a','b'}
    assert len(result['node_evidence'])==len(result['edge_evidence'])==1


def test_hints_add_attributes_without_new_asserted_edges():
    g=graph();enriched=attach_hints(g,{'original_question':'углерод','expanded_question':'углерод carbon',
                                     'terms':[{'term':'углерод','alternatives':['carbon']}]})
    assert enriched['edges']==g['edges'] and enriched['nodes']==g['nodes']
    assert enriched['lexical_hints'][0]['alternatives']==['carbon']


def test_retrieval_keeps_the_first_filter_union_for_its_reranker(monkeypatch):
    from pdfscan.rag import retrieval
    class Reranker:
        count=0
        def score(self,query,texts):self.count=len(texts);return [0.9]*len(texts)
    def fake(query,**kwargs):
        assert kwargs['backend']=='query_subgraph'
        return [{'unit_id':f'kg:{i}','unit_type':'graph_statement','doc_id':'book','pages':[7],
                 'text':f'fact {i}','score':1.,'graph':{'backend':'query_subgraph'}} for i in range(100)]
    monkeypatch.setattr(retrieval.graph,'search',fake)
    reranker=Reranker()
    profile,evidence=retrieval.retrieve('углерод',methods=['graph'],graph_backend='query_subgraph',
        query_subgraph_config={'run_dir':'local','pool':64},candidates=40,reranker=reranker)
    assert reranker.count==100 and len(evidence)==8
    assert profile.graph_settings['checkpoint']=='paired_gat-0.pt'
    assert evidence[0].pages==(7,)


def test_configuration_cannot_supply_gold_or_correct_query_graph():
    from pdfscan.rag.query_subgraph.engine import search
    with pytest.raises(ValueError,match='forbidden'):
        search('углерод',config={'run_dir':'local','gold_sets':[['target']]})
    from pdfscan.rag.retrieval import retrieve as rag_retrieve
    with pytest.raises(ValueError,match='query_subgraph_config'):
        rag_retrieve('углерод',methods=['graph'],graph_backend='query_subgraph')


def test_frozen_feature_cache_remains_readable_while_a_new_version_is_written(tmp_path,monkeypatch):
    from pdfscan.rag.query_subgraph.model import FrozenText
    cache=FrozenText(tmp_path/'features.pt');cache.values={'old':torch.ones(4)};cache.flush()
    original_save=torch.save;cache.values={'new':torch.zeros(4)}
    def observed_save(value,path):
        assert set(torch.load(cache.path,weights_only=True)['values'])=={'old'}
        original_save(value,path)
        assert set(torch.load(cache.path,weights_only=True)['values'])=={'old'}
    monkeypatch.setattr(torch,'save',observed_save)
    cache.flush()
    assert set(torch.load(cache.path,weights_only=True)['values'])=={'new'}
    assert not list(tmp_path.glob('*.tmp'))
