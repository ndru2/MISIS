from copy import deepcopy

import pytest

from pdfscan.rag.benchmark_local.full_gnn import native_case
from pdfscan.rag.benchmark_local.full_gnn_audit import known_source, stage_audit, MODES


def native_fixture():
    task={'id':'N50-x','language':'ru','question':'Куда направляют нити?'}
    gold={'doc_id':'Документ','sentence':'Нити направляют в камеру охлаждения.',
          'source_statement_uids':['s1']}
    original={'id':'x','language':'ru','question':task['question'],'is_translation':False,
              'origin':'native_russian_source_not_translation','source_dataset':'native_ru_corpus',
              'doc_id':'Документ'}
    return task,gold,original,{'text':gold['sentence']}


def test_native_subset_rejects_translations_and_cross_language_tasks():
    task,gold,original,source=native_fixture()
    assert native_case(task,gold,original,source)['question']==task['question']
    for field,value in [('is_translation',True),('language','en'),('source_dataset','translated')]:
        bad=dict(original,**{field:value})
        with pytest.raises(ValueError):native_case(task,gold,bad,source)
    with pytest.raises(ValueError):native_case(task,dict(gold,sentence='Fibres enter the cooling chamber.'),original,source)
    with pytest.raises(ValueError):native_case(task,dict(gold,doc_id='Другой документ'),original,source)


def test_known_source_uses_exact_address_or_source_text_with_document_identity():
    gold=native_fixture()[1]
    assert known_source({'unit_id':'kg:s1'},gold)
    assert known_source({'unit_id':'chunk1','doc_id':'Документ','parent_chunk_id':'p'},gold,
                        {'p':{'text':'Контекст. '+gold['sentence']}})
    assert not known_source({'unit_id':'chunk1','doc_id':'Другой','text':gold['sentence']},gold)
    assert not known_source({'unit_id':'chunk1','doc_id':'Документ','text':'Иная информация о нитях.'},gold)
    compound=dict(gold,sentence='Предыдущее предложение. '+gold['sentence'],evidence_quote=gold['sentence'])
    assert known_source({'unit_id':'chunk1','doc_id':'Документ','text':gold['sentence']},compound)


def test_stage_attribution_separates_hybrid_budget_loss_and_reranker_loss():
    gold=native_fixture()[1]
    gnn=[dict(unit_id='kg:s1',doc_id='Документ',text=gold['sentence']),
         dict(unit_id='kg:s2',doc_id='Документ',text='Другая информация.')]
    flat=[dict(unit_id='c1',doc_id='Другой',text='Неполная разметка не делает это отрицательным.')]
    retrieval={'raw':{'gnn':gnn,'dense_text':flat,'bm25':flat,'graph':[]},'modes':{}}
    for mode in MODES:
        ids=['kg:s1','kg:s2'] if mode=='N' else ['c1']
        retrieval['modes'][mode]=dict(candidate_ids=ids,evidence=[],context='',
            rerank=[dict(unit_id=uid,score=.1,disposition='below_threshold',input_tokens=25,input_truncated=False) for uid in ids],
            fusion={'parent_dedup_removed_ids':[],'budget_removed_ids':['kg:s1','kg:s2'] if mode=='VBN' else []})
    retrieval['gnn_trace']={'node_evidence':[{'statement':{'uid':'s1'}}],
                          'edge_evidence':[], 'query_graph':{},'parser_attempts':[],'cost':{}}
    stages=stage_audit(deepcopy(retrieval),gold,{})['modes']
    assert stages['N']['pool_known_source'] is True
    assert stages['N']['final_known_source'] is False
    assert stages['N']['known_reranker_drops'][0]['disposition']=='below_threshold'
    assert stages['VBN']['raw_known_source'] is True
    assert stages['VBN']['pool_known_source'] is False
    assert stages['VBN']['gnn_fusion_lost_ids']==['kg:s1','kg:s2']
