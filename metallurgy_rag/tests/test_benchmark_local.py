import json

from pdfscan.rag.benchmark_local.protocol import (context_text, formulae, generation_messages,
    read_jsonl, tags)
from pdfscan.rag.benchmark_local.run import candidate_pool, selected_rankings, rerank_key, score_unique
from pdfscan.rag.benchmark_local.diagnostics import mechanical, quantities, clear_refusal
from pdfscan.rag.benchmark_local.numeric_audit import calculation_audit, result_values
from pdfscan.rag.benchmark_local.formula_audit import formula_tokens


def test_unicode_line_separator_is_not_a_jsonl_record(tmp_path):
    path = tmp_path/'source.jsonl'
    path.write_text(json.dumps({'text': 'Сталь\u2028Сплав'}, ensure_ascii=False)+'\n')
    assert read_jsonl(path) == [{'text': 'Сталь\u2028Сплав'}]


def test_generation_boundary_excludes_labels_and_graph_internals():
    text = context_text([{'text': 'Fe₂O₃ при 700 °C', 'context': 'Fe₂O₃ при 700 °C',
        'structured': {'unit_canonical': '°C', 'graph': {'query_graph': 'SECRET_TRACE'}}}])
    messages = generation_messages('Какой оксид?', text)
    assert '[E1]' in messages[1]['content']
    assert 'SECRET_TRACE' not in str(messages)
    assert 'reference_answer' not in str(messages)
    assert 'Fe₂O₃' in text and text.count('Fe₂O₃') == 1


def test_generation_language_follows_native_question_without_translation():
    messages = generation_messages('Which oxide forms?', '[E1] Fe2O3', language='en')
    assert 'Answer in English' in messages[0]['content']
    assert messages[1]['content'] == 'Question: Which oxide forms?\n\nSources:\n[E1] Fe2O3'
    assert 'Ответь по-русски' in generation_messages('Какой оксид?', '[E1] Fe2O3')[0]['content']


def test_channels_are_separate_and_parent_dedup_precedes_limit():
    raw = {'dense_text': [{'unit_id': 'a', 'parent_chunk_id': 'p'},
                          {'unit_id': 'b', 'parent_chunk_id': 'p'}, {'unit_id': 'c'}],
           'graph': [{'unit_id': 'g'}], 'gnn': [{'unit_id': 'n'}], 'bm25': [{'unit_id': 'c'}]}
    assert set(selected_rankings(raw, ('vector', 'gnn'))) == {'dense_text', 'gnn'}
    assert [r['unit_id'] for r in candidate_pool({'dense_text': raw['dense_text']}, 2)] == ['a', 'c']
    assert candidate_pool({'dense_text': raw['dense_text']}, 2)[0]['retrieval_channels'] == ['dense_text']


def test_numeric_is_not_automatically_a_calculation():
    assert not tags({'question': 'При какой температуре плавится?', 'reference_answer': '320 °C',
                     'reasoning': 'numeric'})['calculation_candidate']
    assert tags({'question': 'Во сколько раз выросло время?', 'reference_answer': 'С 1,5 до 13 лет',
                 'reasoning': 'numeric'})['calculation_candidate']
    assert formulae('Al₂O₃ и Fe2O3') == ['Al2O3', 'Fe2O3']


def test_same_statement_id_with_different_rendering_cannot_share_rerank_score():
    assert rerank_key({'unit_id': 'kg:1', 'text': 'A -> B'}) != rerank_key({'unit_id': 'kg:1', 'text': 'A does not cause B'})


def test_quantity_range_and_calculation_require_result_not_operands():
    assert quantities('20–23 % и 320 °С') == {(20.,23.,'%'), (320.,None,'°C')}
    row = {'id': 'MET-RU-0089', 'reference_answer': 'с 1,5 до 13 лет'}
    assert not mechanical(row, 'С 1,5 до 13 лет [E2]', 1)['calculation_verified']
    assert mechanical(row, '13/1,5 = 8,67 раза [E1]', 1)['calculation_verified']
    assert mechanical(row, '8,67 кг [E1]', 1)['calculation_verified'] is False
    assert mechanical(row, '13 лет [E2]', 1)['invalid_citation_count'] == 1


def test_refusal_rule_preserves_negative_answers_and_partial_answers():
    assert clear_refusal('В контексте нет ответа на этот вопрос.')
    assert clear_refusal('В контексте нет точной температуры обработки.')
    assert not clear_refusal('Нет, процесс проводится при атмосферном давлении [E1].')
    assert not clear_refusal('Температура 320 °C [E1]; давление не указано.')


def test_only_identical_cross_encoder_inputs_share_scores():
    class Reranker:
        def score(self, query, texts):
            assert texts == ['A causes B', 'A does not cause B']
            return [.9, .1]
    values, count = score_unique(Reranker(), 'Does A cause B?',
        ['A causes B', 'A does not cause B', 'A causes B'])
    assert values == [.9, .1, .9] and count == 2


def test_calculation_audit_binds_each_result_to_its_unit():
    row={'id':'CALC-RU-001','calculation_gold':{'expected_values':[8.66666667],
         'expected_unit':'раза','tolerance':.05}}
    assert calculation_audit(row,'13 / 1,5 = 8,67 раза [E1]')['verified']
    assert not calculation_audit(row,'8,67 кг. Срок вырос в 2 раза.')['verified']
    assert result_values('16–24 тыс. т','т') == [16000,24000]
    assert result_values('от 16 000 до 24 000 тонн','т') == [16000,24000]
    assert result_values('2423,15 К и 2473,15 К','К') == [2423.15,2473.15]
    assert not result_values('4,5 процентных пункта','%')
    assert result_values(r'$ \frac{13}{1,5} = 8,67 $ раз','раза') == [8.67]
    assert result_values(r'4,5 \text{процентных пункта}','процентных пункта') == [4.5]
    assert result_values(r'$1,6 \times 10^{4}$ т','т') == [16000]
    assert result_values('−356,44 кДж', 'кДж') == [-356.44]
    signed={'id':'signed','calculation_gold':{'expected_values':[-356.44],
        'expected_unit':'кДж','tolerance':.02}}
    assert calculation_audit(signed, '-356,44 кДж [E1]')['verified']
    assert not calculation_audit(signed, '356,44 кДж [E1]')['verified']
    assert result_values('30–36 месяцев','месяцев') == [30,36]
    assert result_values('40 g','г') == [40]
    assert result_values('-356.44 kJ','кДж') == [-356.44]


def test_formula_slice_includes_molecular_gases_and_ions_without_english_words():
    assert formula_tokens('Al₂O₃, O₂, H2, Fe3+; MetalGPT; 320 °C') == {'Al2O3','O2','H2','Fe3+'}


def test_report_does_not_treat_old_pilot_answer_variants_as_new_questions(tmp_path, monkeypatch):
    from pdfscan.rag.benchmark_local import report
    (tmp_path/'cases').mkdir()
    for i in range(3):
        row={'case':{'id':f'P01-{i}','dataset':'pilot_ru','question':'Формула кислорода?',
             'reference_answer':'O2','group_id':'source-1','task_type':'answerable','tags':{}},
             'question_key':'same-question','results':{'V':{'answer':{'text':'O₂ [E1]'},
             'grade':{'correctness':1,'hallucination':False,'refusal':False,'reason':'supported'},
             'source_document_hit_at_8':False},'B':{'error':'local model timeout'}}}
        (tmp_path/'cases'/f'{i}.json').write_text(json.dumps(row,ensure_ascii=False))
    monkeypatch.setattr(report,'load_cases',lambda _:[])
    result=report.collect(tmp_path)
    canonical=next(x for x in result['aggregates'] if x['subset']=='qa_pairs_24' and x['mode']=='V')
    assert canonical['n']==1 and canonical['fully_correct']==1
    assert canonical['document_hit_at_8'] is None
    assert len(result['examples'])==1
    failed=next(x for x in result['aggregates'] if x['subset']=='qa_pairs_24' and x['mode']=='B')
    assert failed['n']==failed['errors']==1 and failed['correctness']==0
    assert failed['hallucination_rate_among_graded'] is None


def test_all_generations_precede_grading_without_gold_in_generator(tmp_path,monkeypatch):
    from pdfscan.rag.benchmark_local import run
    events=[]
    class Calls:
        def call(self,messages,**kwargs):
            assert 'GOLD_SECRET' not in str(messages)
            events.append('generate')
            return {'text':'Ответ [E1]'}
    def grade(*args):
        assert events.count('generate')==2
        events.append('grade')
        return {'correctness':1,'hallucination':False}
    monkeypatch.setattr(run,'evaluate',grade)
    case={'id':'test','dataset':'main_ru','question':'Вопрос?','question_key':'q',
          'reference_answer':'GOLD_SECRET','task_type':'answerable'}
    found={'modes':{'V':{'context':'[E1] один','evidence':[]},'B':{'context':'[E1] два','evidence':[]}}}
    run.process_case(case,found,Calls(),tmp_path,oracle=False)
    assert events==['generate','generate','grade','grade']
