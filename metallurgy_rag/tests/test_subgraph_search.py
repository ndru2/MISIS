from copy import deepcopy
import json

import pytest
import torch

from pdfscan.rag.subgraph_search.benchmark import ExpansionSession, matches, evidence_sets
from pdfscan.rag.subgraph_search.index import build_index, tensor_spec
from pdfscan.rag.subgraph_search.model import GraphRetriever, save, load
from pdfscan.rag.subgraph_search.query import QuestionParser, parse_template, template_question, validate


def graph(reverse=False):
    return {'nodes': [{'id': 'a', 'label': 'iron', 'variable': False},
                       {'id': 'b', 'label': '?entity', 'variable': True}],
            'edges': [{'from': 'b' if reverse else 'a', 'predicate': 'contain',
                       'to': 'a' if reverse else 'b'}], 'constraints': []}


def document():
    return {'doc_id': 'book', 'split': 'train', 'graph': {
        'nodes': [{'id': n, 'label': label, 'kind': 'term'}
                  for n, label in [('a', 'iron'), ('b', 'carbon'), ('c', 'alloy')]],
        'relations': [{'source': a, 'target': b, 'predicate': pred, 'count': 1,
                       'statements': [{'uid': uid, 'sentence': uid, 'doc_id': 'book', 'page': 1}]}
                      for a, b, pred, uid in [('a', 'b', 'contain', 'one'),
                                              ('c', 'a', 'contain', 'two')]]}}


def test_pattern_labels_respect_direction_binding_and_alternatives():
    candidates = build_index([document()])
    singles = [c for c in candidates if len(c['graph']['edges']) == 1]
    assert sum(bool(matches(graph(), c['graph'])) for c in singles) == 1
    assert sum(bool(matches(graph(True), c['graph'])) for c in singles) == 1
    assert evidence_sets(graph(), [document()]) == [['one']]
    assert evidence_sets(graph(True), [document()]) == [['two']]


def test_parser_equivalence_checks_unknown_relation_and_answer_variable_flags():
    from pdfscan.rag.subgraph_search.query import equivalent
    first = graph(); second = graph()
    second['nodes'][0]['id'] = 'x'; second['edges'][0]['from'] = 'x'
    second['nodes'][1]['id'] = 'y'; second['edges'][0]['to'] = 'y'
    assert equivalent(first, second)
    second['edges'][0]['predicate_variable'] = True
    assert not equivalent(first, second)
    second = graph(); second['nodes'][1]['variable'] = False
    assert not equivalent(first, second)


def test_index_is_independent_of_questions_and_gold_and_input_order():
    doc = document()
    expected = build_index([doc])
    doc['gold'] = {'SECRET': 'answer'}
    doc['graph']['relations'].reverse(); doc['graph']['nodes'].reverse()
    assert build_index([doc]) == expected
    assert 'SECRET' not in json.dumps(expected)
    assert len(expected) == 3


def test_template_parser_keeps_distinct_answer_variables_and_connectivity():
    q = graph()
    q['nodes'].append({'id': 'c', 'label': '?entity', 'variable': True})
    q['edges'].append({'from': 'a', 'predicate': 'produce', 'to': 'c'})
    for language in ('en', 'ru'):
        parsed = parse_template(template_question(q, language))
        assert len(parsed['nodes']) == 3 and len(parsed['edges']) == 2
        assert parsed['edges'][0]['to'] != parsed['edges'][1]['to']
    with pytest.raises(ValueError, match='Unsupported text'):
        parse_template(template_question(q, 'ru') + ' при температуре 1200 °C')


def test_llm_parser_sees_only_question_and_preserves_constraints():
    q = graph(); q['constraints'] = [{'text': 'не выше 1200 °C', 'scope': 'a'}]
    class LLM:
        def generate(self, messages, **kwargs):
            assert messages[1]['content'] == 'вопрос без ответа'
            assert len(messages) == 2 and 'Statement' not in messages[1]['content']
            return '```json\n' + json.dumps(q) + '\n```'
    assert QuestionParser(LLM()).parse('вопрос без ответа') == q
    assert '1200' in json.dumps(tensor_spec(q), ensure_ascii=False)
    bad = graph(); bad['edges'][0]['to'] = 'unknown'
    with pytest.raises(ValueError):
        validate(bad)
    bad = graph(); bad['gold'] = ['secret']
    with pytest.raises(ValueError):
        validate(bad)


def test_parser_retry_uses_validation_feedback_and_never_gold():
    class LLM:
        calls = 0
        def generate(self, messages, **kwargs):
            self.calls += 1
            if self.calls == 1:
                invalid = graph(); invalid['edges'][0]['to'] = 'q99'
                return json.dumps(invalid)
            assert 'undeclared nodes q99' in messages[-1]['content']
            assert messages[1]['content'] == 'original question'
            assert not any('gold' in m['content'].lower() for m in messages)
            return json.dumps(graph())
    client = LLM(); parser = QuestionParser(client)
    assert parser.parse('original question') == graph()
    assert client.calls == 2 and len(parser.attempts) == 2
    assert parser.attempts[0]['validation_error'] and parser.attempts[1]['validation_error'] is None


def test_openrouter_client_is_explicit_and_sends_question_schema_only(monkeypatch):
    from pdfscan.rag.subgraph_search.openrouter import OpenRouterParserLLM
    import httpx
    captured = []
    def post(url, **kwargs):
        assert url == 'https://openrouter.ai/api/v1/chat/completions'
        assert kwargs['headers']['Authorization'] == 'Bearer test-secret'
        assert kwargs['json']['response_format']['json_schema']['strict'] is True
        assert kwargs['json']['reasoning'] == {'enabled': False}
        assert kwargs['json']['max_tokens'] == 900
        assert kwargs['json']['messages'][-1]['content'] == 'question'
        assert 'test-secret' not in json.dumps(kwargs['json'])
        captured.append(kwargs['json'])
        return httpx.Response(200, request=httpx.Request('POST', url), json={
            'model': 'test-model', 'provider': 'test', 'usage': {'total_tokens': 20},
            'choices': [{'message': {'content': json.dumps(graph())}, 'finish_reason': 'stop'}]})
    monkeypatch.setattr(httpx, 'post', post)
    client = OpenRouterParserLLM(model='test-model', api_key='test-secret')
    assert QuestionParser(client).parse('question') == graph()
    assert len(captured) == 1 and 'test-secret' not in json.dumps(client.usage)
    with pytest.raises(ValueError, match='configured'):
        OpenRouterParserLLM(model='test-model', api_key='')


def prepared(g):
    spec = tensor_spec(g)
    texts = {'iron': [1., 0.], '': [0., 0.], 'contain': [0., 1.]}
    x = torch.tensor([texts[t] + f for t, f in zip(spec['texts'], spec['flags'])])
    attrs = torch.zeros(len(spec['links']), 68)
    for i, kind in enumerate(spec['kinds']): attrs[i, kind] = 1
    return x, torch.tensor(spec['links']).t(), attrs


def test_gat_uses_direction_while_structure_ablation_erases_it():
    torch.manual_seed(4)
    graphs = [prepared(graph()), prepared(graph(True))]
    model = GraphRetriever(input_dim=6, hidden=16).eval()
    vectors = model.encode(graphs, query=True)
    assert not torch.allclose(vectors[0], vectors[1], atol=1e-6)
    ablation = GraphRetriever(input_dim=6, hidden=16, structure=False).eval()
    vectors = ablation.encode(graphs, query=True)
    assert torch.allclose(vectors[0], vectors[1], atol=1e-6)


def test_checkpoint_reloads_exact_graph_scores(tmp_path):
    model = GraphRetriever(input_dim=6, hidden=16).eval()
    data = [prepared(graph())]
    save(tmp_path/'model.pt', model, {'experiment': 'test'})
    other, metadata = load(tmp_path/'model.pt')
    assert metadata['experiment'] == 'test'
    assert torch.equal(model.encode(data), other.encode(data))


def test_old_expansion_control_reads_real_facts_without_gnn():
    session = ExpansionSession([document()])
    facts, counts = session.search('iron contain', k=1)
    assert len(facts) == 1 and facts[0]['uid'] in {'one', 'two'}
    assert counts['edges_read'] > 0 and counts['statements_read'] > 0


def test_output_budget_is_not_filled_with_duplicate_statements():
    from pdfscan.rag.subgraph_search.benchmark import scored_rows
    candidates = build_index([document()])
    task = {'task_id': 'x', 'family': 'book', 'shape': 'single', 'language': 'en',
            'gold_sets': [['one']]}
    rows = scored_rows([task], torch.tensor([[1., 2., 3.]]), candidates, k=1)
    assert len(rows[0]['returned_uids']) == 1


def test_retrieval_rejects_missing_subgraph_config_before_external_calls():
    from pdfscan.rag.graph import search
    with pytest.raises(ValueError, match='subgraph_config'):
        search('test', backend='subgraph')


def test_subgraph_backend_passes_through_fusion_and_preserves_evidence(monkeypatch):
    from pdfscan.rag import graph as graph_adapter, retrieval
    class Reranker:
        model_name = 'test'
        def score(self, query, texts): return [0.9] * len(texts)
    def fake_search(query, **kwargs):
        assert kwargs['backend'] == 'subgraph'
        assert kwargs['subgraph_config'] == {'run_dir': 'local_index'}
        return [{'unit_id': 'kg:one', 'unit_type': 'graph_statement', 'doc_id': 'book',
                 'pages': [4], 'text': 'iron contains carbon', 'score': 0.8,
                 'graph': {'backend': 'subgraph', 'subgraph_id': 's', 'constraints_status': 'unverified'}}]
    monkeypatch.setattr(graph_adapter, 'search', fake_search)
    profile, evidence = retrieval.retrieve('iron', methods=['graph'], graph_backend='subgraph',
        subgraph_config={'run_dir': 'local_index'}, reranker=Reranker())
    assert profile.graph_settings['execution_mode'] == 'offline_subgraph_index'
    assert len(evidence) == 1 and evidence[0].unit_id == 'kg:one'
    assert evidence[0].structured['graph']['constraints_status'] == 'unverified'
    assert evidence[0].pages == (4,)
    with pytest.raises(ValueError, match='subgraph_config'):
        retrieval.retrieve('iron', methods=['graph'], graph_backend='heuristic',
                           subgraph_config={'run_dir': 'local_index'})


def test_engine_accepts_supplied_query_and_checks_index_encoder_hash(tmp_path, monkeypatch):
    from hashlib import sha256
    from pdfscan.rag.subgraph_search import engine
    candidates = build_index([document()])
    data = tmp_path/'candidates.json'; data.write_text(json.dumps(candidates))
    model = GraphRetriever(input_dim=6, hidden=16).eval()
    path = tmp_path/'gat-0.pt'
    save(path, model, {'manifest': {'source_run': 'test', 'corpus_sha256': 'old'}})
    torch.save(torch.randn(len(candidates), 16), tmp_path/'gat-0-index.pt')
    manifest = {'status': 'complete', 'candidate_count': len(candidates),
                'encoder_sha256': {'gat-0.pt': sha256(path.read_bytes()).hexdigest()},
                'candidate_sha256': sha256(data.read_bytes()).hexdigest()}
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    class Features:
        def __init__(self, path): pass
        def prepare(self, graphs): return [prepared(graph()) for _ in graphs]
    monkeypatch.setattr(engine, 'TextFeatures', Features)
    search = engine.SubgraphSearch(tmp_path, parser=object())
    result = search.search('iron', query_graph=graph(), k=1)
    assert len(result['evidence']) == 1 and result['query_graph_provenance'] == 'supplied'
    assert result['cost']['index_candidates_scored'] == len(candidates)
    assert result['scientific_sufficiency_verified'] is False
    data.write_text(data.read_text()+' ')
    with pytest.raises(ValueError, match='checksum'):
        engine.SubgraphSearch(tmp_path, parser=object())
