from copy import deepcopy
import json

import pytest
import torch

from pdfscan.rag.learned_graph.data import masked_bce, synthetic_task, training_states
from pdfscan.rag.learned_graph.environment import Budget, Environment, Snapshot, relation_id
from pdfscan.rag.learned_graph.evaluate import metrics
from pdfscan.rag.learned_graph.features import tensorize
from pdfscan.rag.learned_graph.policy import GATLayer, NavigationPolicy, BaselinePolicy, rollout
from pdfscan.rag.learned_graph.train import load_checkpoint, save_checkpoint, train


def make_env(seed=1, **kwargs):
    task = synthetic_task(seed, split='train')
    return task, Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'], **kwargs)


def test_local_split_groups_duplicate_books_and_excludes_pilot():
    from pdfscan.rag.learned_graph.own_data import family_id, select_documents
    assert family_id('folder__Book title_ab1dba06') == family_id('other__Book title_4343b26a')
    docs = [{'doc_id': f'folder__document {i}_ab1dba06', 'statements': 500}
            for i in range(9)]
    docs.append({'doc_id': 'other__document 1_4343b26a', 'statements': 600})
    selected = select_documents(docs, {'document 0'}, counts=(3, 2, 2))
    assert len({d['family'] for d in selected}) == 7
    assert all(d['family'] != 'document 0' for d in selected)
    assert selected == select_documents(list(reversed(docs)), {'document 0'}, counts=(3, 2, 2))


def test_local_cleaning_removes_cross_split_relations_and_sentence_duplicates():
    from pdfscan.rag.learned_graph.own_data import clean_splits
    def document(split, rels):
        return {'split': split, 'graph': {'nodes': [{'id': n} for n in 'abcdef'],
                                         'relations': rels}}
    def rel(a, b, uid, text):
        return {'source': a, 'target': b, 'predicate': 'use', 'count': 1,
                'statements': [{'uid': uid, 'sentence': text}]}
    docs = [document('train', [rel('a', 'b', '1', 'unique'),
                               rel('c', 'd', '2', 'Repeated sentence!'),
                               rel('e', 'f', '3', 'keep train')]),
            document('test', [rel('a', 'b', '4', 'different sentence'),
                              rel('a', 'f', '5', 'repeated SENTENCE'),
                              rel('b', 'e', '6', 'keep test')])]
    cleaned, stats = clean_splits(docs)
    assert stats == {'cross_split_relation_keys_removed': 1,
                     'cross_split_sentence_hashes_removed': 1}
    assert [[r['statements'][0]['uid'] for r in d['graph']['relations']]
            for d in cleaned] == [['3'], ['6']]
    assert len(docs[0]['graph']['relations']) == 3


def test_finetuning_copies_weights_without_mutating_parent():
    records = training_states([synthetic_task(0, split='train')])
    parent = NavigationPolicy(variant='mlp')
    before = {k: v.detach().clone() for k, v in parent.state_dict().items()}
    copy, _ = train(records, variant='mlp', seed=7, epochs=1, lr=0, initial_model=parent)
    assert all(torch.equal(before[k], v) for k, v in copy.state_dict().items())
    child, history = train(records, variant='mlp', seed=7, epochs=1, initial_model=parent)
    assert history['initialization'] == 'pretrained_weights'
    assert all(torch.equal(before[k], v) for k, v in parent.state_dict().items())
    assert any(not torch.equal(before[k], v) for k, v in child.state_dict().items())
    with pytest.raises(ValueError, match='same model configuration'):
        train(records, variant='gat', epochs=1, initial_model=parent)


def test_formal_labeller_rejects_unreviewed_scientific_questions():
    from pdfscan.rag.learned_graph.public_data import label_states
    with pytest.raises(ValueError, match='restricted to exact formal'):
        label_states([{'origin': 'manually_authored_from_live_graph_evidence',
                       'split': 'train', 'training_eligible': True}], Budget())


def test_future_statement_text_is_hidden_and_ids_are_not_features():
    task, env = make_env()
    changed = deepcopy(task)
    for rel in changed['graph']['relations']:
        for st in rel['statements']:
            st['text'] = 'SECRET FUTURE ANSWER'
    other = Environment(Snapshot(changed['graph']), changed['query_graph'], changed['seeds'])
    before, after = env.observation(), other.observation()
    assert before == after and not before['evidence']
    assert 'SECRET' not in json.dumps(before)
    assert torch.equal(tensorize(before)['x'], tensorize(after)['x'])


def test_replay_and_direction_and_no_repetition():
    task, env = make_env()
    other = Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'])
    action = next(a for a in env.actions() if a['direction'] == 'reverse')
    env.step(action['id']); other.step(action['id'])
    assert env.observation() == other.observation()
    assert env.trace == other.trace
    assert action['source'] != action['traversal_from']
    assert env.trace[0]['relation']['source'] == action['source']
    with pytest.raises(ValueError, match='not available'):
        env.step(action['id'])


def test_budget_includes_candidates_and_statements():
    _, env = make_env(budget=Budget(expansions=1, edges=2, statements=1, neighbours=2))
    assert env.counters['edges'] == 2
    env.step(env.actions()[0]['id'])
    assert env.reason == 'budget_exhausted'
    assert env.counters['edges'] <= 2 and env.counters['statements'] <= 1
    assert env.counters['neighbour_truncations'] > 0
    with pytest.raises(ValueError, match='terminated'):
        env.step('STOP')


def test_stop_and_empty_seeds_are_not_success_labels():
    task, env = make_env()
    env.step('STOP')
    result = env.result()
    assert result['reason'] == 'policy_stop'
    assert metrics(result, task['gold']['evidence_sets'])['known_evidence_success'] is False
    empty = Environment(Snapshot(task['graph']), task['query_graph'], [])
    assert empty.reason == 'no_seeds' and empty.counters['edges'] == 0


def test_branch_can_expand_both_sides_of_same_root():
    task, env = make_env(seed=2)
    for key in task['gold']['relation_ids']:
        env.step(key)
    assert metrics(env.result(), task['gold']['evidence_sets'])['known_evidence_success']
    assert len(env.selected) > 1


def test_unknown_labels_do_not_produce_gradients():
    logits = torch.tensor([0.2, -0.4, 1.0], requires_grad=True)
    masked_bce(logits, [1, None, 0]).backward()
    assert logits.grad[1] == 0 and logits.grad[0] != 0 and logits.grad[2] != 0
    with pytest.raises(ValueError):
        masked_bce(logits, [1])


def test_native_gat_equal_attention_is_incoming_average():
    layer = GATLayer(hidden=2, heads=1, dropout=0)
    with torch.no_grad():
        layer.node.weight.copy_(torch.eye(2))
        layer.edge.weight.zero_()
        layer.att_src.zero_(); layer.att_dst.zero_(); layer.att_edge.zero_()
    x = torch.tensor([[1., 3.], [5., 7.]], requires_grad=True)
    edges = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 1]])
    attrs = torch.zeros(4, layer.edge.in_features)
    out = layer(x, edges, attrs)
    assert torch.allclose(out, torch.tensor([[3., 5.], [3., 5.]]))
    out.sum().backward()
    assert torch.isfinite(x.grad).all()


def test_query_changes_model_input_and_scores():
    torch.manual_seed(0)
    _, env = make_env()
    first = env.observation()
    second = deepcopy(first)
    second['query_graph']['edges'][0]['predicate'] = 'other_relation'
    model = NavigationPolicy(dropout=0).eval()
    a, _ = model(tensorize(first)); b, _ = model(tensorize(second))
    assert not torch.allclose(a, b)


def test_training_rejects_noneligible_and_automatic_real_labels():
    task = synthetic_task(1, split='train')
    task['origin'] = 'real_graph'
    with pytest.raises(ValueError, match='restricted'):
        training_states([task])
    with pytest.raises(ValueError, match='eligibility'):
        train([{'split': 'train', 'training_eligible': False}])
    with pytest.raises(ValueError, match='provenance'):
        train([{'split': 'train', 'training_eligible': True, 'review_decision': 'accept'}])


def test_checkpoint_roundtrip_and_no_fallback(tmp_path):
    torch.manual_seed(3)
    model = NavigationPolicy(dropout=0)
    path = tmp_path / 'model.pt'
    save_checkpoint(path, model, {'seed': 3})
    loaded, metadata = load_checkpoint(path)
    _, env = make_env()
    model.eval()
    assert torch.equal(model(tensorize(env.observation()))[0],
                       loaded(tensorize(env.observation()))[0])
    assert metadata['seed'] == 3
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / 'absent.pt')


def test_invalid_snapshot_and_query_rejected():
    task = synthetic_task(2)
    graph = deepcopy(task['graph'])
    graph['relations'][0]['source'] = 'missing'
    with pytest.raises(ValueError, match='endpoint'):
        Snapshot(graph)
    query = deepcopy(task['query_graph']); query['gold'] = {'answer': 42}
    with pytest.raises(ValueError, match='Only'):
        Environment(Snapshot(task['graph']), query, task['seeds'])


def test_baselines_obey_same_environment_limits():
    for name in ('bfs', 'random', 'heuristic'):
        task, env = make_env(budget=Budget(expansions=2))
        result = rollout(env, BaselinePolicy(name))
        assert result['used']['expansions'] == 2
        assert result['reason'] == 'budget_exhausted'


def test_partial_gold_supports_alternative_sets():
    result = {'evidence': [{'uid': 'b'}, {'uid': 'unknown'}]}
    assert metrics(result, [['a'], ['b']])['evidence_recall'] == 1
    assert metrics(result, [['a'], ['b']])['known_evidence_success']


def test_learned_adapter_preserves_sources_and_marks_offline_mode(tmp_path):
    from pdfscan.rag import graph, retrieval
    task, env = make_env(seed=0)
    # A constant policy makes this an integration contract test, not a learning test.
    model = NavigationPolicy(dropout=0)
    checkpoint = tmp_path / 'model.pt'
    save_checkpoint(checkpoint, model, {'stop_threshold': 1.0})
    snapshot = tmp_path / 'snapshot.json'
    snapshot.write_text(json.dumps(task['graph']))
    config = {'checkpoint': str(checkpoint), 'snapshot': str(snapshot),
              'query_graph': task['query_graph'], 'seeds': task['seeds'],
              'budget': {'expansions': 2}, 'stop_threshold': 1.0}
    hits = graph.search('question', backend='learned', learned_config=config)
    assert hits and all(h['unit_id'].startswith('kg:') for h in hits)
    assert hits[0]['pages'] == [1]
    assert hits[0]['doc_id'] == task['task_id']
    assert hits[0]['graph']['execution_mode'] == 'offline_snapshot'
    class Reranker:
        def score(self, query, texts): return [0.9] * len(texts)
    profile, evidence = retrieval.retrieve('question', methods=['graph'], graph_backend='learned',
                                          learned_graph_config=config, reranker=Reranker())
    assert profile.graph_settings['backend'] == 'learned'
    assert evidence[0].retrieval_channels == ('graph',)
    assert evidence[0].structured['graph']['snapshot_checksum']
    with pytest.raises(ValueError, match='requires'):
        retrieval.retrieve('question', methods=['bm25'], graph_backend='learned')
    with pytest.raises(ValueError, match='Unknown'):
        graph.search('question', backend='learned', learned_config=config | {'gold': []})


def test_statement_truncation_is_not_gold_selected():
    task = synthetic_task(0)
    rel = task['graph']['relations'][0]
    rel['statements'] = [{'uid': 'z-gold', 'text': 'last'}, {'uid': 'a-first', 'text': 'first'}]
    env = Environment(Snapshot(task['graph']), task['query_graph'], task['seeds'],
                      Budget(per_relation=1))
    key = relation_id(rel['source'], rel['predicate'], rel['target'])
    assert key in {a['id'] for a in env.actions()}
    env.step(key)
    assert list(env.evidence) == ['a-first']
    assert env.counters['statement_truncations'] == 1


def test_gat_gradients_reach_attention_parameters():
    torch.manual_seed(7)
    _, env = make_env()
    model = NavigationPolicy(dropout=0)
    logits, stop = model(tensorize(env.observation()))
    (logits.square().mean() + stop.square()).backward()
    assert model.layers[0].att_src.grad is not None
    assert model.layers[0].att_src.grad.abs().sum() > 0


def test_gold_fields_in_observation_are_rejected():
    _, env = make_env()
    obs = env.observation() | {'gold': {'answer': 'secret'}}
    with pytest.raises(ValueError, match='environment-visible'):
        tensorize(obs)


def test_node_id_renaming_preserves_action_logits():
    torch.manual_seed(10)
    task, env = make_env()
    renamed = deepcopy(task)
    mapping = {n['id']: f'new-{i:03d}' for i, n in enumerate(reversed(renamed['graph']['nodes']))}
    for node in renamed['graph']['nodes']:
        node['id'] = mapping[node['id']]
    for rel in renamed['graph']['relations']:
        rel['source'], rel['target'] = mapping[rel['source']], mapping[rel['target']]
    renamed['seeds'] = [mapping[s] for s in renamed['seeds']]
    other = Environment(Snapshot(renamed['graph']), renamed['query_graph'], renamed['seeds'])
    model = NavigationPolicy(dropout=0).eval()
    first, stop_a = model(tensorize(env.observation()))
    second, stop_b = model(tensorize(other.observation()))
    scores = {relation_id(mapping[a['source']], a['predicate'], mapping[a['target']]): s
              for a, s in zip(env.actions(), first)}
    for action, score in zip(other.actions(), second):
        assert torch.allclose(score, scores[action['id']], atol=1e-6)
    assert torch.allclose(stop_a, stop_b, atol=1e-6)


def test_budget_timeout_and_frontier_empty():
    _, env = make_env()
    env.started -= env.budget.seconds + 1
    env.step(env.actions()[0]['id'])
    assert env.reason == 'timeout' and not env.selected
    graph = {'nodes': [{'id': 'a', 'label': 'a', 'kind': 'term'}], 'relations': []}
    empty = Environment(Snapshot(graph), {'nodes': [{'id': 'q', 'label': 'a'}],
                                         'edges': [], 'constraints': []}, ['a'])
    result = rollout(empty, BaselinePolicy())
    assert result['reason'] == 'frontier_empty'
    assert not result['evidence']


def test_public_matkg_slice_has_paired_queries_and_no_split_edge_leakage(tmp_path):
    import csv
    from pdfscan.rag.learned_graph.public_data import read_slice, split_graph, make_tasks, label_states
    path = tmp_path / 'matkg.csv'
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle); writer.writerow(['Subject', 'Object', 'Rel', 'Count'])
        for i in range(9):
            for j in range(6):
                writer.writerow([f'Steel {i}', f'Property {j}',
                                 'CHM-PRO' if j < 3 else 'CHM-CMT', 100 - j])
    roots, lookup, selection = read_slice(path, roots_needed=9)
    train_graph = split_graph(roots[:6], roots, lookup)
    test_graph = split_graph(roots[6:], roots, lookup)
    a = {relation_id(r['source'], r['predicate'], r['target']) for r in train_graph['relations']}
    b = {relation_id(r['source'], r['predicate'], r['target']) for r in test_graph['relations']}
    assert not a & b
    for node in train_graph['nodes']:
        node['label'] = 'Display ' + node['id']
    tasks = make_tasks(train_graph, roots[:6], split='train')
    assert len(tasks) == 12
    for en, ru in zip(tasks[::2], tasks[1::2]):
        assert en['language'] == 'en' and ru['language'] == 'ru'
        assert en['seeds'] == ru['seeds'] and en['gold'] == ru['gold']
        assert en['query_graph'] != ru['query_graph']
        assert en['query_graph']['nodes'][0]['label'] == 'Display ' + en['seeds'][0]
        assert all(set(p) <= a for p in en['gold']['relation_paths'])
    states = label_states(tasks, Budget())
    assert states and all(s['label_source'].startswith('Exact formal') for s in states)
    assert any(s['stop_label'] == 1 for s in states)
    assert len([s for s in states if s['language'] == 'en']) == len(states) // 2


def test_mlp_receives_predicate_text_even_without_exact_code_match():
    _, env = make_env()
    obs = env.observation()
    model = NavigationPolicy(variant='mlp', dropout=0).eval()
    first = deepcopy(obs); second = deepcopy(obs)
    first['query_graph']['edges'][0]['predicate'] = 'material associated with property'
    second['query_graph']['edges'][0]['predicate'] = 'ассоциация: вещество — свойство'
    a, _ = model(tensorize(first)); b, _ = model(tensorize(second))
    assert not torch.allclose(a, b)


def test_fixed_budget_ablation_ignores_only_stop_not_action_scores():
    from pdfscan.rag.learned_graph.policy import FixedBudgetPolicy
    _, env = make_env()
    model = NavigationPolicy(dropout=0).eval()
    with torch.no_grad():
        model.stop_head[-1].weight.zero_()
        model.stop_head[-1].bias.fill_(30)
    assert model.choose(env.observation())[0] == 'STOP'
    action, diagnostic = FixedBudgetPolicy(model).choose(env.observation())
    assert action in {a['id'] for a in env.actions()}
    assert action == max(diagnostic['action_scores'], key=diagnostic['action_scores'].get)
