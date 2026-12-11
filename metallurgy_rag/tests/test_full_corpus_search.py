import json

import torch
import numpy as np
import pytest

from pdfscan.rag.query_subgraph.full_corpus import Store, build, dump, normalized, unpack
from pdfscan.rag.query_subgraph.model import prepare_from_spec, spec


def write_lines(path, rows):
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))


def test_full_index_keeps_unbound_slots_without_inventing_global_rel(tmp_path):
    export = tmp_path / 'export'
    export.mkdir()
    write_lines(export / 'documents.jsonl', [dict(doc_id='corpus__book')])
    write_lines(export / 'nodes.jsonl', [dict(id='a', label='A'), dict(id='b', label='B')])
    write_lines(export / 'relations.jsonl', [dict(source='a', target='b', predicate='contain', count=1)])
    statements = [dict(uid='one', doc_id='corpus__book', source='a', target='b',
        predicate='contain', subject_text='A', object_text='B', sentence_uid='s1', sentence='A does not contain B.'),
        dict(uid='two', doc_id='corpus__book', source=None, target=None, predicate='not contain',
             subject_text='A', object_text='', sentence_uid='s2', sentence='A does not contain the mentioned material.')]
    write_lines(export / 'statements.jsonl', statements)
    (export / 'manifest.json').write_text('{}')
    path = tmp_path / 'index.sqlite'
    manifest = build(export, path, [])
    assert manifest['counts']['singletons'] == 2
    assert manifest['counts']['partial_frame'] == 1
    assert manifest['counts']['globally_linked_rel'] == 1
    assert not manifest['gold_access'] and not manifest['question_access']
    store = Store(path)
    candidates = [store.candidate(i) for (i,) in store.db.execute('SELECT rowid FROM candidates')]
    partial = next(c for c in candidates if c['statements'][0]['uid'] == 'two')
    assert partial['graph']['nodes'][1]['variable'] is True
    assert partial['graph']['edges'][0]['polarity'] == 'negative'
    assert partial['graph']['edges'][0]['from'] == 'n0'
    assert partial['graph']['edges'][0]['to'] == 'n1'
    assert partial['statements'][0]['global_rel_present'] is False
    assert store.db.execute('SELECT count(*) FROM relations').fetchone()[0] == 1
    store.close()


def test_disk_features_match_existing_preparation_and_ignore_identifiers(tmp_path):
    graph = dict(nodes=[dict(id='a', label='copper', variable=False), dict(id='b', label='?', variable=True)],
        edges=[dict(**{'from': 'a', 'to': 'b'}, predicate='contain', polarity='unknown')],
        constraints=[dict(scope='a', text='20%')], context='What does copper contain at 20%?')
    s = spec(graph, question='question')
    store = Store(tmp_path / 'cache.sqlite')
    store.add_texts(s['texts'] + [s['base']])
    for i, t in enumerate(sorted(set(s['texts'] + [s['base']]))):
        store.db.execute('UPDATE texts SET vector=? WHERE text=?', (torch.full((768,), float(i)).numpy().tobytes(), t))
    class Memory:
        def vector(self, texts):
            return torch.stack([store.vector([t])[0] for t in texts])
    a, b = prepare_from_spec(s, store), prepare_from_spec(s, Memory())
    assert all(torch.equal(a[k], b[k]) for k in a)
    graph['gold_uid'] = 'secret-answer'
    assert spec(graph, question='question') == s
    store.close()


def test_normalization_and_compressed_roundtrip():
    assert normalized('  МЁД\n Cu  ') == 'мёд cu'
    value = {'direction': ['a', 'b'], 'unknown': None, 'negation': 'не'}
    assert unpack(dump(value)) == value


def test_block_scoring_matches_exact_cosine_matrix():
    from pdfscan.rag.query_subgraph.full_index import score_vectors
    generator=np.random.default_rng(42)
    index=generator.normal(size=(19,768)).astype('float32')
    queries=generator.normal(size=(3,768)).astype('float32')
    actual=score_vectors(queries,index,block=4)
    np.testing.assert_allclose(actual,queries@index.T,rtol=2e-5,atol=2e-5)


def test_full_index_adapter_keeps_union_and_closes_store(monkeypatch):
    from pdfscan.rag.query_subgraph import engine,full_index
    closed=[]
    class Fake:
        def __init__(self,run_dir,index):
            assert run_dir=='run' and index=='frozen-0-index.json'
        def close(self):closed.append(True)
        def search(self,query,*,pool):
            assert query=='вопрос' and pool==128
            return dict(candidate_evidence=[dict(statement=dict(uid=str(i),sentence='текст',doc_id='doc',page=3),
                score=1.,channels=['node'],subgraphs=['g']) for i in range(140)],
                query_graph={},checkpoint='frozen-0',constraints_status='none_declared',cost={})
    monkeypatch.setattr(full_index,'FullQuestionSubgraphSearch',Fake)
    hits=engine.search('вопрос',config=dict(run_dir='run',index_manifest='frozen-0-index.json'))
    assert len(hits)==140 and closed==[True]
    assert hits[0]['graph']['execution_mode']=='offline_full_question_subgraph_index'
    assert hits[0]['unit_id']=='kg:0' and hits[0]['pages']==[3]
    with pytest.raises(ValueError,match='own checkpoint'):
        engine.search('вопрос',config=dict(run_dir='run',index_manifest='frozen-0-index.json',checkpoint='old.pt'))


def test_full_index_adapter_closes_on_parser_failure(monkeypatch):
    from pdfscan.rag.query_subgraph import engine,full_index
    closed=[]
    class Fake:
        def __init__(self,*args):pass
        def search(self,*args,**kwargs):raise RuntimeError('parser failed')
        def close(self):closed.append(True)
    monkeypatch.setattr(full_index,'FullQuestionSubgraphSearch',Fake)
    with pytest.raises(RuntimeError,match='parser failed'):
        engine.search('вопрос',config=dict(run_dir='run',index_manifest='frozen-0-index.json'))
    assert closed==[True]


@pytest.mark.parametrize('checkpoint_location', ['original', 'other-host', 'relative'])
def test_memmap_vectors_and_rank_match_existing_encoder_and_retrieve(tmp_path, checkpoint_location):
    from pdfscan.rag.query_subgraph.full_index import build_vectors,rank,DiskCandidates
    from pdfscan.rag.query_subgraph.full_corpus import write_json
    from pdfscan.rag.query_subgraph.model import PairEncoder,save
    from pdfscan.rag.query_subgraph.search import retrieve
    torch.set_num_threads(2)
    store=Store(tmp_path/'corpus.sqlite')
    graphs=[]
    for i in range(3):
        graph=dict(nodes=[dict(id='n0',label=f'metal{i}',variable=False),dict(id='n1',label='slag',variable=False)],
            edges=[dict(**{'from':'n0','to':'n1'},predicate='contain',polarity='unverified')],
            constraints=[],context=f'Metal {i} is contained in the slag.')
        st=dict(uid=f'uid{i}',sentence_uid=f's{i}',sentence=graph['context'],doc_id='doc',page=1)
        store.db.execute('INSERT INTO statements VALUES(?,?,?,?,?,?,?,?,?)',
            (st['uid'],'doc',st['sentence_uid'],'hash','signature','a','contain','b',dump(st)))
        store.add_candidate(dict(id=f'candidate{i}',doc_id='doc',family='family',split='train',
                                 graph=graph,statements=[st]))
        graphs.append(graph)
    rng=np.random.default_rng(42)
    for (text,) in store.db.execute('SELECT text FROM texts').fetchall():
        vector=rng.normal(size=768).astype('float32');vector/=np.linalg.norm(vector)
        store.db.execute('UPDATE texts SET vector=? WHERE text=?',(vector.tobytes(),text))
    store.db.commit()
    prepared=store.prepared([1,2,3]);store.close()
    torch.manual_seed(42)
    models={k:PairEncoder() for k in ('node','edge')}
    for model in models.values():model.eval()
    save(tmp_path/'model.pt',models,{})
    write_json(tmp_path/'corpus.json',dict(status='built'))
    manifest=build_vectors(tmp_path,tmp_path/'model.pt','test',save_base=True)
    if checkpoint_location != 'original':
        manifest['checkpoint'] = '/other-host/old-checkout/model.pt' if checkpoint_location == 'other-host' else 'model.pt'
        write_json(tmp_path/'test-index.json', manifest)
    store=Store(tmp_path/'corpus.sqlite')
    index={k:torch.from_numpy(np.load(tmp_path/manifest['vectors'][k]['filename']).copy()) for k in models}
    for k,m in models.items():
        torch.testing.assert_close(index[k],m.encode(prepared,k),atol=1e-6,rtol=1e-6)
    scores={k:(index[k][0]@index[k].T) for k in index}
    a=rank({k:v.numpy() for k,v in scores.items()},store,pool=2)
    b=retrieve(scores,[store.candidate(i) for i in (1,2,3)],pool=2)
    assert [r['statement']['uid'] for r in a['candidate_evidence']]==[
        r['statement']['uid'] for r in b['candidate_evidence']]
    assert manifest['gold_access'] is False and manifest['question_access'] is False
    from pdfscan.rag.query_subgraph.full_index import FullQuestionSubgraphSearch
    (tmp_path/'lexicon.json').write_text('{}')
    runtime=FullQuestionSubgraphSearch(tmp_path,'test-index.json')
    assert runtime.manifest['candidate_count']==3
    runtime.close()
    store.db.execute("UPDATE candidates SET doc='different' WHERE rowid=1")
    store.db.commit()
    with pytest.raises(ValueError,match='mapping mismatch'):
        FullQuestionSubgraphSearch(tmp_path,'test-index.json')
    store.close()
    (tmp_path/'model.pt').write_bytes(b'changed checkpoint')
    with pytest.raises(ValueError,match='Encoder checksum mismatch'):
        FullQuestionSubgraphSearch(tmp_path,'test-index.json')


def test_missing_slots_do_not_create_connections_or_merge_unknown_entities(tmp_path):
    export=tmp_path/'raw';export.mkdir()
    write_lines(export/'documents.jsonl',[dict(doc_id='doc')])
    write_lines(export/'nodes.jsonl',[dict(id='a',label='A'),dict(id='b',label='B')])
    write_lines(export/'relations.jsonl',[])
    sts=[dict(uid=f'st{i}',doc_id='doc',source=source,target=None,subject_text=label,object_text='',
        predicate=predicate,sentence_uid='sentence',sentence='A and B participate in different incompletely extracted relations.')
        for i,(source,label,predicate) in enumerate([('a','A','contain'),('b','B','use'),('a','A','include')])]
    write_lines(export/'statements.jsonl',sts);(export/'manifest.json').write_text('{}')
    manifest=build(export,tmp_path/'corpus.sqlite',[])
    assert manifest['counts']['pairs']==1
    store=Store(tmp_path/'corpus.sqlite');pair=store.candidate(4)
    assert len(pair['graph']['nodes'])==3
    assert len({e['to'] for e in pair['graph']['edges']})==2
    assert all(n['label']!='B' for n in pair['graph']['nodes'])
    store.close()


def test_merged_graph_preserves_case_sensitive_scientific_identifiers():
    from pdfscan.rag.query_subgraph.corpus import merge_graphs
    graphs=[dict(nodes=[dict(id='n0',label=a,variable=False),dict(id='n1',label=b,variable=False)],
        edges=[dict(**{'from':'n0','to':'n1'},predicate='affect')],constraints=[],context='source')
        for a,b in [('Co','R'),('CO','r')]]
    merged=merge_graphs(graphs)
    assert {n['label'] for n in merged['nodes']}=={'Co','CO','R','r'}
    assert len(merged['nodes'])==4
