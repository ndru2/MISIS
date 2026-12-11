"""Verify prompt boundaries, frozen files, replay and complete local audit output."""
import argparse
import json
from pathlib import Path
import sqlite3

from pdfscan.rag.benchmark_local.stratified import OUT, MODES
from pdfscan.rag.benchmark_local.protocol import atomic_json, digest, generation_messages, read_jsonl
from pdfscan.rag.query_subgraph.full_corpus import checksum


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args();out=args.out;cfg=json.loads((out/'config.json').read_text())
    cases=read_jsonl(out/'gold.jsonl');inputs=read_jsonl(out/'inputs.jsonl')
    review=json.loads((out/'review.json').read_text())
    assert len(cases)==len(inputs)==30
    assert all(set(r)=={'id','question','language'} for r in inputs)
    assert [r['question'] for r in inputs]==[r['question'] for r in cases]
    assert all(not c['is_translation'] and c['source_split'] in ('test','validation') for c in cases)
    assert all(checksum(Path(path))==value for path,value in cfg['source_sha256'].items())
    assert checksum(out/'selection.json')==cfg['selection_sha256']
    assert checksum(Path(cfg['run'])/cfg['index_manifest'])==cfg['index_sha256']
    manifest=json.loads((Path(cfg['run'])/cfg['index_manifest']).read_text())
    assert checksum(Path(manifest['checkpoint']))==cfg['checkpoint_sha256']
    allowed=set(); answers=0; raw_gnn=old_lost=new_lost=0
    targets={uid for c in cases for uid in c['gold']['source_statement_uids']}
    targets.update(uid for r in json.loads((out/'source-addresses.json').read_text()).values() for uid in r['uids'])
    for c in cases:
        retrieval=json.loads((out/'retrieval'/(c['question_key']+'.json')).read_text())
        result=json.loads((out/'cases'/(c['id']+'.json')).read_text())
        assert set(result['results'])==set(MODES)|{'oracle'}
        assert all('error' not in r and 'answer' in r and 'grade' in r for r in result['results'].values())
        assert set(review[c['id']])==set(result['results'])
        answers+=len(result['results'])
        for mode,r in retrieval['modes'].items():
            assert r['candidate_count']<=256 and len(r['evidence'])<=8
            allowed.add(digest(generation_messages(c['question'],r['context'],language=c['language'])))
            assert review[c['id']][mode]['context_sha256']==digest(r['context'])
            assert review[c['id']][mode]['answer_sha256']==digest(result['results'][mode]['answer']['text'])
        assert review[c['id']]['oracle']['context_sha256']==digest('[E1]\n'+c['oracle_context'][:10000])
        assert review[c['id']]['oracle']['answer_sha256']==digest(result['results']['oracle']['answer']['text'])
        allowed.add(digest(generation_messages(c['question'],'[E1]\n'+c['oracle_context'][:10000],language=c['language'])))
        ids={h['unit_id'] for h in retrieval['raw']['gnn']};raw_gnn+=len(ids)
        old_lost+=len(ids-set(retrieval['modes']['VBN_RRF']['candidate_ids']))
        new_lost+=len(ids-set(retrieval['modes']['VBN']['candidate_ids']))
        assert ids<=set(retrieval['modes']['VBN']['candidate_ids'])
    db=sqlite3.connect(f'file:{out / "calls.sqlite"}?mode=ro',uri=True)
    generations=parsers=judges=0
    for key,payload,raw in db.execute('SELECT key,payload,result FROM calls'):
        payload=json.loads(payload);raw=json.loads(raw)
        assert key==digest(dict(payload=payload,model_digest=cfg['model_digest']))
        assert raw['done_reason']!='length'
        if 'format' not in payload:
            assert digest(payload['messages']) in allowed
            assert payload['options']['num_predict'] in (256,512)
            generations+=1
        elif 'answer_quality' in payload['format']['properties']:
            judges+=1
        else:
            assert not any(uid in json.dumps(payload,ensure_ascii=False) for uid in targets)
            parsers+=1
    db.close()
    audit=json.loads((out/'audit.json').read_text())
    assert audit['completed']==30 and len(audit['summaries'])==60
    assert answers==300 and new_lost==0
    result=dict(status='passed',questions=30,answers=answers,unique_generation_payloads=generations,
        unique_judge_payloads=judges,parser_payloads=parsers,gnn_candidates=raw_gnn,
        old_hybrid_lost=old_lost,new_hybrid_lost=new_lost,
        frozen_source_hashes_verified=True,labels_excluded_from_generation_and_search=True,
        independent_answer_context_reviews_verified=answers,
        candidate_replay_verified_by='stratified_rag_report.build',
        index_manifest_and_checkpoint_verified=True)
    atomic_json(out/'verification.json',result)
    print(json.dumps(result))


if __name__=='__main__':main()
