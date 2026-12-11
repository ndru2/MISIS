"""Persist human-directed Codex decisions with exact answer/context hashes.

This module does not generate reviews or inherit Qwen's grades automatically.
"""
import json

from pdfscan.rag.benchmark_local.protocol import atomic_json, digest, read_jsonl
from pdfscan.rag.benchmark_local.stratified import OUT


def save_reviews(decisions, out=OUT):
    cases={c['id']:c for c in read_jsonl(out/'gold.jsonl')}
    path=out/'review.json';reviews=json.loads(path.read_text()) if path.exists() else {}
    for qid,modes,quality,grounding,reason in decisions:
        c=cases[qid];answers=json.loads((out/'cases'/(qid+'.json')).read_text())['results']
        retrieval=json.loads((out/'retrieval'/(c['question_key']+'.json')).read_text())
        if quality not in ('correct','partial','incorrect') or grounding not in ('supported','unsupported','contradicted','abstention'):
            raise ValueError('Invalid manual judgment')
        for mode in modes.split():
            answer=answers[mode]['answer']['text']
            context='[E1]\n'+c['oracle_context'][:10000] if mode=='oracle' else retrieval['modes'][mode]['context']
            reviews.setdefault(qid,{})[mode]=dict(quality=quality,grounding=grounding,reason=reason,
                answer_sha256=digest(answer),context_sha256=digest(context),reviewer='Codex',expert_review=False)
    atomic_json(path,reviews)
    print('Reviewed',sum(len(r) for r in reviews.values()),'answers across',len(reviews),'questions')
