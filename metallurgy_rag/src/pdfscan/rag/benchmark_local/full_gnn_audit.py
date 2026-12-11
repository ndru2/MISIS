"""Offline stage attribution for full_gnn; labels never affect retrieval."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path

from .protocol import atomic_json, read_jsonl
from .full_gnn import OUT, MODES
from pdfscan.rag.query_subgraph.full_corpus import normalized


def known_source(hit, gold, parents=None):
    uid=(hit.get('unit_id') or '').removeprefix('kg:')
    if uid in gold['source_statement_uids']:
        return True
    doc=hit.get('doc_id') or hit.get('document_id')
    if normalized(doc)!=normalized(gold['doc_id']):
        return False
    parent=(parents or {}).get(hit.get('parent_chunk_id') or '',{})
    text='\n'.join(str(hit.get(k) or '') for k in ('text','context','parent_text'))
    text+='\n'+str(parent.get('text') or '')
    # A Sentence can span two sentences or chunk boundaries. Its original QA
    # quote is a second, explicitly reported known-source address for flat chunks.
    needles=[gold['sentence'],gold.get('evidence_quote','')]
    return any(normalized(n) in normalized(text) for n in needles if len(normalized(n))>=20)


def export_parents(out):
    """Gold-free, read-only context export; ordinary auditing remains offline."""
    from pdfscan.rag import qdrant_index as qi
    ids=set()
    for path in (out/'retrieval').glob('*.json'):
        retrieval=json.loads(path.read_text())
        ids.update(h['parent_chunk_id'] for rows in retrieval['raw'].values()
                   for h in rows if h.get('parent_chunk_id'))
    ids=sorted(ids);parents={};client=qi._client(qi.DEFAULT_URL)
    try:
        for start in range(0,len(ids),256):
            parents.update(qi.retrieve_units(ids[start:start+256],client=client))
    finally:client.close()
    atomic_json(out/'parents.json',parents)


def stage_audit(retrieval, gold, parents):
    """Explain candidate/known-source survival without treating unknown hits as wrong."""
    from .run import selected_rankings
    from pdfscan.rag.retrieval import fuse_rankings
    raw=retrieval['raw'];nids={h['unit_id'] for h in raw['gnn']}
    by_mode={}
    for mode,methods in MODES.items():
        m=retrieval['modes'][mode]
        ranked=fuse_rankings(selected_rankings(raw,methods))
        lookup={h['unit_id']:h for h in ranked}
        pool=[lookup[uid] for uid in m['candidate_ids']]
        known_ids={uid for uid,h in lookup.items() if known_source(h,gold,parents)}
        pool_known=[h['unit_id'] for h in pool if h['unit_id'] in known_ids]
        final_ids={h['unit_id'] for h in m['evidence']}
        pool_ids=set(m['candidate_ids']);gnn_known={h['unit_id'] for h in raw['gnn'] if known_source(h,gold,parents)}
        rerank={h['unit_id']:h for h in m['rerank']}
        known_dropped=[dict(unit_id=uid,**{k:rerank[uid][k] for k in
            ('score','disposition','input_tokens','input_truncated')}) for uid in pool_known if uid not in final_ids]
        by_mode[mode]=dict(
            raw_known_source=bool(known_ids),known_raw_ids=sorted(known_ids),
            pool_known_source=bool(pool_known),known_pool_ids=pool_known,
            final_known_source=any(known_source(h,gold,parents) for h in m['evidence']),
            rendered_context_has_source_sentence=normalized(gold['sentence']) in normalized(m['context']),
            rendered_context_has_source_quote=any(normalized(n) in normalized(m['context'])
                for n in (gold['sentence'],gold.get('evidence_quote','')) if len(normalized(n))>=20),
            gnn_raw_count=len(nids),gnn_after_fusion=len(nids&pool_ids),
            gnn_fusion_lost_ids=sorted(nids-pool_ids) if 'gnn' in methods else [],
            gnn_final_count=len(nids&final_ids),
            gnn_known_raw=bool(gnn_known),gnn_known_after_fusion=bool(gnn_known&pool_ids),
            gnn_known_final=bool(gnn_known&final_ids),
            known_lost_at_fusion=bool(known_ids) and not pool_known,
            known_lost_at_reranker=bool(pool_known) and not any(known_source(h,gold,parents) for h in m['evidence']),
            known_reranker_drops=known_dropped,
            source_document_in_pool=any(normalized(h.get('doc_id'))==normalized(gold['doc_id']) for h in pool),
            source_document_in_final=any(normalized(h.get('document_id'))==normalized(gold['doc_id']) for h in m['evidence']),
            candidate_count=len(pool),final_count=len(m['evidence']),
            final_unique_texts=len({normalized(h.get('text','')) for h in m['evidence']}),
            truncated_reranker_pairs=sum(x['input_truncated'] for x in m['rerank']))
    trace=retrieval['gnn_trace']
    heads={k:dict(count=len(trace[k+'_evidence']),
        known_source=any(x['statement']['uid'] in gold['source_statement_uids'] for x in trace[k+'_evidence']),
        known_source_at8=any(x['statement']['uid'] in gold['source_statement_uids'] for x in trace[k+'_evidence'][:8]))
        for k in ('node','edge')}
    return dict(modes=by_mode,heads=heads,parser_graph=trace['query_graph'],
                parser_attempts=trace['parser_attempts'],gnn_cost=trace['cost'],
                gnn_raw_source_at8=any(known_source(h,gold,parents) for h in raw['gnn'][:8]),
                gnn_first_known_source_rank=next((i for i,h in enumerate(raw['gnn'],1) if known_source(h,gold,parents)),None))


def build(out):
    review=json.loads((out/'review.json').read_text()) if (out/'review.json').exists() else {'questions':{}}
    labels={r['id']:r for r in read_jsonl(out/'gold.jsonl')}
    original={r['id']:r for r in read_jsonl('outputs/metallurgy_qa_native_v1/answers_ru.jsonl')}
    for qid,label in labels.items():
        label['gold']['evidence_quote']=original[qid.removeprefix('N50-')]['evidence_quote']
    parents=json.loads((out/'parents.json').read_text())
    rows=[]
    for case in read_jsonl(out/'inputs.jsonl'):
        from .protocol import digest
        r=json.loads((out/'retrieval'/(digest(case['question'])+'.json')).read_text())
        audit=stage_audit(r,labels[case['id']]['gold'],parents)
        answer_file=out/'cases'/(case['id']+'.json')
        answer=json.loads(answer_file.read_text()) if answer_file.exists() else {}
        results=answer.get('results',{})
        rows.append(dict(case,reference=labels[case['id']]['reference_answer'],
            known_source=labels[case['id']]['gold']['sentence'],
            oracle_context=labels[case['id']]['oracle_context'],
            audit=audit,results=results,contexts={k:v['context'] for k,v in r['modes'].items()},
            evidence={k:v['evidence'] for k,v in r['modes'].items()},
            channel_counts=r['channel_counts'],costs_seconds=r['costs_seconds'],
            router=r['router'],search_query=r['search_query'],
            query_normalization_changed=r['question']!=r['search_query'],
            review=review['questions'].get(case['id'],{})))
    summaries={}
    fields=['raw_known_source','pool_known_source','final_known_source',
        'rendered_context_has_source_sentence','rendered_context_has_source_quote','known_lost_at_fusion','known_lost_at_reranker',
        'source_document_in_pool','source_document_in_final',
        'gnn_known_raw','gnn_known_after_fusion','gnn_known_final']
    for mode in list(MODES)+['oracle']:
        stats=dict(total=len(rows));grades=Counter();grounding=Counter();errors=[]
        for row in rows:
            result=row['results'].get(mode,{})
            if result.get('error'):errors.append(dict(id=row['id'],error=result['error']))
            if 'grade' in result:
                grades[result['grade']['answer_quality']]+=1
                grounding[result['grade']['grounding']]+=1
        stats.update(graded=sum(grades.values()),answer_quality=dict(grades),grounding=dict(grounding),errors=errors)
        reviewed=[q['review'][mode] for q in rows if mode in q['review']]
        stats.update(reviewed=len(reviewed),reviewed_answer_quality=dict(Counter(x['answer_quality'] for x in reviewed)),
            reviewed_target_quality=dict(Counter(x['target_quality'] for x in reviewed)),
            reviewed_grounding=dict(Counter(x['grounding'] for x in reviewed)),
            strict_correct=sum(x['answer_quality']=='correct' and x['grounding']=='supported' for x in reviewed))
        if mode!='oracle':
            stats.update({f:sum(row['audit']['modes'][mode][f] for row in rows) for f in fields})
            stats.update(gnn_candidates=sum(row['audit']['modes'][mode]['gnn_raw_count'] for row in rows),
                gnn_fusion_lost=sum(len(row['audit']['modes'][mode]['gnn_fusion_lost_ids']) for row in rows),
                gnn_in_final=sum(row['audit']['modes'][mode]['gnn_final_count'] for row in rows),
                known_reranker_drop_reasons=dict(Counter(x['disposition'] for row in rows
                    for x in row['audit']['modes'][mode]['known_reranker_drops'])))
        summaries[mode]=stats
    result=dict(selection=json.loads((out/'selection.json').read_text()),
        config=json.loads((out/'config.json').read_text()),coverage=json.loads((out/'coverage.json').read_text()),
        summaries=summaries,questions=rows,review_protocol=json.loads((out/'review-protocol.json').read_text())
            if (out/'review-protocol.json').exists() else None,
        limits=['Known-source hit is not complete relevance or scientific sufficiency.',
                '20 Russian-only held-out-source questions; no English-native answer benchmark.',
                'Fixed single-pass context, same protocol as the previous local benchmark; adaptive coverage loop disabled.',
                'Qwen3:8b generates and judges; independent expert correctness is not implied.',
                'Partial source annotation: an alternative supporting passage can be valid.'])
    atomic_json(out/'audit.json',result)
    render(out,result)
    return result


def render(out,data):
    esc=lambda x:html.escape(str(x))
    names={'N':'GNN отдельно','VB256':'Вектор + BM25','VBN':'Вектор + BM25 + GNN',
           'VBG256':'Вектор + BM25 + прежний graph_core','oracle':'Заведомо исходный контекст'}
    table=[]
    for mode,s in data['summaries'].items():
        table.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [names[mode],
            s.get('raw_known_source','—'),s.get('pool_known_source','—'),s.get('final_known_source','—'),
            s.get('rendered_context_has_source_quote','—'),s['strict_correct'],
            s['reviewed_answer_quality'].get('partial',0),s['reviewed_answer_quality'].get('incorrect',0),
            s['reviewed_target_quality'].get('correct',0),s['answer_quality'].get('correct',0)])+'</tr>')
    items=[]
    for row in data['questions']:
        blocks=[]
        for mode,result in row['results'].items():
            stage=row['audit']['modes'].get(mode,{})
            context=row['contexts'].get(mode,row['oracle_context'])
            blocks.append('<h3>'+esc(names.get(mode,mode))+'</h3><pre>'+esc(json.dumps(stage,ensure_ascii=False,indent=2))+
                '</pre><p><b>Ответ:</b> '+esc(result.get('answer',{}).get('text',result.get('error','')))+
                '</p><p><b>Оценка Qwen:</b> '+esc(json.dumps(result.get('grade',{}),ensure_ascii=False))+
                '</p><p><b>Разбор по эталону и источникам:</b> '+esc(json.dumps(row['review'].get(mode,{}),ensure_ascii=False))+
                '</p><details><summary>Фактический контекст генератора</summary><pre>'+esc(context)+'</pre></details>')
        items.append('<details><summary>'+esc(row['id']+' · '+row['question'])+'</summary><p><b>Эталон:</b> '+
            esc(row['reference'])+'</p><p><b>Известный исходный фрагмент:</b> '+esc(row['known_source'])+
            '</p><details><summary>Граф вопроса</summary><pre>'+esc(json.dumps(row['audit']['parser_graph'],ensure_ascii=False,indent=2))+
            '</pre></details>'+''.join(blocks)+'</details>')
    page='''<!doctype html><meta charset="utf-8"><title>RAG · полный GNN · 20 русских вопросов</title>
<style>body{font:16px system-ui;max-width:1300px;margin:32px auto;padding:0 20px;line-height:1.55;color:#183044}table{border-collapse:collapse;width:100%}td,th{border:1px solid #d5dfe6;padding:10px;text-align:left}th{background:#edf4f8}details{border:1px solid #d5dfe6;padding:12px;margin:12px 0;border-radius:8px}summary{cursor:pointer;font-weight:600}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f4f7f9;padding:12px}h1{font-size:28px}</style>
<h1>RAG с полным GNN: прохождение контекста и ответы</h1>
<p>20 русских вопросов к русским источникам. Переводов и задач RU→EN нет. 12 отложенных документов; фиксированная выборка до прогона. Все режимы: общий пул до256, BGE reranker, порог0,55, top8, Qwen3:8b.</p>
<p>Числа поиска означают попадание в известный исходный фрагмент. Широкий пул GNN содержит до128 Statement на голову, не восемь ответов. Неизвестные по разметке фрагменты не считаются нерелевантными.</p>
<p>Ответы разобраны Codex по эталону и фактически показанным источникам; это не научная экспертная разметка. Для полного зачёта нужен правильный ответ на все запрошенные поля без существенных неподтверждённых или противоречивых дополнений. Отдельно показан более мягкий критерий правильного целевого поля и исходный Qwen Judge. Неоднозначности сохранены в заметках к вопросам.</p>
<table><tr><th>Режим</th><th>В широком пуле</th><th>После объединения</th><th>После reranker</th><th>В тексте контекста</th><th>Полностью зачтено</th><th>Частично</th><th>Неверно</th><th>Верно целевое поле</th><th>Верно Qwen Judge</th></tr>'''
    (out/'report.html').write_text(page+''.join(table)+'</table><h2>Разобрать каждый вопрос</h2>'+''.join(items),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--export-parents',action='store_true',help='Read parent texts from the existing Qdrant collection')
    args=p.parse_args()
    if args.export_parents:export_parents(args.out)
    result=build(args.out)
    print(json.dumps(result['summaries'],ensure_ascii=False,indent=2))


if __name__=='__main__':main()
