"""Offline diagnostics for the frozen 30-question RAG audit; no model calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sqlite3

from pdfscan.rag.benchmark_local.stratified import OUT, RUN, MODES
from pdfscan.rag.benchmark_local.protocol import atomic_json, read_jsonl
from pdfscan.rag.benchmark_local.numeric_audit import calculation_audit
from pdfscan.rag.benchmark_local.formula_audit import formula_tokens
from pdfscan.rag.normalize import normalize_query
from pdfscan.rag.query_subgraph.full_corpus import normalized, unpack


def scientific_surface(text):
    """Only notation/unit spelling, never synonymous facts or approximate matching."""
    text = normalize_query(text).replace('−', '-').replace('–', '-').replace('—', '-')
    units = {'кг':'kg', 'г':'g', 'т':'t', 'мм':'mm', 'см':'cm', 'мкм':'um',
             'м':'m', 'кДж':'kJ', 'Дж':'J', 'кВт':'kW', 'квт':'kW',
             'моль':'mol', 'Па':'Pa', 'Н':'N'}
    for source, target in units.items():
        text = re.sub(r'(?<![А-Яа-яA-Za-z])'+re.escape(source)+r'(?![А-Яа-яA-Za-z])', target, text)
    text = re.sub(r'(?<=\d),(?=\d)', '.', text)
    text = re.sub(r'(?<!\d)\.|\.(?!\d)', '', text)
    return re.sub(r'[^\w+<>=%.\-]', '', text).casefold()


def source_addresses(out, cases):
    """Gold-only address mapping, outside search. No fuzzy/source-result matching."""
    path = out/'source-addresses.json'
    if path.exists():
        return json.loads(path.read_text())
    db = sqlite3.connect(f'file:{RUN / "corpus.sqlite"}?mode=ro', uri=True)
    cache = {}; result = {}
    for c in cases:
        doc = c['gold']['doc_id']
        if doc not in cache:
            cache[doc] = [(uid, unpack(p)['sentence']) for uid, p in
                db.execute('SELECT uid,payload FROM statements WHERE doc=?', (doc,))]
        needle = scientific_surface(c['evidence_quote'])
        matches = [(uid, s) for uid, s in cache[doc] if len(scientific_surface(s)) >= 30
                   and (needle in scientific_surface(s) or scientific_surface(s) in needle)]
        result[c['id']] = dict(doc_id=doc, uids=[uid for uid, _ in matches],
            sentences=list(dict.fromkeys(s for _, s in matches)),
            quote=c['evidence_quote'], mapping='bidirectional containment after notation/unit spelling normalization',
            scientific_sufficiency_verified=False)
    db.close(); atomic_json(path, result)
    return result


def source_hit(hit, label, parents):
    if (hit.get('unit_id') or '').removeprefix('kg:') in label['uids']:
        return True
    if normalized(hit.get('doc_id') or hit.get('document_id')) != normalized(label['doc_id']):
        return False
    texts = [hit.get(k) or '' for k in ('text', 'context', 'parent_text')]
    texts.append(parents.get(hit.get('parent_chunk_id'), {}).get('text', ''))
    haystack = scientific_surface('\n'.join(texts))
    return any(len(n) >= 30 and n in haystack for n in
        [scientific_surface(label['quote'])] + [scientific_surface(s) for s in label['sentences']])


def store_read_counts(out):
    """Reconstruct all DiskCandidates loads, including auxiliary match rendering.

    Store.candidate eagerly fetches every Statement even when materialize stops
    at its first one. The original loop counters alone undercount these reads.
    """
    db=sqlite3.connect(f'file:{RUN / "corpus.sqlite"}?mode=ro',uri=True)
    sizes={};counts={kind:Counter() for kind in ('node','edge')}
    def size(cid):
        if cid not in sizes:
            row=db.execute('SELECT uids FROM candidates WHERE id=?',(cid,)).fetchone()
            if not row:raise ValueError('Unknown candidate in trace')
            sizes[cid]=len(unpack(row[0]))
        return sizes[cid]
    for path in (out/'retrieval').glob('*.json'):
        trace=json.loads(path.read_text())['gnn_trace']
        for kind,c in counts.items():
            materialized={cid for e in trace[kind+'_evidence'] for cid in e['subgraphs']}
            assert len(materialized)==trace['cost']['channel_materialization'][kind]['candidate_records_read']
            matches=[m['subgraph_id'] for m in trace[kind+'_matches']]
            c['materialization_candidate_loads']+=len(materialized)
            c['auxiliary_match_candidate_loads']+=len(matches)
            c['statement_payload_loads']+=sum(size(cid) for cid in list(materialized)+matches)
    db.close()
    return dict(by_head={k:dict(v) for k,v in counts.items()},
        scope='Reconstructed Store.candidate/statement loads including duplicate fetches for node/edge match traces; excludes initialization, feature cache and vector matrix scans.')


def build(out):
    from pdfscan.rag.benchmark_local.run import selected_rankings
    from pdfscan.rag.retrieval import select_candidate_pool
    cases = read_jsonl(out/'gold.jsonl'); labels = source_addresses(out, cases)
    parents = json.loads((out/'parents.json').read_text())
    review = json.loads((out/'review.json').read_text()) if (out/'review.json').exists() else {}
    rows = []; all_modes = list(MODES)+['oracle']
    for c in cases:
        retrieval = json.loads((out/'retrieval'/(c['question_key']+'.json')).read_text())
        path = out/'cases'/(c['id']+'.json')
        answer = json.loads(path.read_text()) if path.exists() else {}
        stats = {}; label = labels[c['id']]
        for mode, methods in MODES.items():
            m = retrieval['modes'][mode]; rankings = selected_rankings(retrieval['raw'], methods)
            protected = m['fusion']['protected_channels']
            replay, trace = select_candidate_pool(rankings, 256, protected_channels=protected)
            if [h['unit_id'] for h in replay] != m['candidate_ids'] or trace != m['fusion']:
                raise ValueError('Candidate replay mismatch: '+c['id']+' '+mode)
            nids = {h['unit_id'] for h in retrieval['raw']['gnn']}
            poolids = set(m['candidate_ids']); finalids = {h['unit_id'] for h in m['evidence']}
            stats[mode] = dict(candidate_count=len(replay),
                raw_source=any(source_hit(h, label, parents) for hits in rankings.values() for h in hits),
                pool_source=any(source_hit(h, label, parents) for h in replay),
                final_source=any(source_hit(h, label, parents) for h in m['evidence']),
                context_source=source_hit(dict(doc_id=label['doc_id'], text=m['context']), label, {}),
                gnn_raw_count=len(nids), gnn_dropped=len(nids-poolids) if 'gnn' in methods else None,
                gnn_final_count=len(nids & finalids) if 'gnn' in methods else None,
                evidence_count=len(m['evidence']),
                evidence_unique_texts=len({scientific_surface(h['text']) for h in m['evidence']}),
                reranker_truncated=sum(r['input_truncated'] for r in m['rerank']))
        results = answer.get('results', {})
        for mode, r in results.items():
            if 'answer' in r:
                r['calculation_audit'] = calculation_audit(c, r['answer']['text'])
                required = formula_tokens(c['reference_answer'])
                r['formula_reference_surface_coverage'] = (len(required & formula_tokens(r['answer']['text'])) / len(required)
                                                          if required else None)
        rows.append(dict(id=c['id'], category=c['category'], source_split=c['source_split'],
            doc_id=c['doc_id'], source_id=c['source_id'], question=c['question'], reference=c['reference_answer'],
            oracle_context=c['oracle_context'], calculation_gold=c.get('calculation_gold'),
            source_address=label, stages=stats, results=results,
            contexts={m:r['context'] for m,r in retrieval['modes'].items()},
            costs=retrieval['costs_seconds'], query_graph=retrieval['gnn_trace']['query_graph'],
            shared_search_seconds=retrieval['seconds'],
            reranker_unique_pairs=retrieval['reranker_unique_pairs'],
            gnn_materialization=retrieval['gnn_trace']['cost'].get('channel_materialization',{}),
            parser_attempts=retrieval['gnn_trace']['parser_attempts'],
            gnn_raw_source_at8=any(source_hit(h, label, parents) for h in retrieval['raw']['gnn'][:8]),
            gnn_raw_source_in_pool=any(source_hit(h, label, parents) for h in retrieval['raw']['gnn']),
            graph_core_source_at8=any(source_hit(h,label,parents) for h in retrieval['raw']['graph'][:8]),
            graph_core_source_in_pool=any(source_hit(h,label,parents) for h in retrieval['raw']['graph']),
            review=review.get(c['id'], {})))
    summaries = []
    for subset in ('all', 'chemical_formula', 'number_unit', 'calculation', 'test', 'validation'):
        sub = [r for r in rows if subset=='all' or subset in (r['category'], r['source_split'])]
        for mode in all_modes:
            items = [r['results'].get(mode, {}) for r in sub]
            graded = [r for r in items if 'grade' in r]
            reviewed = [r['review'][mode] for r in sub if mode in r['review']]
            s = dict(subset=subset, mode=mode, n=len(sub), graded=len(graded),
                errors=sum('error' in r for r in items),
                target_correct=sum(r['grade']['answer_quality']=='correct' for r in graded),
                strict_qwen=sum(r['grade']['answer_quality']=='correct' and r['grade']['grounding']=='supported' for r in graded),
                quality=dict(Counter(r['grade']['answer_quality'] for r in graded)),
                grounding=dict(Counter(r['grade']['grounding'] for r in graded)),
                calculation_value_unit_verified=sum(bool(r.get('calculation_audit',{}).get('verified'))
                    for r in items if r.get('calculation_audit') is not None),
                reviewed=len(reviewed), strict_review=sum(r['quality']=='correct' and r['grounding']=='supported' for r in reviewed))
            s.update(review_target_correct=sum(r['quality']=='correct' for r in reviewed),
                review_quality=dict(Counter(r['quality'] for r in reviewed)),
                review_grounding=dict(Counter(r['grounding'] for r in reviewed)))
            if mode != 'oracle':
                for field in ('raw_source','pool_source','final_source','context_source','candidate_count','gnn_raw_count',
                              'gnn_dropped','gnn_final_count','evidence_count','evidence_unique_texts','reranker_truncated'):
                    values = [r['stages'][mode][field] for r in sub if r['stages'][mode][field] is not None]
                    s[field] = sum(values) if values else None
            summaries.append(s)
    paired = {}
    paired_review = {}
    for a,b in [('VB','VBN'),('VBN_RRF','VBN'),('N','VBN')]:
        counts = Counter()
        for row in rows:
            ga=row['results'].get(a,{}).get('grade'); gb=row['results'].get(b,{}).get('grade')
            if not ga or not gb: continue
            sa=ga['answer_quality']=='correct' and ga['grounding']=='supported'
            sb=gb['answer_quality']=='correct' and gb['grounding']=='supported'
            counts['both' if sa and sb else 'gain' if sb else 'loss' if sa else 'neither']+=1
        paired[a+'→'+b]=dict(counts)
        counts=Counter()
        for row in rows:
            ga=row['review'].get(a);gb=row['review'].get(b)
            if not ga or not gb:continue
            sa=ga['quality']=='correct' and ga['grounding']=='supported'
            sb=gb['quality']=='correct' and gb['grounding']=='supported'
            counts['both' if sa and sb else 'gain' if sb else 'loss' if sa else 'neither']+=1
        paired_review[a+'→'+b]=dict(counts)
    calls=Counter();seconds=Counter();tokens=Counter()
    db=sqlite3.connect(f'file:{out / "calls.sqlite"}?mode=ro',uri=True)
    for payload,value in db.execute('SELECT payload,result FROM calls'):
        payload=json.loads(payload);value=json.loads(value)
        kind=('generation' if 'format' not in payload else
              'judge' if 'answer_quality' in payload['format']['properties'] else 'parser')
        calls[kind]+=1;seconds[kind]+=value['seconds']
        tokens[kind+'_prompt']+=value.get('prompt_eval_count') or 0
        tokens[kind+'_completion']+=value.get('eval_count') or 0
    db.close()
    old_inputs=Path('reports/rag_full_gnn_20261201_v1/inputs.jsonl')
    previous={r['id'].removeprefix('N50-') for r in read_jsonl(old_inputs)} if old_inputs.exists() else set()
    result = dict(selection=json.loads((out/'selection.json').read_text()),
        config=json.loads((out/'config.json').read_text()), summaries=summaries, paired_qwen=paired,
        paired_review=paired_review, previously_audited_question_ids=sorted(previous & {r['id'] for r in rows}),
        runtime=dict(cached_unique_payloads=dict(calls),cached_successful_call_seconds=dict(seconds),
            cached_tokens=dict(tokens),
            shared_search_wall_seconds=sum(r['shared_search_seconds'] for r in rows),
            shared_reranker_unique_pairs=sum(r['reranker_unique_pairs'] for r in rows),
            gnn_index_subgraphs_scored_per_head=582375*len(rows),
            gnn_materialization={kind:{field:sum(r['gnn_materialization'].get(kind,{}).get(field,0) for r in rows)
                for field in ('candidate_records_read','statement_records_read')} for kind in ('node','edge')},
            shared_search_component_seconds={k:sum(r['costs'].get(k,0) for r in rows) for k in {k for r in rows for k in r['costs']}},
            timing_scope='Shared work and successfully cached unique calls; failed/interrupted requests excluded. Not isolated-mode latency.'),
        execution_recovery=json.loads((out/'execution-recovery.json').read_text())
            if (out/'execution-recovery.json').exists() else None,
        questions=rows, completed=sum(bool(r['results']) for r in rows),
        coverage=dict(gnn_addressable=sum(bool(l['uids']) for l in labels.values()),
            flat_exhaustive_scan=False, gnn_raw_source_at8=sum(r['gnn_raw_source_at8'] for r in rows),
            gnn_raw_source_in_pool=sum(r['gnn_raw_source_in_pool'] for r in rows),
            graph_core_source_at8=sum(r['graph_core_source_at8'] for r in rows),
            graph_core_source_in_pool=sum(r['graph_core_source_in_pool'] for r in rows)),
        limitations=['30 вопросов, один checkpoint/seed. Статистическое превосходство не заявляется.',
            'Пять химических вопросов относятся к прежнему validation. Test и validation показаны отдельно.',
            'Эталоны проверялись моделями, но не приняты экспертами-металлургами.',
            'Qwen генерирует и автоматически оценивает ответы. Проверка Codex сохранена отдельно.',
            'Попадание в известный источник не доказывает достаточность всех подтверждений или precision.',
            'Один вопрос уже участвовал в прежнем RAG-аудите. Отложенность означает исключение источника из обучения GNN, а не обязательную новизну вопроса.',
            'Вопросы вида «указанная в тексте» не называют документ. Совпадение с заданным источником не равно абсолютной научной правильности по всему корпусу.',
            'Поиск и reranker переиспользуются между режимами. Времена отражают общую фактическую работу, а не изолированную задержку режима.',
            'Проверен локальный однопроходный RAG. Адаптивный цикл веб-приложения не запускался.'])
    old=next(r for r in summaries if r['subset']=='all' and r['mode']=='VBN_RRF')
    new=next(r for r in summaries if r['subset']=='all' and r['mode']=='VBN')
    if old['reviewed']==new['reviewed']==30:
        result['headline']=(f"Отсечение кандидатов GNN: {old['gnn_dropped']} → {new['gnn_dropped']} при бюджете256. "
            f"Строгий зачёт гибрида: {old['strict_review']}/30 до фикса и {new['strict_review']}/30 после. "
            "Сохранение кандидатов и качество ответов — отдельные результаты.")
    result['runtime']['reconstructed_store_reads']=store_read_counts(out)
    atomic_json(out/'audit.json', result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--addresses-only',action='store_true'); args=p.parse_args()
    if args.addresses_only:
        data=source_addresses(args.out,read_jsonl(args.out/'gold.jsonl'))
        print(json.dumps({k:len(v['uids']) for k,v in data.items()})); return
    report=build(args.out)
    print(json.dumps(dict(completed=report['completed'],coverage=report['coverage'],
                         summaries=[r for r in report['summaries'] if r['subset']=='all']),ensure_ascii=False))


if __name__=='__main__':
    main()
