"""Frozen 10+10+10 native-language audit of the full GNN and bounded fusion fix.

Run retrieval and answers in separate processes to release embedding memory.
Only the question reaches retrieval; only question and Evidence reach generation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from .full_gnn import FullRetrieval, RUN, INDEX
from .protocol import atomic_json, digest, read_jsonl

OUT = Path('reports/rag_stratified30_20261203_v1')
MODES = {
    'V': ('vector',), 'B': ('bm25',), 'VB': ('vector', 'bm25'),
    'N': ('gnn',), 'VN': ('vector', 'gnn'), 'BN': ('bm25', 'gnn'),
    'VBN_RRF': ('vector', 'bm25', 'gnn'),
    'VBN': ('vector', 'bm25', 'gnn'),
    'VBG': ('vector', 'bm25', 'graph'),
}
PROTECTED = {m: ('gnn',) for m in ('N', 'VN', 'BN', 'VBN')}
# Selected by task content/source splits before any retrieval or answer results.
# Five chemistry sources belong to the frozen validation split; report separately.
FORMULAS = ('0142', '0226', '0491', '0651', '0782', '0195', '0250', '0440', '0461', '0464')
NUMBERS = ('0093', '0172', '0234', '0281', '0364', '0376', '0422', '0428', '0591', '0659')
# New native Russian arithmetic tasks, one per source fragment, all test documents.
# Values below are labels and MUST NOT be included in inputs.jsonl or prompts.
CALCULATIONS = [
    ('0030', 'Какой диапазон массы угля в килограммах система подачи завода «Порт-Пирь» '
     'подаст ко всем 30 фурмам за 10 минут? Используйте указанный в источнике диапазон '
     'общего расхода и предположите постоянство расхода.',
     '35 * 10; 75 * 10', [350., 750.], 'кг', '350–750 кг.'),
    ('0213', 'Какова высота вертикальной сушильной трубы агрегата Гинцветмет в метрах? '
     'Найдите её размер в миллиметрах в источнике и покажите перевод единиц.',
     '22000 / 1000', [22.], 'м', '22000 / 1000 = 22 м.'),
    ('0203', 'За сколько месяцев окупаются расходы на сооружение электрофильтров '
     'для газов отражательных печей? Используйте срок в годах из источника и 12 месяцев в году.',
     '2.5 * 12; 3 * 12', [30., 36.], 'месяцев', '30–36 месяцев.'),
    ('0258', 'Каково стандартное изменение энергии Гиббса в кДж для 2 моль реакции '
     'восстановления меди углём при 1473 К? Найдите удельное значение в источнике '
     'и используйте линейное масштабирование. Сохраните знак.',
     '-178.22 * 2', [-356.44], 'кДж', '-178,22 * 2 = -356,44 кДж.'),
    ('0535', 'По приведённым данным мирового производства чугуна в 2011 году '
     'рассчитайте долю внедоменных процессов в процентах от суммы доменного и '
     'внедоменного производства. Покажите знаменатель и округлите до сотых.',
     '63 / (1100 + 63) * 100', [63 / 1163 * 100], '%', '63 / (1100 + 63) * 100 = 5,42 %.'),
    ('0476', 'На сколько миллиметров наружный диаметр трубы для подачи азота больше '
     'наружного диаметра фурменной трубки в конструкции комбината «Южуралникель»? '
     'Найдите оба диаметра в источнике и покажите вычитание.',
     '60 - 48', [12.], 'мм', '60 - 48 = 12 мм.'),
    ('0814', 'В опыте с индукционной печью исходную навеску шлака в алундовом тигле '
     'мысленно разделили на 5 равных частей без потерь. Какова масса одной части '
     'в граммах? Найдите исходную массу в источнике и покажите деление.',
     '200 / 5', [40.], 'г', '200 / 5 = 40 г.'),
    ('0774', 'Во сколько раз возрастает приведённый расход дутья в расплав '
     'при повышении температуры от 1250 до 1400 °C при постоянном парциальном '
     'давлении кислорода? Используйте оба значения из источника, покажите деление '
     'и округлите до сотых.',
     '7886 / 3105', [7886 / 3105], 'раза', '7886 / 3105 = 2,54 раза.'),
    ('0574', 'Во сколько раз увеличилась прочность брикетов на сжатие при '
     'повышении давления прессования со 140 до 700 кгс/см2 в описанной '
     'упрощённой схеме? Найдите прочности в источнике, покажите деление и '
     'округлите до сотых. Не подменяйте отношение прочностей отношением давлений.',
     '185 / 81', [185 / 81], 'раза', '185 / 81 = 2,28 раза.'),
    ('0037', 'По данным И.П. Жаворонковой о потерях угля с отходами обогащения '
     'рассчитайте диапазон потерь в тоннах при обогащении 2 млн т угля. '
     'Предположите линейное масштабирование и покажите вычисление.',
     '8000 * 2; 12000 * 2', [16000., 24000.], 'т', '16000–24000 т.'),
]


class StratifiedRetrieval(FullRetrieval):
    modes = MODES
    protected_channels = PROTECTED

    def coverage(self, cases):
        # Exact Qdrant counts without a doc payload index scan the whole corpus
        # per document. Keep this small audit bounded; report observed retrieval
        # hits separately, and do not claim exhaustive flat-index coverage.
        return [dict(id=c['id'], qdrant_document_points=None,
            qdrant_source_sentence_present=None,
            flat_coverage_status='not_exhaustively_scanned_resource_limit',
            graph_source_address_count=len(c['gold']['source_statement_uids']),
            gnn_known_source_present=bool(c['gold']['source_statement_uids']) and
                all(self.engine.store.statement(uid) for uid in c['gold']['source_statement_uids'])) for c in cases]


def frozen_json(path, value):
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(value)):
        raise ValueError('Frozen artifact changed; use a different output directory: ' + str(path))
    atomic_json(path, value)


def prepare(out):
    """Gold-aware selection/availability, entirely separate from model inputs."""
    from pdfscan.rag.query_subgraph.full_corpus import checksum, normalized, unpack
    from .formula_audit import formula_tokens
    originals = {r['id']: r for r in read_jsonl('outputs/metallurgy_qa_native_v1/answers_ru.jsonl')}
    sources = {r['source_id']: r for r in read_jsonl('outputs/metallurgy_qa_native_v1/reference_sources.jsonl')}
    db = sqlite3.connect(f'file:{RUN / "corpus.sqlite"}?mode=ro', uri=True)
    docs = {normalized(d): (d, split) for d, split in db.execute('SELECT id,split FROM documents')}
    cases = []
    def base(suffix, category):
        original = originals['MET-RU-' + suffix]
        if (original['language'] != 'ru' or original['is_translation'] is not False
                or original['origin'] != 'native_russian_source_not_translation'
                or original['task_type'] != 'answerable'):
            raise ValueError('Unmodified native answerable source required')
        doc, split = docs[normalized(original['doc_id'])]
        if split not in ('test', 'validation'):
            raise ValueError('Training/pilot sources excluded')
        source = sources[original['source_id']]
        quote = original['evidence_quote']
        needle = normalized(quote)
        # statements.sentence is a Sentence UID, not its scientific text.
        uids = [uid for uid, payload in db.execute('SELECT uid,payload FROM statements WHERE doc=?', (doc,))
                if len(needle) >= 20 and needle in normalized(unpack(payload).get('sentence', ''))]
        row = dict(original, dataset='stratified30_ru', category=category,
            source_split=split, oracle_context=source['text'],
            gold=dict(doc_id=doc, sentence=quote, evidence_quote=quote, source_statement_uids=uids),
            tags=dict(chemical_formula=category=='chemical_formula', number_unit=category=='number_unit',
                      calculation_candidate=category=='calculation'))
        return row
    for suffix in FORMULAS:
        row = base(suffix, 'chemical_formula')
        if not formula_tokens(row['question'] + ' ' + row['reference_answer']):
            raise ValueError('Chemical formula missing')
        cases.append(row)
    cases.extend(base(suffix, 'number_unit') for suffix in NUMBERS)
    for i, (suffix, question, expression, expected, unit, reference) in enumerate(CALCULATIONS, 1):
        row = base(suffix, 'calculation')
        if row['source_split'] != 'test':
            raise ValueError('Arithmetic requires test source')
        row.update(id=f'S30-CALC-{i:02d}', original_id=row['id'], question=question,
            reference_answer=reference, reasoning='arithmetic', is_derived=True,
            derivation='Native Russian diagnostic from a held-out source; no translation',
            calculation_gold=dict(expression=expression, expected_values=expected,
                expected_unit=unit, tolerance=.02, source_review='operands checked against original source; no expert review'))
        cases.append(row)
    db.close()
    for c in cases:
        c['question_key'] = digest(c['question'])
    if len(cases) != 30 or len({c['question_key'] for c in cases}) != 30:
        raise ValueError('Exactly 30 different questions required')
    selection = dict(version=1, ids=[c['id'] for c in cases], size=30,
        categories=dict(Counter(c['category'] for c in cases)),
        source_splits=dict(Counter(c['source_split'] for c in cases)),
        source_documents=len({normalized(c['doc_id']) for c in cases}),
        source_fragments=len({c['source_id'] for c in cases}),
        language='ru', question_translation=False, cross_language_tasks=0,
        selection_uses_retrieval_or_answer_results=False,
        selection='Content-reviewed formulas/numbers, ten arithmetic sources; frozen before retrieval',
        original_questions_sha256=checksum(Path('outputs/metallurgy_qa_native_v1/answers_ru.jsonl')),
        sources_sha256=checksum(Path('outputs/metallurgy_qa_native_v1/reference_sources.jsonl')),
        note='25 test + 5 validation questions; no model/threshold selection on this audit; diagnostic, not expert gold')
    out.mkdir(parents=True, exist_ok=True)
    frozen_json(out/'selection.json', selection)
    for name, rows in [('inputs.jsonl', [dict(id=c['id'], question=c['question'], language=c['language']) for c in cases]),
                       ('gold.jsonl', cases)]:
        path = out/name
        content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows)
        if path.exists() and path.read_text() != content:
            raise ValueError('Frozen dataset changed: '+name)
        path.write_text(content)
    return cases


def main():
    import httpx
    from .run import LocalCalls, process_case
    from pdfscan.rag.query_subgraph.full_corpus import checksum
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=OUT)
    p.add_argument('--stage', choices=['prepare', 'retrieval', 'answers'], required=True)
    args = p.parse_args(); out = args.out
    cases = prepare(out)
    if args.stage == 'prepare':
        print((out/'selection.json').read_text()); return
    model = next(m for m in httpx.get('http://127.0.0.1:11434/api/tags', timeout=15).json()['models']
                 if m['name'] == 'qwen3:8b')
    config = dict(version=1, run=str(RUN), index_manifest=INDEX, index_sha256=checksum(RUN/INDEX),
        checkpoint_sha256=json.loads((RUN/INDEX).read_text())['checkpoint_sha256'],
        model=model['name'], model_digest=model['digest'], seed=2026,
        modes=MODES, protected_channels=PROTECTED, shared_candidate_budget=256,
        pool_per_gnn_head=128, top_k=8, reranker='BAAI/bge-reranker-v2-m3',
        reranker_threshold=.55, reranker_max_length=512, context_chars=10000, per_evidence_chars=1600,
        oracle=True, adaptive_coverage_loop=False, question_translation=False,
        selection_sha256=checksum(out/'selection.json'),
        source_sha256={str(path): checksum(path) for path in [Path(__file__),
            Path(__file__).with_name('protocol.py'), Path(__file__).with_name('full_gnn.py'),
            Path(__file__).with_name('run.py'), Path(__file__).parent.parent/'retrieval.py']})
    frozen_json(out/'config.json', config)
    calls = LocalCalls(out, model['digest'])
    try:
        if args.stage == 'retrieval':
            engine = StratifiedRetrieval(out, calls)
            try:
                if not (out/'coverage.json').exists():
                    atomic_json(out/'coverage.json', engine.coverage(cases))
                for i, case in enumerate(cases, 1):
                    path = out/'retrieval'/(case['question_key']+'.json')
                    if not path.exists():
                        atomic_json(path, engine.search(case['question']))
                    status = dict(stage='retrieval', done=i, total=len(cases), id=case['id'])
                    print(json.dumps(status), flush=True); atomic_json(out/'status.json', status)
                from .full_gnn_audit import export_parents
                export_parents(out)
            finally:
                engine.close()
        else:
            for i, case in enumerate(cases, 1):
                retrieval = json.loads((out/'retrieval'/(case['question_key']+'.json')).read_text())
                process_case(case, retrieval, calls, out, oracle=True)
                status = dict(stage='answers', done=i, total=len(cases), id=case['id'])
                print(json.dumps(status), flush=True); atomic_json(out/'status.json', status)
    finally:
        calls.http.close(); calls.db.close()


if __name__ == '__main__':
    main()
