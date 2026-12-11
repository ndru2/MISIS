"""Source-family split and conservative source-grounded synthetic positives.

No retrieval scores are read. Only unknown-object templates are used so that
the source object/effect/number cannot be copied into an input question.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import time

from pdfscan.rag.query_subgraph.corpus import natural_pairs, key
from pdfscan.rag.query_subgraph.full_corpus import Store, unpack, normalized, write_json, checksum
from full_corpus_search import OLD, ROOT, RUN

DATA = ROOT / 'datasets/retrieval_audit/full_corpus_20261201_v1'


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / 'manifest.json').exists():
        raise ValueError('Dataset already frozen')
    store = Store(RUN / 'corpus.sqlite')
    held_sentences = {r[0] for r in store.db.execute('''SELECT DISTINCT s.sentence_hash
        FROM statements s JOIN documents d ON s.doc=d.id WHERE d.split<>'train' ''')}
    held_signatures = {r[0] for r in store.db.execute('''SELECT DISTINCT s.signature
        FROM statements s JOIN documents d ON s.doc=d.id WHERE d.split<>'train' ''')}
    old_docs = {d['doc_id'] for d in json.loads((OLD / 'source-documents.json').read_text())}
    groups = defaultdict(list)
    rejected = Counter()
    # Singletons precede pairs in the index. No gold-dependent candidate insertion.
    singles = json.loads((RUN / 'corpus.json').read_text())['counts']['singletons']
    for rowid, cid, doc, family, split, gblob, ublob in store.db.execute(
        'SELECT rowid,id,doc,family,split,graph,uids FROM candidates WHERE rowid<=?', (singles,)):
        graph = unpack(gblob)
        if any(n.get('variable') for n in graph['nodes']):
            rejected['partial_frame'] += 1
            continue
        uid = unpack(ublob)[0]
        h, sig = store.db.execute('SELECT sentence_hash,signature FROM statements WHERE uid=?', (uid,)).fetchone()
        if split == 'train' and (h in held_sentences or sig in held_signatures):
            rejected['train_sentence_or_frame_overlap_heldout'] += 1
            continue
        if split == 'pilot':
            continue
        st = store.statement(uid)
        c = dict(id=cid, doc_id=doc, family=family, split=split, graph=graph, statements=[st])
        ins, gold = natural_pairs([c], per_family=1)
        if not ins or ins[0]['shape'] != 'unknown_object':
            continue
        # A long subject can still quote the answer; restrict to short named
        # entities/processes, not a clause or an anaphoric generic pronoun.
        a = graph['nodes'][0]['label']
        if len(a.split()) > 12 or normalized(a) in {'it', 'this', 'these', 'they', 'это', 'он', 'она', 'они', 'работа', 'результат'}:
            rejected['unusable_subject'] += 1
            continue
        if any(token in normalized(a).split() for token in ('which', 'that', 'который', 'которая', 'которые')):
            continue
        # Preserve old test for regression, new test comes only from new sources.
        if split == 'test' and doc in old_docs:
            continue
        groups[(family, split, ins[0]['language'])].append((key([cid, 'full-dataset']), ins, gold, rowid))
        # Bound memory while retaining deterministic hash-minimum records.
        if len(groups[(family, split, ins[0]['language'])]) > 24:
            groups[(family, split, ins[0]['language'])] = sorted(groups[(family, split, ins[0]['language'])])[:12]
    selected = []
    # Train: two originals per family and source language, two paraphrases each.
    # Validation: one original per family/language. Test: up to four RU originals.
    for (family, split, language), values in sorted(groups.items()):
        limit = 2 if split == 'train' else 1 if split == 'validation' else 10
        selected.extend(sorted(values)[:limit])
    train = [v for v in selected if v[1][0]['split'] == 'train']
    validation = [v for v in selected if v[1][0]['split'] == 'validation']
    test = sorted([v for v in selected if v[1][0]['split'] == 'test' and v[1][0]['language'] == 'ru'])[:50]
    assert len(test) == 50, ('Not enough new RU test sources', len(test))
    inputs, gold = [], []
    for _, ins, gs, rowid in train + validation + test:
        # Both views train; one canonical phrasing per held-out original.
        views = range(2) if ins[0]['split'] == 'train' else range(1)
        for i in views:
            inputs.append(ins[i])
            gold.append(dict(gs[i], positive_rowid=rowid))
    for name, rows in [('inputs.jsonl', inputs), ('gold.jsonl', gold)]:
        (DATA / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    manifest = dict(status='frozen_before_parsing_training_retrieval',
        creation='Own complete Statement graph, deterministic unknown-object questions and two phrasings; no external data.',
        source_split_before_paraphrases=True,
        inputs_by_split=dict(Counter(r['split'] for r in inputs)),
        origins_by_split={s:len({r['origin_group'] for r in inputs if r['split']==s}) for s in ('train','validation','test')},
        families_by_split={s:len({r['family'] for r in inputs if r['split']==s}) for s in ('train','validation','test')},
        languages_by_split={s:dict(Counter(r['language'] for r in inputs if r['split']==s)) for s in ('train','validation','test')},
        rejections=dict(rejected), negative_labels='none; unknown candidates excluded',
        contamination='Train source sentence hashes and framed triple signatures excluded if found in any held-out document.',
        test='50 RU questions over RU passages from new test sources; synthetic, not expert or real-user gold.',
        limitations=['Source quoted subject phrases make this a weak synthetic diagnostic.',
                     'Original document titles may not identify all chapters/reprints; exact sentence/triple decontamination is applied.',
                     'Previously used 50 natural questions remain regression only, never selection.'],
        files={n:checksum(DATA/n) for n in ('inputs.jsonl','gold.jsonl')})
    write_json(DATA / 'manifest.json', manifest)
    write_json(RUN / 'training-protocol.json', dict(status='frozen_before_training',
        architecture='Existing separate PairEncoder node/edge GAT; E5 and Qwen frozen; unchanged bounded residual and positive-only loss.',
        initialization='Fine-tune corresponding old paired_gat seed 0/1/2 checkpoints.',
        seeds=[0,1,2], epochs=12, lr=0.001, weight_decay=0.0001, batch_size=8, clip_norm=1.,
        selection='Fixed final epoch12, inherited epoch budget; no test/validation-driven checkpoint or threshold selection.',
        validation='Report held-out retrieval after training; no hyperparameter search.',
        methods=['old GAT on full index','expanded GAT on same full index','frozen E5 raw/hints','graph_core snapshot adapter'],
        output='128 Statement per GNN channel; full RRF union, top8 and broad pool; no reranker/generation.',
        data_manifest_sha256=checksum(DATA/'manifest.json')))
    store.close()
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def native_test():
    """Freeze real benchmark questions from new test sources, before any scoring."""
    from pdfscan.rag.query_subgraph.full_corpus import lines
    target = DATA / 'native50'
    target.mkdir(parents=True, exist_ok=True)
    if (target / 'manifest.json').exists():
        raise ValueError('Native test already frozen')
    store = Store(RUN / 'corpus.sqlite')
    docs = {normalized(d):d for d,s in store.db.execute('SELECT id,split FROM documents') if s=='test'}
    old = json.loads((OLD/'source-documents.json').read_text())
    old_docs = {normalized(d['doc_id']) for d in old}
    old_training_sentences = {normalized(s.get('sentence','')) for d in old if d['split'] in ('train','validation')
                              for r in d['graph']['relations'] for s in r['statements']}
    groups, cache = defaultdict(list), {}
    for q in lines(ROOT/'outputs/metallurgy_qa_native_v1/answers_ru.jsonl'):
        identity = normalized(q['doc_id'])
        if not q['answerable_from_evidence'] or identity not in docs or identity in old_docs:
            continue
        doc = docs[identity]
        if doc not in cache:
            cache[doc] = {s['sentence_uid']:s for (b,) in store.db.execute(
                'SELECT payload FROM statements WHERE doc=?',(doc,)) if (s:=unpack(b)).get('sentence')}
        quote = normalized(q['evidence_quote'])
        matches = [s for s in cache[doc].values() if len(normalized(s['sentence']))>=35 and
            (quote in normalized(s['sentence']) or normalized(s['sentence']) in quote) and
            normalized(s['sentence']) not in old_training_sentences]
        if len(matches) != 1:
            continue
        st = matches[0]
        # Primary additional test uses Russian source sentences as requested.
        import re
        if not re.search('[а-яё]', st['sentence'], re.I):
            continue
        accepted = [uid for (uid,) in store.db.execute('SELECT uid FROM statements WHERE sentence_hash=?',
                                                      (key(normalized(st['sentence'])),))]
        groups[doc].append((key(['native50-20261201',q['id']]), q, st, accepted))
    # Round-robin source balancing, fixed by hashes; no search outcomes involved.
    ordered = [sorted(v) for _,v in sorted(groups.items())]
    chosen=[]
    for round_index in range(max(map(len,ordered), default=0)):
        for group in ordered:
            if round_index<len(group):
                chosen.append(group[round_index])
    chosen=chosen[:50]
    assert len(chosen)==50, ('Not enough independently matched native questions',len(chosen))
    inputs=[];gold=[]
    for _,q,st,accepted in chosen:
        qid='N50-'+q['id']
        inputs.append(dict(id=qid, origin_group=qid, family=family_id(st['doc_id']),
            split='test', language='ru', question=q['question']))
        gold.append(dict(id=qid, source_statement_uids=accepted, sentence=st['sentence'],
            sentence_uid=st['sentence_uid'], doc_id=st['doc_id'], page=st['page'],
            evidence_quote=q['evidence_quote'], reference_answer=q['reference_answer'],
            annotation_scope='Existing QA1000 reference source; unique normalized quote/Sentence containment, not new expert verification.'))
    for n,rs in [('inputs.jsonl',inputs),('gold.jsonl',gold)]:
        (target/n).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rs))
    write_json(target/'manifest.json',dict(status='frozen_before_training_and_retrieval',count=50,
        questions_language='ru',source_sentence_language='ru',source_documents=len({r['doc_id'] for r in gold}),
        unique_source_sentences=len({normalized(r['sentence']) for r in gold}),
        source='outputs/metallurgy_qa_native_v1/answers_ru.jsonl',
        selection='New held-out test documents only; answerable; unique exact normalized quote/Sentence containment; hash/round-robin source balancing.',
        excluded_old_train_validation_sentence_overlap=True,
        limitations=['Previously model-generated and model-checked QA1000, expert review pending.',
                     'Known source-fragment retrieval only; a Sentence hit does not prove sufficient scientific evidence.',
                     'Several questions may share a source sentence; uncertainty should be grouped by source.'],
        files={n:checksum(target/n) for n in ('inputs.jsonl','gold.jsonl')}))
    store.close()


def parse_questions(endpoint, workers=2, *, native=False):
    from retrieval_audit50 import LocalParserClient
    from pdfscan.rag.query_subgraph.query import lexical_entries, parse
    from pdfscan.rag.subgraph_search.query import SCHEMA
    from pdfscan.rag.query_subgraph.full_corpus import lines
    inputs = list(lines((DATA/'native50' if native else DATA) / 'inputs.jsonl'))
    entries = lexical_entries(json.loads((OLD / 'lexicon.json').read_text()))
    path = RUN / ('native50-parsed.jsonl' if native else 'parsed.jsonl')
    previous = list(lines(path)) if path.exists() else []
    done = {r['id'] for r in previous}
    # As in the previous training, equivalent templates share parsed topology;
    # question-specific E5 base/hints remain distinct.
    tasks = {r['origin_group']: r for r in inputs if native or r['id'].endswith('-0')}
    def one(r):
        client = LocalParserClient(SCHEMA, endpoint)
        try:
            graph, expansion, attempts, _ = parse(r['question'], entries, llm=client)
            result = dict(status='ok', graph=graph, attempts=attempts)
        except Exception as exc:
            result = dict(status='error', graph=None, error=str(exc))
        return dict(id=r['id'], question=r['question'], calls=client.calls, **result)
    with ThreadPoolExecutor(max_workers=workers) as pool, path.open('a') as stream:
        futures = [pool.submit(one, r) for r in tasks.values() if r['id'] not in done]
        for future in as_completed(futures):
            row = future.result()
            stream.write(json.dumps(row, ensure_ascii=False) + '\n'); stream.flush()
            done.add(row['id'])
            print(json.dumps(dict(stage='parse', done=len(done), total=len(tasks), id=row['id'], status=row['status'])), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare','parse','native','parse-native'])
    p.add_argument('--endpoint', default='http://127.0.0.1:11435')
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if args.stage == 'prepare':
        prepare()
    elif args.stage == 'native':
        from pdfscan.rag.learned_graph.own_data import family_id
        native_test()
    else:
        parse_questions(args.endpoint, args.workers, native=args.stage=='parse-native')
