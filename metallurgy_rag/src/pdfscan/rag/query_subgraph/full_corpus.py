"""Disk-backed Statement-frame index; no question or gold is read while building.

This indexes explicit Statement SUBJECT/predicate/OBJECT frames, including frames
whose global Term links are missing. It does not repair or create Neo4j RELs.
The representation is exactly ``model.spec`` used by the small paired encoder.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sqlite3
import time
import unicodedata
import zlib

import numpy as np
import torch

from pdfscan.rag.learned_graph.own_data import family_id
from .corpus import key, merge_graphs, slot, statement_graph
from .model import prepare_from_spec, spec


def dump(value):
    return zlib.compress(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode())


def unpack(value):
    return json.loads(zlib.decompress(value))


def lines(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def checksum(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def normalized(text):
    return ' '.join(unicodedata.normalize('NFC', text or '').casefold().split())


def source_signature(graph):
    ns = {n['id']: normalized(n['label']) for n in graph['nodes']}
    return key([[ns[e['from']], e.get('canonical_predicate', e['predicate']), ns[e['to']]]
                for e in graph['edges']])


class Store:
    """SQLite holds compressed raw records, graph specifications and frozen E5 rows."""

    def __init__(self, path):
        self.path = Path(path)
        self.db = sqlite3.connect(path,timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=NORMAL')
        self.db.execute('PRAGMA cache_size=-64000')
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS nodes(id TEXT PRIMARY KEY, payload BLOB);
          CREATE TABLE IF NOT EXISTS relations(source TEXT,predicate TEXT,target TEXT,payload BLOB,
              PRIMARY KEY(source,predicate,target));
          CREATE TABLE IF NOT EXISTS documents(id TEXT PRIMARY KEY,family TEXT,split TEXT,payload BLOB);
          CREATE TABLE IF NOT EXISTS statements(uid TEXT PRIMARY KEY,doc TEXT,sentence TEXT,
              sentence_hash TEXT,signature TEXT,source TEXT,predicate TEXT,target TEXT,payload BLOB);
          CREATE TABLE IF NOT EXISTS candidates(id TEXT UNIQUE,doc TEXT,family TEXT,split TEXT,
              uids BLOB,graph BLOB,spec BLOB);
          CREATE TABLE IF NOT EXISTS texts(text TEXT PRIMARY KEY,chars INTEGER,vector BLOB);
          CREATE INDEX IF NOT EXISTS text_pending ON texts((vector IS NULL),chars);
          CREATE INDEX IF NOT EXISTS text_todo ON texts(chars,text) WHERE vector IS NULL;
          CREATE INDEX IF NOT EXISTS candidate_doc ON candidates(doc);
          CREATE INDEX IF NOT EXISTS candidate_split ON candidates(split);
          CREATE INDEX IF NOT EXISTS statement_doc ON statements(doc);
          CREATE INDEX IF NOT EXISTS statement_sentence ON statements(sentence_hash);
          CREATE INDEX IF NOT EXISTS statement_signature ON statements(signature);
          CREATE INDEX IF NOT EXISTS statement_relation ON statements(source,predicate,target,uid);
        ''')
        if 'tokens' not in {r[1] for r in self.db.execute('PRAGMA table_info(texts)')}:
            self.db.execute('ALTER TABLE texts ADD COLUMN tokens INTEGER')
        self.db.execute('CREATE INDEX IF NOT EXISTS text_token_todo ON texts(tokens) WHERE vector IS NULL')
        self.db.execute('CREATE INDEX IF NOT EXISTS text_token_missing ON texts(tokens) WHERE tokens IS NULL')
        self._vectors = {}

    def close(self):
        self.db.commit()
        self.db.close()

    def add_texts(self, values):
        self.db.executemany('INSERT OR IGNORE INTO texts(text,chars) VALUES(?,?)',
                            ((v, len(v)) for v in set(values)))

    def add_candidate(self, c):
        s = spec(c['graph'])
        self.db.execute('INSERT INTO candidates VALUES(?,?,?,?,?,?,?)',
                        (c['id'], c['doc_id'], c['family'], c['split'],
                         dump([x['uid'] for x in c['statements']]), dump(c['graph']), dump(s)))
        self.add_texts(s['texts'] + [s['base']])

    def candidate(self, rowid):
        r = self.db.execute('SELECT id,doc,family,split,uids,graph FROM candidates WHERE rowid=?', (rowid,)).fetchone()
        return dict(id=r[0], doc_id=r[1], family=r[2], split=r[3],
                    statements=[self.statement(uid) for uid in unpack(r[4])], graph=unpack(r[5]))

    def statement(self, uid):
        row = self.db.execute('SELECT payload FROM statements WHERE uid=?', (uid,)).fetchone()
        return unpack(row[0]) if row else None

    def vector(self, texts):
        values = []
        for t in texts:
            if t not in self._vectors:
                row = self.db.execute('SELECT vector FROM texts WHERE text=?', (t,)).fetchone()
                if row is None or row[0] is None:
                    raise ValueError('Frozen text vector not prepared: ' + t[:120])
                if len(self._vectors) > 16000:
                    self._vectors.clear()
                self._vectors[t] = torch.from_numpy(np.frombuffer(row[0], dtype='<f4').copy())
            values.append(self._vectors[t])
        return torch.stack(values)

    def prepared(self, rowids):
        return [prepare_from_spec(unpack(self.db.execute(
            'SELECT spec FROM candidates WHERE rowid=?', (i,)).fetchone()[0]), self) for i in rowids]

    def batches(self, batch=128, *, where='1', params=()):
        cursor = self.db.execute(f'SELECT rowid,spec FROM candidates WHERE {where} ORDER BY rowid', params)
        while rows := cursor.fetchmany(batch):
            yield [r[0] for r in rows], [prepare_from_spec(unpack(r[1]), self) for r in rows]


def build(export, path, old_documents, *, pairs_per_document=120):
    """Deterministic corpus-only build. Split assignment precedes paraphrasing."""
    export, path = Path(export), Path(path)
    if path.exists():
        raise ValueError('Refusing to overwrite an existing index database')
    started = time.monotonic()
    store = Store(path)
    old = {d['doc_id']: d for d in old_documents}
    old_families = {unicodedata.normalize('NFC', d['family']): d['split'] for d in old_documents}
    docs = {}
    for d in lines(export / 'documents.jsonl'):
        family = unicodedata.normalize('NFC', family_id(d['doc_id']))
        number = int(sha256(('full-20261201:' + family).encode()).hexdigest()[:8], 16) % 100
        split = old.get(d['doc_id'], {}).get('split') or old_families.get(family) or (
            'train' if number < 70 else 'validation' if number < 85 else 'test')
        docs[d['doc_id']] = dict(doc_id=d['doc_id'], family=family, split=split)
        store.db.execute('INSERT INTO documents VALUES(?,?,?,?)',
                         (d['doc_id'], family, split, dump(d)))
    labels = {}
    for n in lines(export / 'nodes.jsonl'):
        # Existing embedding properties are irrelevant to this frozen E5 model.
        n = {k: v for k, v in n.items() if k != 'embedding'}
        labels[n['id']] = n.get('label') or n['id']
        store.db.execute('INSERT INTO nodes VALUES(?,?)', (n['id'], dump(n)))
    rels = set()
    for r in lines(export / 'relations.jsonl'):
        identity = (r['source'], r['predicate'], r['target'])
        rels.add(identity)
        store.db.execute('INSERT INTO relations VALUES(?,?,?,?)', (*identity, dump(r)))
    store.db.commit()
    counts = Counter()
    for st in lines(export / 'statements.jsonl'):
        counts['raw_statement_rows'] += 1
        d = docs.get(st['doc_id'])
        if not d:
            counts['missing_document'] += 1
            continue
        a = slot(st, 'subject') or labels.get(st['source'])
        b = slot(st, 'object') or labels.get(st['target'])
        if not st.get('sentence') or not st.get('predicate'):
            counts['missing_sentence_or_predicate'] += 1
            continue
        r = dict(source=st['source'] or 'local-subject', target=st['target'] or 'local-object', predicate=st['predicate'])
        graph = statement_graph(st, r, {r['source']: a or '?unresolved_subject', r['target']: b or '?unresolved_object'})
        # A missing extraction slot remains explicitly unknown. The source
        # sentence stays searchable without inventing a scientific relation.
        for node, value in zip(graph['nodes'], (a, b)):
            if not value:
                node['variable'] = True
                node['unresolved_extraction_slot'] = True
        counts['partial_frame' if not a or not b else 'complete_frame'] += 1
        st['global_subject_bound'] = bool(st['source'])
        st['global_object_bound'] = bool(st['target'])
        st['global_rel_present'] = (st['source'], st['predicate'], st['target']) in rels
        counts['globally_linked_rel' if st['global_rel_present'] else 'statement_frame_only'] += 1
        store.db.execute('INSERT INTO statements VALUES(?,?,?,?,?,?,?,?,?)', (
            st['uid'], st['doc_id'], st['sentence_uid'], key(normalized(st['sentence'])),
            source_signature(graph), st['source'], st['predicate'], st['target'], dump(st)))
        store.add_candidate(dict(id=key([st['doc_id'], st['uid']]), graph=graph, statements=[st], **d))
        counts['singletons'] += 1
        if counts['singletons'] % 10000 == 0:
            store.db.commit()
            print(json.dumps(dict(stage='statement_index', **counts)), flush=True)
    store.db.commit()
    # At most 120 deterministic connected same-sentence pairs per document.
    # Keep only the lowest IDs as we enumerate: no quadratic result list in RAM.
    import heapq
    for d in sorted(docs.values(), key=lambda d: d['doc_id']):
        groups = defaultdict(list)
        for rowid, uidblob in store.db.execute('SELECT rowid,uids FROM candidates WHERE doc=?', (d['doc_id'],)):
            uid = unpack(uidblob)[0]
            st = store.statement(uid)
            groups[st['sentence_uid'] or uid].append(rowid)
        heap = []
        for group in groups.values():
            if len(group) < 2:
                continue
            cs = sorted([store.candidate(i) for i in group], key=lambda c: c['id'])
            for a, b in combinations(cs, 2):
                if not ({n['label'] for n in a['graph']['nodes'] if not n.get('variable')} &
                        {n['label'] for n in b['graph']['nodes'] if not n.get('variable')}):
                    continue
                cid = key([a['id'], b['id']])
                value = (-int(cid, 16), cid, a['id'], b['id'])
                if len(heap) < pairs_per_document:
                    heapq.heappush(heap, value)
                elif value > heap[0]:
                    heapq.heapreplace(heap, value)
        for _, cid, a, b in sorted(heap, key=lambda x: x[1]):
            ca, cb = [store.candidate(store.db.execute('SELECT rowid FROM candidates WHERE id=?', (v,)).fetchone()[0]) for v in (a, b)]
            store.add_candidate(dict(id=cid, graph=merge_graphs([ca['graph'], cb['graph']]),
                                     statements=ca['statements'] + cb['statements'], **d))
            counts['pairs'] += 1
        store.db.commit()
    counts['texts'] = store.db.execute('SELECT count(*) FROM texts').fetchone()[0]
    document_counts = [dict(doc_id=d, family=f, split=s, candidates=n) for d, f, s, n in
        store.db.execute('SELECT doc,family,split,count(*) FROM candidates GROUP BY doc ORDER BY doc')]
    manifest = dict(status='corpus_built', counts=dict(counts), documents=document_counts,
        metadata_documents=len(docs), indexed_documents=len(document_counts),
        all_renderable_statements=True, per_document_statement_limit=None,
        pairs_per_document=pairs_per_document, gold_access=False, question_access=False,
        frame_policy='Explicit Statement frames with sentence; absent slots are variable nodes, absent global Term/REL links flagged, never repaired.',
        splits='Old source-family splits retained; new NFC-normalized families SHA256 full-20261201: 70/15/15 before paraphrases.',
        export_manifest_sha256=checksum(export / 'manifest.json'), preparation_seconds=time.monotonic() - started)
    store.close()
    return manifest


def encode_texts(store, *, device='mps', caches=(), previous=()):
    """Frozen fp32 E5, same roles/tokenizer/max512, bounded memory and resumable."""
    from transformers import AutoModel, AutoTokenizer
    started = time.monotonic()
    imported = 0
    for cache in caches:
        data = torch.load(cache, weights_only=True, map_location='cpu')
        assert data['model'] == 'intfloat/multilingual-e5-base' and data['max_length'] == 512
        for text, vector in data['values'].items():
            imported += store.db.execute('UPDATE texts SET vector=? WHERE text=? AND vector IS NULL',
                (vector.numpy().astype('<f4').tobytes(), text)).rowcount
        store.db.commit()
        del data
    tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-base', local_files_only=True)
    # Exact token lengths prevent padding Russian/formula-rich text to the
    # longest unrelated example in a character bucket. This changes neither
    # roles, truncation nor the fp32 encoder. Original lengths audit truncation.
    tokenized=0
    while True:
        rows=store.db.execute('SELECT rowid,text FROM texts WHERE tokens IS NULL LIMIT 2048').fetchall()
        if not rows:break
        lengths=tokenizer([r[1] for r in rows],truncation=False,return_length=True)['length']
        store.db.executemany('UPDATE texts SET tokens=? WHERE rowid=?',zip(lengths,[r[0] for r in rows]))
        tokenized+=len(rows);store.db.commit()
        if tokenized%65536<2048:
            print(json.dumps(dict(stage='token_lengths',done=tokenized,seconds=round(time.monotonic()-started,1))),flush=True)
    model = AutoModel.from_pretrained('intfloat/multilingual-e5-base', local_files_only=True).eval().to(device)
    done = truncated = 0
    total = store.db.execute('SELECT count(*) FROM texts WHERE vector IS NULL').fetchone()[0]
    while True:
        rows = store.db.execute('SELECT text,tokens FROM texts WHERE vector IS NULL ORDER BY tokens,rowid LIMIT 256').fetchall()
        if not rows:
            break
        # Modest batches performed best on the local concurrent Metal workload.
        batch = 64 if rows[0][1] < 48 else 32 if rows[0][1] < 128 else 16
        chunk = [r[0] for r in rows[:batch]]
        lengths = tokenizer(chunk, truncation=False)['input_ids']
        truncated += sum(len(v) > 512 for v in lengths)
        encoded = tokenizer(chunk, padding=True, truncation=True, max_length=512, return_tensors='pt')
        with torch.inference_mode():
            encoded = {k: v.to(device) for k, v in encoded.items()}
            hidden = model(**encoded).last_hidden_state
            mask = encoded['attention_mask'].unsqueeze(-1)
            vectors = torch.nn.functional.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1).cpu().numpy()
        store.db.executemany('UPDATE texts SET vector=? WHERE text=?',
            ((v.astype('<f4').tobytes(), t) for t, v in zip(chunk, vectors)))
        done += len(chunk)
        store.db.commit()
        if done % 1024 < batch:
            print(json.dumps(dict(stage='frozen_e5', done=done, total=total, imported=imported,
                tokens=rows[0][1], seconds=round(time.monotonic() - started, 1))), flush=True)
    del model
    if device == 'mps':
        torch.mps.empty_cache()
    return dict(model='intfloat/multilingual-e5-base', dtype='float32', max_length=512, device=device,
                imported=imported+sum(p['imported'] for p in previous),
                encoded=done+sum(p['encoded'] for p in previous),
                encoded_this_process=done,imported_this_process=imported,
                truncated_new_this_process=truncated,
                truncated_texts_in_cache=store.db.execute('SELECT count(*) FROM texts WHERE tokens>512').fetchone()[0],
                seconds=time.monotonic()-started+sum(p['seconds'] for p in previous),
                seconds_this_process=time.monotonic()-started,previous_processes=list(previous),
                batching='Exact original token length; fp32, same max512; numerical compatibility tested separately.')
