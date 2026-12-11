"""Complete read-only Neo4j export, separate from bounded historical snapshots."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import time

from dotenv import dotenv_values
from neo4j import GraphDatabase, READ_ACCESS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / 'data/graph_search/full_20261201_v1'

QUERIES = {
    'nodes': 'MATCH (n:Term) RETURN n{.*} AS value',
    'relations': '''MATCH (a:Term)-[r:REL]->(b:Term)
        RETURN {source:a.id, target:b.id, predicate:r.predicate, count:r.count, origin:r.origin} AS value''',
    'sentences': 'MATCH (s:Sentence) RETURN s{.uid,.text,.doc_id,.page,.seq,.formulas} AS value',
    'statements': '''MATCH (st:Statement)
        OPTIONAL MATCH (st)-[:SAID_IN]->(s:Sentence)
        OPTIONAL MATCH (st)-[:SUBJECT]->(a:Term)
        OPTIONAL MATCH (st)-[:OBJECT]->(b:Term)
        RETURN {uid:st.uid, lang:st.lang, predicate:st.predicate,
          subject_frame:st.subject_frame, object_frame:st.object_frame, predicate_frame:st.predicate_frame,
          subject_text:st.subject_text, object_text:st.object_text,
          table_text:st.table_text, table_caption:st.table_caption,
          subject_inherited:st.subject_inherited,
          sentence_uid:s.uid, sentence:s.text, doc_id:s.doc_id, page:s.page,
          source:a.id, target:b.id} AS value''',
    'documents': 'MATCH (d:Document) RETURN d{.*} AS value',
}


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = dotenv_values(ROOT / '.env')
    manifest_path = out / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        'status': 'exporting', 'source': 'existing Neo4j, READ_ACCESS session',
        'database_mutations': False, 'per_document_limit': None, 'predicate_filter': None,
        'gold_or_question_access': False, 'queries': QUERIES,
        'files': {}, 'source_sha256': sha256(Path(__file__).read_bytes()).hexdigest()}
    with GraphDatabase.driver('bolt://127.0.0.1:7690', auth=(cfg.get('NEO4J_USER') or 'neo4j',
                                cfg.get('NEO4J_PASSWORD') or 'neo4jpass')) as driver:
        with driver.session(database=cfg.get('NEO4J_DATABASE') or 'neo4j',
                            default_access_mode=READ_ACCESS, fetch_size=1000) as session:
            manifest['database_counts'] = dict(session.run('MATCH (n) RETURN labels(n)[0],count(*)').values())
            manifest['database_rel_count'] = session.run('MATCH ()-[r:REL]->() RETURN count(r)').single()[0]
            save(manifest_path, manifest)
            for name, query in QUERIES.items():
                path = out / (name + '.jsonl')
                if name in manifest['files'] and path.exists():
                    assert sha256(path.read_bytes()).hexdigest() == manifest['files'][name]['sha256']
                    continue
                temporary = out / (name + '.partial.jsonl')
                count, started, digest = 0, time.monotonic(), sha256()
                languages, documents, missing = Counter(), Counter(), Counter()
                with temporary.open('wb') as stream:
                    for record in session.run(query):
                        value = dict(record['value'])
                        line = (json.dumps(value, ensure_ascii=False) + '\n').encode()
                        stream.write(line); digest.update(line); count += 1
                        if name == 'statements':
                            languages[value.get('lang') or 'unknown'] += 1
                            documents[value.get('doc_id') or 'unattached'] += 1
                            for key in ('uid', 'source', 'target', 'sentence_uid', 'predicate'):
                                if value.get(key) is None: missing[key] += 1
                        if count % 25000 == 0:
                            print(json.dumps({'export': name, 'records': count,
                                              'seconds': round(time.monotonic() - started, 1)}), flush=True)
                temporary.replace(path)
                manifest['files'][name] = {'records': count, 'bytes': path.stat().st_size,
                    'sha256': digest.hexdigest(), 'seconds': time.monotonic() - started}
                if name == 'statements':
                    manifest['statement_languages'] = dict(languages)
                    manifest['statement_documents'] = dict(documents)
                    manifest['missing_statement_links'] = dict(missing)
                save(manifest_path, manifest)
                print(json.dumps({'finished': name, **manifest['files'][name]}), flush=True)
    assert manifest['files']['nodes']['records'] == manifest['database_counts']['Term']
    assert manifest['files']['sentences']['records'] == manifest['database_counts']['Sentence']
    assert manifest['files']['relations']['records'] == manifest['database_rel_count']
    # Optional links may produce duplicate rows; preserve and audit rather than silently discard.
    manifest['statement_row_count_matches_nodes'] = manifest['files']['statements']['records'] == manifest['database_counts']['Statement']
    manifest['status'] = 'complete'
    save(manifest_path, manifest)
    print(json.dumps({'status': 'complete', 'documents': len(manifest['statement_documents']),
                      'statement_rows': manifest['files']['statements']['records']}), flush=True)


if __name__ == '__main__':
    main()
