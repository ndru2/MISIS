"""Prepare local lexical clones and enriched query graphs without annotation egress."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

from pdfscan.rag.learned_graph.data import save_json
from pdfscan.rag.subgraph_search.query import SCHEMA
from .augmentation import (LocalJSON, LEXICON_PROMPT, EXPANSION_PROMPT, EXPANSION_SCHEMA,
    base_lexicon, clean_alternatives, enrich, parse_enriched, schema_items)


def run(source, out_dir, parser_run, annotations):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    source_path = Path(source)/'documents.json'
    if not source_path.exists():
        parent = json.loads((Path(source)/'manifest.json').read_text())['source_run']
        source_path = Path(parent)/'documents.json'
    documents = json.loads(source_path.read_text())
    train = [d for d in documents if d['split'] == 'train']
    if not (out/'lexicon.json').exists():
        lexicon = base_lexicon(train)
        counts = Counter(n['label'] for d in train for n in d['graph']['nodes']
                         if n.get('kind') != 'chem' and not any(c.isdigit() for c in n['label']))
        selected = [s for s, _ in counts.most_common(96)]
        selected += sorted({r['predicate'] for d in train for r in d['graph']['relations']})
        selected = list(dict.fromkeys(selected))
        logs = []
        for start in range(0, len(selected), 12):
            labels = selected[start:start+12]
            client = LocalJSON(schema_items('items', 'label'), max_tokens=1200)
            raw = client.generate([{'role': 'system', 'content': LEXICON_PROMPT},
                {'role': 'user', 'content': json.dumps(labels, ensure_ascii=False)}])
            parsed = json.loads(raw)
            rejected = []
            for item in parsed['items']:
                if item['label'] not in labels:
                    rejected.append(item)
                    continue
                lexicon.setdefault(item['label'], []).extend(clean_alternatives(
                    item['label'], item['alternatives']))
            logs.append({'labels': labels, 'response': parsed, 'rejected': rejected,
                         'usage': client.calls})
            save_json(out/'lexicon-generation.json', logs)
            print(f'Lexical paraphrases {min(start+12,len(selected))}/{len(selected)}', flush=True)
        lexicon = {k: list(dict.fromkeys(v)) for k, v in lexicon.items()}
        save_json(out/'lexicon.json', lexicon)
    records = []
    for split in ('validation', 'test'):
        for task in json.loads((Path(source)/f'{split}-tasks.json').read_text()):
            records.append({k: task[k] for k in ('task_id', 'question', 'language')} | {'split': split})
    for line in Path(annotations).read_text().splitlines():
        task = json.loads(line)
        records.append({'task_id': task['id'], 'question': task['question'],
                        'language': 'ru', 'split': 'pilot'})
    cache = out/'questions.json'
    results = json.loads(cache.read_text()) if cache.exists() else []
    # Failed records may be retried explicitly after fixing validation; keep prior attempts.
    previous_errors = [r for r in results if r['status'] != 'ok']
    if previous_errors:
        save_json(out/'preparation-errors-before-retry.json',previous_errors)
        results = [r for r in results if r['status'] == 'ok']
    done = {(r['split'], r['task_id'], r['language']) for r in results}

    def process(record):
        started = time.monotonic()
        exp_client, parse_client = LocalJSON(EXPANSION_SCHEMA), LocalJSON(SCHEMA)
        expansion, graph, attempts = None, None, []
        try:
            expansion = enrich(record['question'], exp_client)
            graph, attempts = parse_enriched(expansion, parse_client)
            status, error = 'ok', None
        except Exception as exc:
            status, error = 'error', f'{type(exc).__name__}: {str(exc)[:300]}'
        return record | {'status': status, 'error': error, 'expansion': expansion,
            'query_graph': graph, 'attempts': attempts, 'seconds': time.monotonic()-started,
            'usage': exp_client.calls + parse_client.calls,
            'expansion_attempts':getattr(exp_client,'expansion_attempts',[]),
            'condition_attempts':getattr(parse_client,'condition_attempts',[]),
            'raw_parser_response': getattr(parse_client,'last_response',None)}

    pending = [r for r in records if (r['split'],r['task_id'],r['language']) not in done]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(process, pending):
            results.append(result); save_json(cache, results)
            print(f'Enriched parser {len(results)}/{len(records)} {result["status"]}', flush=True)
    save_json(out/'preparation-manifest.json', {
        'status': 'complete', 'source': str(source), 'raw_parser_run': str(parser_run),
        'model': LocalJSON.model, 'seed': 2026, 'temperature': 0, 'workers': 2,
        'lexicon_prompt': LEXICON_PROMPT, 'expansion_prompt': EXPANSION_PROMPT,
        'training_documents': len(train), 'source_sha256': sha256(source_path.read_bytes()).hexdigest(),
        'train_only_lexicon': True, 'unreviewed_lexical_equivalence': True,
        'question_count': len(records), 'errors': sum(r['status'] != 'ok' for r in results),
        'egress': 'localhost Ollama only; no remote calls; no gold supplied to LLM',
        'query_seconds_total': sum(r['seconds'] for r in results)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='reports/graph_search/subgraph_retrieval_v1')
    parser.add_argument('--out', required=True)
    parser.add_argument('--parser-run', default='reports/graph_search/subgraph_parser_v3')
    parser.add_argument('--annotations', default='datasets/graph_annotation/pilot_v1/annotations.jsonl')
    args = parser.parse_args()
    run(args.source, args.out, args.parser_run, args.annotations)
