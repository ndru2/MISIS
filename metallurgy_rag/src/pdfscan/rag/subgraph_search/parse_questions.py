"""Bounded local Ollama question parsing, cached with errors and model provenance."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import httpx

from pdfscan.rag.learned_graph.data import save_json
from .query import PROMPT, SCHEMA, QuestionParser


class LocalParserLLM:
    model = 'qwen3:8b'

    def generate(self, messages, *, temperature=0):
        response = httpx.post('http://localhost:11434/api/chat', json={
            'model': self.model, 'messages': messages, 'stream': False, 'think': False,
            'format': SCHEMA, 'options': {'temperature': 0, 'seed': 2026, 'num_predict': 900}},
            timeout=90)
        response.raise_for_status()
        self.last_response = response.json()['message']['content']
        return self.last_response


def run(run_dir, out_dir, annotations, *, provider='local'):
    if provider == 'local':
        factory = LocalParserLLM
        model_name, endpoint, max_tokens = LocalParserLLM.model, 'localhost Ollama', 900
    elif provider == 'openrouter':
        from dotenv import dotenv_values
        from .openrouter import OpenRouterParserLLM
        cfg = dotenv_values('.env')
        def factory():
            return OpenRouterParserLLM(model=cfg.get('OPENROUTER_MODEL'),
                                       api_key=cfg.get('OPENROUTER_API_KEY'))
        probe = factory()  # Validate configuration before creating a partial run.
        model_name, endpoint, max_tokens = probe.model, probe.endpoint, probe.max_tokens
    else:
        raise ValueError('Unknown question parser provider')
    root, out = Path(run_dir), Path(out_dir)
    if out.exists():
        raise ValueError('Choose a new parser output directory')
    out.mkdir(parents=True)
    records = []
    for split in ('validation', 'test'):
        tasks = json.loads((root/f'{split}-tasks.json').read_text())
        for t in tasks:
            records.append({k: t[k] for k in ('task_id', 'question', 'language')} | {'split': split})
    for line in Path(annotations).read_text().splitlines():
        t = json.loads(line)
        records.append({'task_id': t['id'], 'question': t['question'], 'language': 'ru', 'split': 'pilot'})
    results = []

    def parse(record):
        started = time.monotonic()
        client = factory()
        parser = QuestionParser(client)
        try:
            graph = parser.parse(record['question'])
            result = record | {'query_graph': graph, 'status': 'ok'}
        except Exception as exc:
            result = record | {'query_graph': None, 'status': 'error',
                               'error_type': type(exc).__name__, 'error': str(exc)[:300]}
        return result | {'seconds': time.monotonic()-started,
                         'raw_response': getattr(client, 'last_response', None),
                         'attempts': parser.attempts, 'api_usage': getattr(client, 'usage', [])}

    workers = 4 if provider == 'openrouter' else 2
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(parse, records)):
            results.append(result)
            print(f'Parsed {i+1}/{len(records)} {result["split"]} {result["status"]}', flush=True)
            save_json(out/'questions.json', results)
    save_json(out/'manifest.json', {'model': model_name, 'endpoint': endpoint, 'provider': provider,
        'workers': workers,
        'temperature': 0, 'seed': 2026 if provider == 'local' else None,
        'think': False, 'max_tokens': max_tokens,
        'prompt_sha256': sha256(PROMPT.encode()).hexdigest(), 'prompt': PROMPT,
        'json_schema': SCHEMA, 'schema_constrained_decoding': True,
        'source_run': str(root), 'errors': sum(r['status'] != 'ok' for r in results),
        'knowledge_access': 'Question and general schema only; no answers, corpus, gold IDs or examples.',
        'structural_validation_retries': 1, 'gold_or_manual_fallback': False})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--annotations', default='datasets/graph_annotation/pilot_v1/annotations.jsonl')
    parser.add_argument('--provider', choices=['local', 'openrouter'], default='local',
                        help='Remote question-only egress requires explicit user authorization')
    args = parser.parse_args()
    run(args.run, args.out, args.annotations, provider=args.provider)
