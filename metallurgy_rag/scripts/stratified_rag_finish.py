"""Resume the frozen audit with one bounded retry for truncated/empty outputs.

Prompts, search, thresholds and model stay unchanged. Preserve failed case files;
retry all policies under the same execution rule. Never accept partial output.
"""
import json
from pathlib import Path
import sys

from pdfscan.rag.benchmark_local import run, stratified
from pdfscan.rag.benchmark_local.protocol import atomic_json, digest
from pdfscan.rag.query_subgraph.full_corpus import checksum


def main():
    out=stratified.OUT
    rule=dict(initial_generation_tokens=256,retry_generation_tokens=512,
        initial_judge_tokens=320,retry_judge_tokens=640,max_retries=1,
        applies_to='all modes including oracle',trigger='truncated or empty local response',
        changes_prompts_search_model_or_threshold=False,
        wrapper_sha256=checksum(Path(__file__)))
    stratified.frozen_json(out/'execution-recovery.json',rule)
    for path in (out/'cases').glob('*.json'):
        row=json.loads(path.read_text())
        if any('error' in r for r in row['results'].values()):
            target=out/'initial-errors'/path.name;target.parent.mkdir(exist_ok=True)
            if target.exists():raise ValueError('Repeated unresolved failure: '+str(path))
            path.rename(target)
    original=run.LocalCalls.call
    def bounded(self,messages,*,schema=None,max_tokens=256):
        try:
            return original(self,messages,schema=schema,max_tokens=max_tokens)
        except ValueError as exc:
            if not str(exc).startswith('Truncated or empty local response:'):
                raise
            limit=512 if schema is None else 640
            if max_tokens>=limit:raise
            event=dict(prompt_sha256=digest(messages),initial_tokens=max_tokens,retry_tokens=limit,
                       schema=schema is not None,initial_error=str(exc))
            with (out/'execution-retries.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
            print(json.dumps(dict(stage='bounded_retry',**event)),flush=True)
            return original(self,messages,schema=schema,max_tokens=limit)
    run.LocalCalls.call=bounded
    sys.argv=['stratified','--stage','answers','--out',str(out)]
    stratified.main()


if __name__=='__main__':main()
