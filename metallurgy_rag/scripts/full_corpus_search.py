"""Full-corpus retrieval experiment. Each stage is explicit and resumable."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from pdfscan.rag.query_subgraph.full_corpus import Store, build, encode_texts, write_json

ROOT = Path(__file__).resolve().parents[1]
EXPORT = ROOT / 'data/graph_search/full_20261201_v1'
RUN = ROOT / 'reports/graph_search/full_corpus_20261201_v1'
OLD = ROOT / 'reports/graph_search/query_subgraph_pairs_v2'
AUDIT = ROOT / 'reports/graph_search/retrieval_diagnostic50_20261129_v1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['build', 'features'])
    p.add_argument('--device', default='mps')
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    if args.stage == 'build':
        value = build(EXPORT, RUN / 'corpus.sqlite', json.loads((OLD / 'source-documents.json').read_text()))
        write_json(RUN / 'corpus.json', value)
        print(json.dumps(value['counts']), flush=True)
    elif args.stage == 'features':
        import torch
        torch.set_num_threads(2)
        store = Store(RUN / 'corpus.sqlite')
        history=RUN/'features-resume-history.json'
        value = encode_texts(store, device=args.device, caches=[AUDIT / 'frozen-text.pt'],
                            previous=json.loads(history.read_text()) if history.exists() else [])
        store.close()
        write_json(RUN / 'features.json', value)


if __name__ == '__main__':
    main()
