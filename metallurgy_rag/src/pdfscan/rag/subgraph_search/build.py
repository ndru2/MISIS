"""Build a fresh graph retrieval index for new documents with a trained encoder."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time

import torch

from pdfscan.rag.learned_graph.data import save_json
from .index import build_index
from .model import TextFeatures, load


def build(documents_path, checkpoint_path, out_dir, *, text_cache=None):
    out, checkpoint = Path(out_dir), Path(checkpoint_path)
    if out.exists():
        raise ValueError('Choose a new output directory')
    out.mkdir(parents=True)
    torch.set_num_threads(2)
    documents = json.loads(Path(documents_path).read_text())
    model, metadata = load(checkpoint)
    candidates = build_index(documents)
    if not candidates:
        raise ValueError('No indexable subgraphs')
    save_json(out/'candidates.json', candidates)
    if text_cache is not None:
        shutil.copyfile(text_cache, out/'text-features.pt')
    text = TextFeatures(out/'text-features.pt')
    started = time.monotonic()
    prepared = text.prepare([c['graph'] for c in candidates])
    vectors = model.encode(prepared)
    shutil.copyfile(checkpoint, out/checkpoint.name)
    torch.save(vectors, out/(checkpoint.stem+'-index.pt'))
    save_json(out/'manifest.json', {'status': 'complete', 'candidate_count': len(candidates),
        'corpus_sha256': sha256(json.dumps(documents,sort_keys=True).encode()).hexdigest(),
        'encoder_sha256': {checkpoint.name: sha256(checkpoint.read_bytes()).hexdigest()},
        'candidate_sha256': sha256((out/'candidates.json').read_bytes()).hexdigest(),
        'source_documents': str(documents_path), 'training_source': metadata['manifest']['source_run'],
        'preparation_seconds': time.monotonic()-started,
        'gold_access': False, 'question_access': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--documents', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--text-cache', default=None, help='Reuse frozen E5 attributes, no fitted vocabulary')
    args = parser.parse_args()
    build(args.documents, args.checkpoint, args.out, text_cache=args.text_cache)
