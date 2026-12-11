"""Cache frozen source/query attributes and graph tensors independently of labels."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from pdfscan.rag.learned_graph.data import save_json
from .model import FrozenText,prepare_from_spec,spec
from .query import attach_hints,expand,lexical_entries


def run(run_dir):
    root=Path(run_dir)
    if (root/'features-ready.json').exists():return
    torch.set_num_threads(2);started=time.monotonic()
    candidates=json.loads((root/'candidates.json').read_text())
    inputs=json.loads((root/'inputs.json').read_text())
    entries=lexical_entries(json.loads((root/'lexicon.json').read_text()))
    cs=[spec(c['graph']) for c in candidates]
    qs=[spec(attach_hints(r['query_graph'],expand(r['question'],entries)),question=r['question']) for r in inputs]
    text=FrozenText(root/'frozen-text.pt')
    text.ensure([t for s in cs+qs for t in s['texts']+[s['base']]])
    torch.save([prepare_from_spec(s,text) for s in cs],root/'prepared-index.pt')
    torch.save({r['id']:prepare_from_spec(s,text) for r,s in zip(inputs,qs)},root/'prepared-teacher.pt')
    save_json(root/'features-ready.json',{'status':'complete','seconds':time.monotonic()-started,
        'candidate_count':len(candidates),'frozen_text_model':text.model_name,'max_tokens':text.max_length,
        'stats':text.stats,'candidate_sha256':sha256((root/'candidates.json').read_bytes()).hexdigest()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    a=p.parse_args();run(a.run)
