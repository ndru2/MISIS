"""Memory-mapped paired-GAT index, using the unchanged Statement graph model."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from .full_corpus import Store, checksum, write_json
from .model import load
from .search import retrieve


class DiskCandidates:
    def __init__(self, store):
        self.store = store
        if not hasattr(store,'_candidate_count'):
            count=store.db.execute('SELECT count(*) FROM candidates').fetchone()[0]
            maximum=store.db.execute('SELECT max(rowid) FROM candidates').fetchone()[0]
            if count!=maximum:
                raise ValueError('Non-contiguous index rows')
            store._candidate_count=count
        self.count=store._candidate_count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        return self.store.candidate(index + 1)


def mapping_checksum(store):
    """The vector row/Statement address contract, independent of mutable text cache."""
    digest=sha256()
    for rowid,cid,doc,uids in store.db.execute('SELECT rowid,id,doc,uids FROM candidates ORDER BY rowid'):
        digest.update(json.dumps([rowid,cid,doc],ensure_ascii=False).encode())
        digest.update(uids)
    return digest.hexdigest()


def build_vectors(root, checkpoint, name, *, save_base=False):
    root, checkpoint = Path(root), Path(checkpoint)
    path = root / (name + '-index.json')
    if path.exists():
        value = json.loads(path.read_text())
        assert value['checkpoint_sha256'] == checksum(checkpoint)
        if (value['status']=='complete' and all((root/r['filename']).exists() for r in value['vectors'].values())
                and (not save_base or (root/'e5-base.npy').exists())):
            return value
    store = Store(root / 'corpus.sqlite')
    candidates = DiskCandidates(store)
    models, _ = load(checkpoint)
    files = {k: root / (name + '-' + k + '.npy') for k in models}
    vectors = {k: np.lib.format.open_memmap(p.with_suffix('.partial.npy'), mode='w+',
                dtype='<f4', shape=(len(candidates),768)) for k,p in files.items()}
    base = np.lib.format.open_memmap(root/'e5-base.partial.npy', mode='w+', dtype='<f4',
                                   shape=(len(candidates),768)) if save_base else None
    started = time.monotonic()
    with torch.inference_mode():
        for ids, prepared in store.batches(256):
            start = ids[0] - 1
            for kind, model in models.items():
                vectors[kind][start:start+len(ids)] = model(prepared,kind)[0].numpy()
            if base is not None:
                base[start:start+len(ids)] = torch.stack([p['base'] for p in prepared]).numpy()
            if start % 16384 == 0:
                print(json.dumps(dict(stage='graph_vectors', name=name, done=start, total=len(candidates),
                                      seconds=round(time.monotonic()-started,1))),flush=True)
    for k in models:
        vectors[k].flush()
        del vectors[k]
        files[k].with_suffix('.partial.npy').replace(files[k])
    if base is not None:
        base.flush(); del base
        (root/'e5-base.partial.npy').replace(root/'e5-base.npy')
    manifest = dict(status='complete', format='paired-gat-full-memmap-v1', name=name,
        checkpoint=str(checkpoint), checkpoint_sha256=checksum(checkpoint),
        candidate_count=len(candidates), dimensions=768,
        mapping_sha256=mapping_checksum(store),
        corpus_manifest_sha256=checksum(root/'corpus.json'),
        model_representation='unchanged query_subgraph.model.spec/prepare_from_spec/PairEncoder',
        seconds=time.monotonic()-started, gold_access=False, question_access=False,
        vectors={k:dict(filename=p.name,sha256=checksum(p)) for k,p in files.items()})
    write_json(path,manifest)
    store.close()
    return manifest


def score_vectors(query_vectors, index, *, block=8192):
    """One matrix pass per block for all queries; bounded temporary memory."""
    values = np.empty((len(query_vectors),len(index)),dtype=np.float32)
    queries = torch.as_tensor(np.asarray(query_vectors)).float()
    for start in range(0,len(index),block):
        data = torch.from_numpy(np.array(index[start:start+block],copy=True))
        values[:,start:start+len(data)] = (queries @ data.t()).numpy()
    return values


def rank(scores, store, *, pool=128):
    candidates = DiskCandidates(store)
    return retrieve({k:torch.as_tensor(v) for k,v in scores.items()},candidates,pool=pool)


class FullQuestionSubgraphSearch:
    """Explicit full-index runtime; does not accept gold or preselected subgraphs."""

    def __init__(self, run_dir, index='expanded-0-index.json'):
        started=time.monotonic()
        from .model import FrozenText
        from .query import lexical_entries
        self.root=Path(run_dir)
        if Path(index).name != index:
            raise ValueError('index must be a filename in run_dir')
        self.manifest=json.loads((self.root/index).read_text())
        if self.manifest.get('format')!='paired-gat-full-memmap-v1':
            raise ValueError('Unsupported full index format')
        if self.manifest['status']!='complete':
            raise ValueError('Incomplete full index')
        if checksum(self.root/'corpus.json')!=self.manifest['corpus_manifest_sha256']:
            raise ValueError('Corpus manifest mismatch')
        checkpoint=Path(self.manifest['checkpoint'])
        # Older manifests contain the author's absolute host path. A colocated
        # copy is portable across checkouts/containers; its hash must still match.
        local_checkpoint=self.root/checkpoint.name
        if local_checkpoint.is_file():
            checkpoint=local_checkpoint
        elif not checkpoint.is_absolute():
            checkpoint=self.root/checkpoint
        if checksum(checkpoint)!=self.manifest['checkpoint_sha256']:
            raise ValueError('Encoder checksum mismatch')
        self.models,_=load(checkpoint)
        self.vectors={}
        for k,r in self.manifest['vectors'].items():
            path=self.root/r['filename']
            if checksum(path)!=r['sha256']:
                raise ValueError('Vector checksum mismatch: '+k)
            self.vectors[k]=np.load(path,mmap_mode='r')
        self.store=Store(self.root/'corpus.sqlite')
        if mapping_checksum(self.store)!=self.manifest['mapping_sha256']:
            self.store.close()
            raise ValueError('Vector/Statement mapping mismatch')
        if set(self.vectors)!={'node','edge'} or any(v.shape!=(self.manifest['candidate_count'],768)
                or v.dtype!=np.dtype('float32') for v in self.vectors.values()):
            self.store.close()
            raise ValueError('Index vector shape/type mismatch')
        self.text=FrozenText(self.root/'runtime-query-text.pt')
        self.entries=lexical_entries(json.loads((self.root/'lexicon.json').read_text()))
        self.load_seconds=time.monotonic()-started

    def search(self,question,*,pool=128):
        from .model import prepare_from_spec,spec
        from .query import parse
        if not isinstance(pool,int) or pool<1:
            raise ValueError('pool must be a positive integer')
        start=time.monotonic()
        graph,expansion,attempts,usage=parse(question,self.entries)
        data=prepare_from_spec(spec(graph,question=question),self.text)
        with torch.inference_mode():
            scores={k:score_vectors(m.encode([data],k).numpy(),self.vectors[k])[0]
                    for k,m in self.models.items()}
        result=rank(scores,self.store,pool=pool)
        result.update(query_graph=graph, expansion=expansion, parser_attempts=attempts,
            parser_usage=usage, checkpoint=self.manifest['name'],
            constraints_status='unverified' if graph.get('constraints') else 'none_declared')
        elapsed=time.monotonic()-start
        result['cost'].update(full_index=True,index_loading_seconds=self.load_seconds,
            search_seconds=elapsed,cold_total_seconds=self.load_seconds+elapsed)
        return result

    def close(self):
        self.store.close()
