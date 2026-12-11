"""Select a fixed reasoning-stratified subset, without consulting model outputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import random

from .protocol import atomic_json, read_jsonl
from .formula_audit import formula_tokens


def select(rows, size=100, seed=2026):
    if not 1<=size<=len(rows):raise ValueError('Invalid sample size')
    groups=defaultdict(list)
    for row in rows:groups[row['reasoning']].append(row)
    targets={key:len(value)*size//len(rows) for key,value in groups.items()}
    order=sorted(groups,key=lambda key:(-(len(groups[key])*size%len(rows)),key))
    for key in order[:size-sum(targets.values())]:targets[key]+=1
    rng=random.Random(seed);chosen=[]
    for key in sorted(groups):
        chosen.extend(rng.sample(sorted(groups[key],key=lambda r:r['id']),targets[key]))
    return sorted(chosen,key=lambda r:r['id']),targets


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--size',type=int,default=100);p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args();source=Path('outputs/metallurgy_qa_native_v1/answers_ru.jsonl')
    rows=read_jsonl(source);chosen,targets=select(rows,args.size,args.seed)
    result={'format':'main-ru-fixed-subset-v1','source_sha256':sha256(source.read_bytes()).hexdigest(),
        'seed':args.seed,'size':args.size,'method':'proportional reasoning strata, largest remainders, random within strata',
        'selection_uses_model_results':False,'ids':[r['id'] for r in chosen],
        'reasoning_counts':targets,'task_type_counts':dict(Counter(r['task_type'] for r in chosen)),
        'source_groups':len({r['group_id'] for r in chosen}),
        'source_documents':len({r['doc_id'] for r in chosen}),
        'chemical_formula_count':sum(bool(formula_tokens(r['question']+' '+r['reference_answer'])) for r in chosen)}
    atomic_json(args.out,result);print({k:v for k,v in result.items() if k not in ('ids','source_sha256')})


if __name__=='__main__':main()
