"""Judge calibration on the existing 60 labeled candidate answers; no generator runs."""
import argparse
from collections import Counter
import httpx
from pathlib import Path

from .protocol import load_cases, atomic_json
from .run import LocalCalls, MODEL, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    tags = httpx.get('http://127.0.0.1:11434/api/tags').json()
    model = next(m for m in tags['models'] if m['name'] == MODEL)
    calls = LocalCalls(out, model['digest']); rows = []
    for case in load_cases('.'):
        if case['dataset'] != 'pilot_ru': continue
        try:
            grade = evaluate(calls, case, case['candidate_answer'], '[E1]\n'+case['oracle_context'])
            rows.append({'id': case['id'], 'gold_hallucination': case['gold_hallucination'],
                         'gold_error_type': case['gold_error_type'], 'grade': grade})
        except Exception as exc:
            rows.append({'id': case['id'], 'error': str(exc)})
        atomic_json(out/'judge_calibration.json', {'rows': rows, 'status': 'running'})
    confusion = Counter()
    correctness = Counter()
    for r in rows:
        if 'grade' not in r: confusion['ungraded'] += 1; continue
        gold, pred = r['gold_hallucination'], r['grade']['hallucination']
        confusion['tp' if gold and pred else 'fn' if gold else 'fp' if pred else 'tn'] += 1
        gold_correct = r['gold_error_type'] in ('supported','correct_abstention')
        correctness['correct' if (r['grade']['correctness']==1)==gold_correct else 'incorrect'] += 1
    tp,fp,fn = [confusion[k] for k in ('tp','fp','fn')]
    summary = {'rows': rows, 'status': 'complete', 'confusion': dict(confusion),
               'hallucination_f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
               'answer_quality_binary_agreement': correctness['correct']/len(rows),
               'scope': 'development calibration, not independent evaluation of the judge'}
    atomic_json(out/'judge_calibration.json',summary)
    print({k:v for k,v in summary.items() if k!='rows'},flush=True)


if __name__=='__main__': main()
