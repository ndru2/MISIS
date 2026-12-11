"""Inspect the completed 50-question search diagnostic, without model calls."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
from statistics import mean, pstdev

import retrieval_audit50 as audit


def bootstrap(left, right, gold):
    groups = defaultdict(list)
    for qid in left:
        groups[gold[qid]['source_family']].append(float(left[qid]) - float(right.get(qid, 0)))
    rng = random.Random(20261129)
    names = sorted(groups)
    samples = []
    for _ in range(4000):
        values = [v for name in rng.choices(names, k=len(names)) for v in groups[name]]
        samples.append(mean(values))
    samples.sort()
    return {'difference': mean(float(left[k]) - float(right.get(k, 0)) for k in left),
            'source_groups': len(groups), 'source_group_bootstrap_95': [samples[100], samples[3899]],
            'scope': 'conditional on fixed models and eight previously inspected source families'}


def build():
    manifest = audit.read(audit.RUN / 'evaluation_manifest.json')
    assert manifest['status'] == 'complete'
    inputs = audit.read_lines(audit.DATA / 'inputs.jsonl')
    gold = {r['id']: r for r in audit.read_lines(audit.DATA / 'gold.jsonl')}
    manual = {r['id']: r['query_graph'] for r in audit.read_lines(audit.DATA / 'manual_query_graphs.jsonl')}
    parsed = {r['id']: r for r in audit.read_lines(audit.RUN / 'parsed.jsonl')}
    traces = audit.read_lines(audit.RUN / 'traces.jsonl')
    lookup = {(r['method'], r['parser_mode'], r['seed'], r['id']): r for r in traces}
    summaries = audit.read(audit.RUN / 'summary.json')
    questions = []
    for q in inputs:
        qid = q['id']
        results = {name: lookup[(method, mode, seed, qid)] for name, method, mode, seed in [
            ('gnn', 'paired_gat', 'auto', 0), ('manual_gnn', 'paired_gat', 'manual', 0),
            ('e5_hints', 'e5_hints', None, 0), ('e5_raw', 'e5_raw', None, 0),
            ('graph_core', 'old_graph_core', None, 0), ('clone_gnn', 'clone_dual_gat', 'auto', 0),
            ('no_messages', 'paired_no_messages', 'auto', 0)]}
        graph = parsed[qid]['graph']
        flags = []
        if not graph:
            flags.append('parser_error')
        else:
            if not any(n.get('variable') for n in graph['nodes']) and not any(e.get('predicate_variable') for e in graph['edges']):
                flags.append('no_explicit_unknown')
            if len(graph['edges']) > 2:
                flags.append('more_than_two_query_relations')
            if any(len(n['label']) >= .75 * len(q['question']) for n in graph['nodes']):
                flags.append('whole_question_as_node')
        primary = results['gnn']
        if primary['hit_at_256'] and not primary['hit_at_8']:
            flags.append('source_in_wide_pool_below_top8')
        if not primary['hit_at_8'] and results['manual_gnn']['hit_at_8']:
            flags.append('reference_graph_recovers_top8')
        if not primary['hit_at_8'] and results['e5_hints']['hit_at_8']:
            flags.append('e5_succeeds_gnn_misses_top8')
        if primary['after_sentence_deduplication']['hit_at_8'] and not primary['hit_at_8']:
            flags.append('sentence_dedup_recovers_top8')
        questions.append(dict(q, gold=gold[qid], manual_graph=manual[qid], parsed_graph=graph,
            parser_status=parsed[qid]['status'], parser_error=parsed[qid].get('error'),
            parser_seconds=parsed[qid]['seconds'], flags=flags, results=results))
    def grouped(method, mode, seeds):
        return {qid: mean(lookup[(method, mode, seed, qid)]['hit_at_8'] for seed in seeds) for qid in gold}
    comparisons = {}
    for name, left, right in [
        ('gnn_auto_minus_e5_hints', grouped('paired_gat', 'auto', [0, 1, 2]), grouped('e5_hints', None, [0])),
        ('manual_minus_auto_graph', grouped('paired_gat', 'manual', [0, 1, 2]), grouped('paired_gat', 'auto', [0, 1, 2])),
        ('e5_hints_minus_raw', grouped('e5_hints', None, [0]), grouped('e5_raw', None, [0])),
        ('gnn_auto_minus_old_graph', grouped('paired_gat', 'auto', [0, 1, 2]), grouped('old_graph_core', None, [0]))]:
        comparisons[name] = bootstrap(left, right, gold)
    aggregated = []
    for method, mode in sorted({(r['method'], r['parser_mode'] or '') for r in traces}):
        selected = [r for r in summaries if r['method'] == method and (r['parser'] or '') == mode]
        source_rows = [r for r in traces if r['method'] == method and (r['parser_mode'] or '') == mode]
        item = {'method': method, 'parser': mode or None, 'seeds': len(selected),
                **{f'hit_at_{k}': {'mean_count': mean(r[f'hit_at_{k}'] for r in selected),
                                  'seed_std_count': pstdev(r[f'hit_at_{k}'] for r in selected),
                                  'counts': [r[f'hit_at_{k}'] for r in selected]} for k in [1, 8, 128, 256]},
                'mean_unique_sentences_at_8': mean(r['unique_sentences_at_8'] for r in source_rows),
                'sentence_dedup_hit8': mean(r['after_sentence_deduplication']['hit_at_8'] for r in source_rows)}
        aggregated.append(item)
    parser_summary = {'successful': sum(r['status'] == 'ok' for r in parsed.values()),
        'failed': sum(r['status'] != 'ok' for r in parsed.values()),
        'no_explicit_unknown': sum('no_explicit_unknown' in q['flags'] for q in questions),
        'whole_question_as_node': sum('whole_question_as_node' in q['flags'] for q in questions),
        'more_than_two_query_relations': sum('more_than_two_query_relations' in q['flags'] for q in questions),
        'mean_wall_seconds': mean(r['seconds'] for r in parsed.values()),
        'note': 'Structural diagnostics, not expert semantic parser accuracy; wall time includes local queueing.'}
    outcome_flags = Counter(flag for q in questions for flag in q['flags'])
    report = {'dataset': audit.read(audit.DATA / 'manifest.json'), 'evaluation': manifest,
              'summary': summaries, 'aggregated_seeds': aggregated, 'comparisons': comparisons,
              'parser': parser_summary, 'diagnostic_counts': dict(outcome_flags), 'questions': questions,
              'limitations': [
                  '50 newly written source-derived diagnostic questions, not an expert-reviewed independent QA benchmark.',
                  '8 held-out source documents from 4 corpus sections; all target fragments exist in the unchanged index.',
                  'Question language RU; 20 EN source fragments are a cross-language subset.',
                  'The metric finds a known source fragment, accepting alternative Statement carriers of that sentence.',
                  'Unknown other retrieved passages are not false positives. Exact source miss does not prove absence of other relevant evidence.',
                  'Manual query graphs are a separately authored diagnostic reference; not a guaranteed scientific oracle.',
                  'R50-031 inherits ambiguous isotherm/temperature phrasing from the source. It remains in all primary denominators.',
                  'No reranker, answer generation, judge, retraining or threshold selection on these results.',
                  'Original clone encoder uses the same new Qwen graphs and dictionary protocol, not its former free query rewrite.',
                  'Sentence deduplication is an offline diagnostic, not a deployed change.']}
    audit.save(audit.RUN / 'report.json', report)
    audit.save(audit.RUN / 'per_question.json', questions)
    print(json.dumps({'parser': parser_summary, 'diagnostic_counts': dict(outcome_flags), 'comparisons': comparisons}, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    build()
