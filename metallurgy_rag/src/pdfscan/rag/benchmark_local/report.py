"""Build an inspectable offline report from completed cases, without model calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import html
import json
from pathlib import Path

import numpy as np

from .protocol import atomic_json, load_cases
from .numeric_audit import calculation_audit
from .diagnostics import CALCULATIONS
from .formula_audit import formula_tokens


def interval(rows, mode, baseline=None):
    groups = defaultdict(lambda: [0., 0])
    for row in rows:
        value = row['results'].get(mode, {}).get('grade', {}).get('correctness', 0)
        if baseline:
            value -= row['results'].get(baseline, {}).get('grade', {}).get('correctness', 0)
        group = groups[row['case']['group_id']]
        group[0] += value; group[1] += 1
    if len(groups) < 2:
        return None
    values = np.array(list(groups.values()))
    indices = np.random.default_rng(2026).integers(0, len(values), (2000, len(values)))
    sampled = values[indices].sum(axis=1)
    return np.quantile(sampled[:,0]/sampled[:,1], [.025, .975]).tolist()


def collect(out):
    out = Path(out)
    rows = [json.loads(p.read_text()) for p in sorted((out/'cases').glob('*.json'))]
    # Recheck arithmetic with value-unit binding, retaining original raw diagnostics.
    for row in rows:
        row['case']['tags']['chemical_formula']=bool(formula_tokens(row['case']['question']+' '+row['case']['reference_answer']))
        trace=None
        if any('error' in r for r in row['results'].values()):
            trace_path=out/'retrieval'/(row['question_key']+'.json')
            if trace_path.exists():trace=json.loads(trace_path.read_text())
        for mode, result in row['results'].items():
            if mode=='detector_calibration':continue
            if 'error' in result and trace and mode in trace['modes'] and row['case'].get('doc_id'):
                data=trace['modes'][mode];doc=row['case']['doc_id']
                result['source_document_hit_at_8']=any(e.get('document_id')==doc for e in data.get('evidence',[]))
                result['source_document_hit_before_reranker']=doc in data.get('candidate_documents',[])
            audit=calculation_audit(row['case'],result.get('answer',{}).get('text',''))
            if audit is not None:
                result.setdefault('mechanical',{})['calculation_verified']=audit['verified']
                result['calculation_audit']=audit
            if 'grade' not in result:continue
            required=formula_tokens(row['case']['reference_answer'])
            result['grade']['formula_reference_coverage']=len(required & formula_tokens(result.get('answer',{}).get('text','')))/len(required) if required else None
    manifest=out/'cases_manifest.json'
    expected = json.loads(manifest.read_text()) if manifest.exists() else load_cases('.')
    runtime_path = out/'runtime_manifest.json'
    runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
    selected_main={r['id'] for r in expected if r['dataset']=='main_ru'}
    full_covered = {r['id'] for r in runtime.get('gnn_source_document_coverage', []) if r['gnn_doc_in_index']}
    covered=full_covered & selected_main
    train = {r['id'] for r in runtime.get('gnn_source_document_coverage', []) if r['gnn_doc_split']=='train'} & selected_main
    aggregates = []
    for dataset in ('pilot_ru','calculation_ru','main_ru'):
        selected = [r for r in rows if r['case']['dataset']==dataset]
        modes = sorted({m for r in selected for m in r['results'] if m!='detector_calibration'})
        if not selected:
            continue
        subsets = {'all': selected,
            **{tag: [r for r in selected if r['case']['tags'].get(tag)] for tag in ('chemical_formula','number_unit','calculation_candidate')},
            **{task: [r for r in selected if r['case']['task_type']==task] for task in ('answerable','unanswerable','false_premise')}}
        if dataset=='pilot_ru':
            # The five original candidate-answer labels are not five generation tasks.
            canonical={}
            for row in selected:
                canonical.setdefault((row['case']['group_id'],row['question_key']),row)
            subsets={'qa_pairs_24':list(canonical.values()),**subsets}
        if dataset=='main_ru':
            subsets.update({'gnn_doc_covered': [r for r in selected if r['case']['id'] in covered],
                            'gnn_train_doc': [r for r in selected if r['case']['id'] in train],
                            'gnn_not_train_doc': [r for r in selected if r['case']['id'] not in train],
                            'gnn_covered_not_train_doc':[r for r in selected if r['case']['id'] in covered and r['case']['id'] not in train],
                            'calculation_source_checked':[r for r in selected if r['case']['id'] in CALCULATIONS]})
        for subset, sub in subsets.items():
            if not sub: continue
            for mode in modes:
                items = [r['results'].get(mode, {}) for r in sub]
                valid = [r for r in items if 'grade' in r]
                n, nv = len(items), len(valid)
                mechanical = [r.get('mechanical',{}) for r in items]
                numeric = [r['reference_quantity_coverage'] for r in mechanical if r.get('reference_quantity_coverage') is not None]
                formula = [r['grade']['formula_reference_coverage'] for r in valid if r['grade'].get('formula_reference_coverage') is not None]
                calc = [r['calculation_verified'] for r in mechanical if r.get('calculation_verified') is not None]
                aggregates.append({'dataset':dataset,'subset':subset,'mode':mode,'n':n,'graded':nv,
                    'groups':len({r['case']['group_id'] for r in sub}),'errors':n-nv,
                    'correctness':sum(r['grade']['correctness'] for r in valid)/n,
                    'fully_correct':sum(r['grade']['correctness']==1 for r in valid)/n,
                    'correctness_group_bootstrap_95ci':interval(sub,mode),
                    'difference_vs_VBG_group_bootstrap_95ci':interval(sub,mode,'VBG') if mode!='VBG' and 'VBG' in modes else None,
                    'difference_vs_VBG256_group_bootstrap_95ci':interval(sub,mode,'VBG256') if mode!='VBG256' and 'VBG256' in modes else None,
                    'hallucination_rate_among_graded':sum(r['grade']['hallucination'] for r in valid)/nv if nv else None,
                    'refusal_rate_among_graded':sum(r['grade']['refusal'] for r in valid)/nv if nv else None,
                    'document_hit_at_8':sum(r.get('source_document_hit_at_8',False) for r in items)/n if mode!='oracle' and dataset!='pilot_ru' else None,
                    'document_hit_before_reranker':sum(r.get('source_document_hit_before_reranker',False) for r in items)/n if mode!='oracle' and dataset!='pilot_ru' else None,
                    'formula_reference_coverage':sum(formula)/len(formula) if formula else None,
                    'reference_quantity_coverage':sum(numeric)/len(numeric) if numeric else None,
                    'calculation_verified':sum(calc)/len(calc) if calc else None, 'calculation_n':len(calc),
                    'backend_error_cases':sum(bool(r.get('backend_errors')) for r in items)})
    examples = []
    chosen = set()
    # Deterministic coverage of source groups, scientific slices, and arithmetic.
    for dataset in ('pilot_ru','calculation_ru','main_ru'):
        selected = [r for r in rows if r['case']['dataset']==dataset]
        for subset in ('all','chemical_formula','number_unit'):
            if dataset!='main_ru' and subset!='all':continue
            eligible = [r for r in selected if subset=='all' or r['case']['tags'].get(subset)]
            groups = set()
            for r in eligible:
                identity=(r['case']['group_id'],r['question_key']) if dataset=='pilot_ru' else r['case']['id'] if dataset=='calculation_ru' else r['case']['group_id']
                if identity in groups: continue
                groups.add(identity)
                if r['case']['id'] not in chosen:
                    chosen.add(r['case']['id']);examples.append({'id':r['case']['id'],'dataset':dataset,
                        'question':r['case']['question'],'reference':r['case']['reference_answer'],
                        'results':{m:{'answer':v.get('answer',{}).get('text',''),
                            'correctness':v.get('grade',{}).get('correctness'),
                            'hallucination':v.get('grade',{}).get('hallucination'),
                            'reason':v.get('grade',{}).get('reason'),'error':v.get('error')}
                            for m,v in r['results'].items() if m!='detector_calibration'}})
                if len(groups)>=(24 if dataset=='pilot_ru' else 12 if dataset=='calculation_ru' else 5):break
    config_path=out/'config.json'
    calibration_path=out/'judge_calibration.json'
    calibration=json.loads(calibration_path.read_text()) if calibration_path.exists() else None
    if calibration: calibration={k:v for k,v in calibration.items() if k!='rows'}
    report={'updated_at':datetime.now(timezone.utc).isoformat(),'completed_cases':len(rows),
        'expected_cases':len(expected),'counts':dict(Counter(r['case']['dataset'] for r in rows)),
        'expected_counts':dict(Counter(r['dataset'] for r in expected)),
        'complete':len(rows)==len(expected),'aggregates':aggregates,'examples':examples,
        'calibration':calibration,'config':json.loads(config_path.read_text()) if config_path.exists() else {},
        'coverage':{'qdrant_points':runtime.get('qdrant',{}).get('points'),
            'main_evaluation_questions':len(selected_main),
            'main_source_documents':runtime.get('main_source_documents'),
            'qdrant_covered_main_source_documents':sum(v>0 for v in runtime.get('qdrant',{}).get('main_source_document_counts',{}).values()),
            'gnn_doc_covered_questions':len(covered),'full_qa1000_gnn_doc_covered_questions':len(full_covered),
            'gnn_train_doc_questions':len(train)},
        'limitations':['Разметка QA1000 проверена моделями, но не экспертом-металлургом.',
            'Одна Qwen3:8B отвечает и оценивает в отдельных вызовах. Это не независимая экспертная оценка.',
            '60 карточек пилота: 12 исходных групп, 13 разных вопросов для поиска, 24 пары вопрос–контекст для oracle.',
            'qa_pairs_24 — основной срез генерации пилота: 24 пары вопрос–контекст без повторов старых вариантов ответа; поиск получает 13 разных вопросов.',
            'Слова supported/contradiction в ID относятся к прежнему проверочному ответу; новый ответ оценён заново.',
            'GNN индекс уже плоского и Neo4j. Срез покрытых вопросов не уравнивает содержимое корпусов.',
            'В основном наборе только 2 вручную подтверждённых расчётных задания; дополнение из 12 задач по 4 источникам показано отдельно.',
            'Совпадение документа не означает полноту evidence. Точные совпадения формул и величин — вспомогательные признаки.',
            'Химический срез размечен автоматически по формулам, молекулам и ионам в вопросе/эталоне; проверка написания формул не заменяет проверку химического смысла.',
            'Порог reranker 0,55; top-8; общий лимит контекста 10000 символов; без адаптивного coverage-цикла.',
            'Бюджет кандидатов: прежние методы 40, контрольные варианты с суффиксом 256 и GNN 256 (две головы по 128).',
            'Калибровка проверяет бинарную галлюцинацию. Различение unsupported и contradicted у Qwen ненадёжно.',
            'Unanswerable относится к исходному эталонному фрагменту; подтверждённый ответ из других найденных источников допустим.',
            '95% CI: 2000 bootstrap-повторов по группам источников, seed=2026; пилот слишком мал для сильных выводов.']}
    return report


def write_html(out, report):
    # No fetch, no external assets; full answers are in case files linked below.
    data=json.dumps(report,ensure_ascii=False).replace('<','\\u003c')
    body='''<!doctype html><meta charset="utf-8"><title>Локальный русский RAG-бенчмарк</title>
<style>body{font:15px system-ui;max-width:1400px;margin:40px auto;padding:0 24px;color:#242424}h1{font-size:26px}h2{font-size:20px;margin-top:32px}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{text-align:left;padding:10px;border-bottom:1px solid #ddd}select{padding:8px;margin:4px}small{color:#666}pre{white-space:pre-wrap;font:14px system-ui}details{margin:14px 0}a{color:#15568b}</style>
<h1>Русский RAG: локальная Qwen3:8B</h1><p id="status"></p><small>V — векторы E5; B — BM25; G — прежний graph_core; N — две GAT; oracle — исходный эталонный контекст. Суффикс 256 — контроль с 256 кандидатами; у N всегда 256, у остальных без суффикса 40.</small>
<p><select id="dataset"></select><select id="subset"></select></p><div id="metrics"></div>
<h2>Проверка оценщика и покрытие</h2><pre id="audit"></pre><h2>Примеры ответов</h2><div id="examples"></div><h2>Ограничения</h2><ul id="limits"></ul>
<script>const d=REPORT; const esc=x=>String(x??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pct=x=>x==null?'—':(x*100).toFixed(1)+'%';
const ds=document.querySelector('#dataset'),ss=document.querySelector('#subset');const labels={pilot_ru:'Малый пилот',main_ru:'Основной русский QA1000',calculation_ru:'Отдельные 12 расчётных задач'};
[...new Set(d.aggregates.map(x=>x.dataset))].forEach(x=>ds.add(new Option(labels[x],x)));
function options(){ss.innerHTML='';[...new Set(d.aggregates.filter(x=>x.dataset===ds.value).map(x=>x.subset))].forEach(x=>ss.add(new Option(x,x)));render();}
function render(){const a=d.aggregates.filter(x=>x.dataset===ds.value&&x.subset===ss.value);document.querySelector('#metrics').innerHTML='<table><tr>'+['Метод','N','Средний балл, % [95% CI]','Полностью верно','Галлюцинации / оценённые','Ошибки','Документ @8','Проверенный расчёт'].map(x=>'<th>'+x+'</th>').join('')+'</tr>'+a.map(x=>'<tr>'+[x.mode,x.n,pct(x.correctness)+(x.correctness_group_bootstrap_95ci ? ' ['+x.correctness_group_bootstrap_95ci.map(pct).join('–')+']' : ''),pct(x.fully_correct),pct(x.hallucination_rate_among_graded),x.errors,pct(x.document_hit_at_8),x.calculation_n?pct(x.calculation_verified)+' (n='+x.calculation_n+')':'—'].map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</table>';document.querySelector('#examples').innerHTML=d.examples.filter(x=>x.dataset===ds.value).map(x=>'<details><summary>'+esc(x.id+' · '+x.question)+'</summary><p>Эталон: '+esc(x.reference)+'</p><a href="cases/'+encodeURIComponent(x.id)+'.json">Полная запись</a>'+Object.entries(x.results).map(([m,v])=>'<details><summary>'+esc(m)+' · балл '+esc(v.correctness)+' · галлюцинация '+esc(v.hallucination)+'</summary><pre>'+esc(v.answer||v.error)+'</pre><small>'+esc(v.reason)+'</small></details>').join('')+'</details>').join('');}
document.querySelector('#status').textContent=(d.complete?'Прогон завершён. ':'Промежуточный результат, прогон продолжается. ')+d.completed_cases+' / '+d.expected_cases+' карточек. Обновлено '+d.updated_at;
document.querySelector('#audit').textContent=JSON.stringify({calibration:d.calibration,coverage:d.coverage,completed:d.counts,expected:d.expected_counts},null,2);
document.querySelector('#limits').innerHTML=d.limitations.map(x=>'<li>'+esc(x)+'</li>').join('');ds.onchange=options;ss.onchange=render;options();</script>'''
    (Path(out)/'report.html').write_text(body.replace('REPORT',data),encoding='utf8')


def write_canvas(path, report):
    data=json.dumps(report,ensure_ascii=False).replace('<','\\u003c')
    source='''import { H1,H2,Text,Table,Row,Select,Callout,useState,useHostTheme } from "cursor/canvas";
const data=REPORT;
const names:Record<string,string>={pilot_ru:"Малый пилот",main_ru:"Основной русский QA1000",calculation_ru:"12 отдельных расчётных задач"};
const pct=(n:number|null|undefined)=>n==null?"—":(100*n).toFixed(1)+"%";
export default function Benchmark(){const theme=useHostTheme();const datasets=[...new Set(data.aggregates.map(r=>r.dataset))];const [dataset,setDataset]=useState(datasets.includes("main_ru")?"main_ru":datasets[0]);const [subset,setSubset]=useState(datasets.includes("main_ru")?"all":"qa_pairs_24");const available=[...new Set(data.aggregates.filter(r=>r.dataset===dataset).map(r=>r.subset))];const current=available.includes(subset)?subset:"all";const rows=data.aggregates.filter(r=>r.dataset===dataset&&r.subset===current);const examples=data.examples.filter(r=>r.dataset===dataset);return <div style={{padding:28,maxWidth:1400,color:theme.text.primary}}><H1>Русский RAG · Qwen3:8B локально</H1><Callout tone={data.complete?"info":"warning"} title={data.complete?"Прогон завершён":"Промежуточные результаты"}>{data.completed_cases} / {data.expected_cases} карточек. Обновлено {data.updated_at}. Доли на незавершённом наборе не являются итоговыми метриками.</Callout><Text>V — E5-векторы; B — BM25; G — прежний graph_core; N — две GAT; oracle — исходный эталонный контекст. Суффикс 256 — контроль с 256 кандидатами; у N всегда 256, у остальных без суффикса 40. Одинаковая Qwen отвечает и оценивает отдельными вызовами.</Text><Row><Select value={dataset} onChange={setDataset} options={datasets.map(x=>({value:x,label:names[x]}))}/><Select value={current} onChange={setSubset} options={available.map(x=>({value:x,label:x}))}/></Row><H2>Качество ответов и поиска</H2><Table headers={["Метод","N","Средний балл, % [95% CI]","Полностью верно","Галлюцинации / оценённые","Ошибки","Документ @8","Проверенный расчёт"]} rows={rows.map(r=>[r.mode,r.n,pct(r.correctness)+(r.correctness_group_bootstrap_95ci ? " ["+r.correctness_group_bootstrap_95ci.map(pct).join("–")+"]" : ""),pct(r.fully_correct),pct(r.hallucination_rate_among_graded),r.errors,pct(r.document_hit_at_8),r.calculation_n?pct(r.calculation_verified)+" (n="+r.calculation_n+")":"—"])}/><Text>Источник: локальные ответы и трассы, {data.updated_at}. Ошибки включены в знаменатель качества. Совпадение документа не означает достаточность evidence.</Text><H2>Покрытие и калибровка</H2><Text>Qdrant: {data.coverage.qdrant_points} фрагментов, покрыто {data.coverage.qdrant_covered_main_source_documents} / {data.coverage.main_source_documents} исходных документов QA1000. В GNN есть документы {data.coverage.gnn_doc_covered_questions} / 1000 вопросов. Это разные корпуса.</Text><Text>Оценщик проверен на 60 размеченных синтетических ответах: 24 истинных галлюцинации, 36 отрицательных примеров. Эта калибровка не доказывает качество оценки сложных ответов.</Text>{examples.length>0&&<><H2>Примеры ответов</H2>{examples.map(x=><details key={x.id} style={{padding:"10px 0",borderBottom:"1px solid "+theme.stroke.tertiary}}><summary>{x.id} · {x.question}</summary><Text>Эталон: {x.reference}</Text>{Object.entries(x.results).map(([m,v])=><details key={m}><summary>{m} · балл {String(v.correctness)} · галлюцинация {String(v.hallucination)}</summary><p style={{whiteSpace:"pre-wrap"}}>{v.answer||v.error}</p><Text>{v.reason}</Text></details>)}</details>)}</>}<H2>Границы выводов</H2><ul>{data.limitations.map(x=><li key={x}>{x}</li>)}</ul></div>}
'''
    Path(path).write_text(source.replace('REPORT',data),encoding='utf8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--canvas')
    args=p.parse_args();report=collect(args.out);atomic_json(Path(args.out)/'analysis.json',report);write_html(args.out,report)
    if args.canvas and report['aggregates']:write_canvas(args.canvas,report)
    print({k:report[k] for k in ('completed_cases','expected_cases','complete')})


if __name__=='__main__':main()
