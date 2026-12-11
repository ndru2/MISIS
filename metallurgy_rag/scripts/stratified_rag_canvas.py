"""Export the completed audit to a single offline Codex Canvas source."""
import argparse
import json
from pathlib import Path

from pdfscan.rag.benchmark_local.stratified import OUT

TEMPLATE = '''import {useState,useHostTheme,H1,H2,H3,Text,Table,Row,Grid,Stat,Select,Callout,BarChart} from "cursor/canvas";
const D:any=__DATA__;
const names:Record<string,string>={V:"Вектор",B:"BM25",VB:"Вектор + BM25",N:"GNN",VN:"Вектор + GNN",BN:"BM25 + GNN",VBN_RRF:"Гибрид · прежний RRF",VBN:"Гибрид · защита GNN",VBG:"Вектор + BM25 + graph_core",oracle:"Исходный QA-фрагмент"};
const cats:Record<string,string>={all:"Все 30 вопросов",chemical_formula:"Химические формулы · 10",number_unit:"Числа и единицы · 10",calculation:"Расчёты · 10",test:"Источники test · 25",validation:"Источники validation · 5"};
const quality:Record<string,string>={correct:"Верно",partial:"Частично",incorrect:"Неверно"};
const grounding:Record<string,string>={supported:"Подтверждён",unsupported:"Есть неподтверждённые факты",contradicted:"Есть противоречие",abstention:"Отказ"};
const modes=Object.keys(names);
function Overview(){const [subset,setSubset]=useState("all");const rows=D.summaries.filter((x:any)=>x.subset===subset);const n=rows[0].n;const reviewed=rows.every((r:any)=>r.reviewed===r.n);
 return <><H2>Качество ответа по типу вопроса</H2><Select value={subset} onChange={setSubset} options={Object.entries(cats).map(([value,label])=>({value,label}))}/>
 <Text size="small">Строгий зачёт: запрошенные поля верны, существенные факты подтверждены показанным контекстом, условия процессов не смешаны. Ось Y — режим RAG; ось X — число зачтённых ответов из {n}.</Text>
 <BarChart categories={rows.map((r:any)=>names[r.mode])} series={[{name:reviewed?"Строгая проверка Codex":"Строгая автоматическая оценка Qwen",data:rows.map((r:any)=>reviewed?r.strict_review:r.strict_qwen),tone:"info"},{name:"Автоматическая оценка Qwen",data:rows.map((r:any)=>r.strict_qwen),tone:"neutral"}]} horizontal yMin={0} yMax={n} showValues height={510}/>
 <Text size="small" tone="tertiary">Источник: сохранённые ответы и независимые от генератора проверки · 3 декабря 2026. По 10 вопросов в каждой предметной группе; это маленький диагностический срез.</Text>
 <Table headers={["Режим",reviewed?"Строгий зачёт Codex":"Строгий Qwen","Целевое поле Codex","Строгий Qwen","Нужный фрагмент в контексте","GNN потеряно до reranker","Значение + единица расчёта"]} rows={rows.map((r:any)=>[names[r.mode],`${reviewed?r.strict_review:r.strict_qwen}/${n}`,`${r.review_target_correct}/${n}`,`${r.strict_qwen}/${n}`,r.mode==="oracle"?"Исходный фрагмент":`${r.context_source}/${n}`,r.gnn_dropped==null?"—":r.gnn_dropped,subset==="calculation"?`${r.calculation_value_unit_verified}/${n}`:"—"])}/>
 <Text size="small">Механическая проверка результата связывает число с его единицей и знаком при заранее заданном допуске 0,02. Она может пропустить округление 5,41 вместо 5,42 и не заменяет проверку операции, условий и пояснений. Попадание известного фрагмента не доказывает достаточность всех подтверждений. Оценка Qwen хранится отдельно от разбора Codex.</Text>
 <H3>Прежний гибрид и защита GNN</H3><Table headers={["Этап","Прежний RRF","Защита GNN"]} rows={[ ["Потеряно кандидатов GNN",rows.find((r:any)=>r.mode==="VBN_RRF").gnn_dropped,rows.find((r:any)=>r.mode==="VBN").gnn_dropped], ["Известный фрагмент до reranker",`${rows.find((r:any)=>r.mode==="VBN_RRF").pool_source}/${n}`,`${rows.find((r:any)=>r.mode==="VBN").pool_source}/${n}`], ["Известный фрагмент в финальном контексте",`${rows.find((r:any)=>r.mode==="VBN_RRF").context_source}/${n}`,`${rows.find((r:any)=>r.mode==="VBN").context_source}/${n}`] ]}/>
 <Text>Общий бюджет остаётся 256. Новый отбор резервирует полное объединение двух GNN-списков, затем заполняет свободные места плоской выдачей. Общий BGE reranker, порог 0,55 и top-8 применяются после этой защиты; присутствие GNN в готовом ответе не гарантируется.</Text></>;
}
function Answer({q,mode}:{q:any,mode:string}){const t=useHostTheme();const r=q.results[mode];const v=q.review[mode];
 return <section><H3>{names[mode]}</H3><Text weight="semibold">{v?quality[v.quality]+" · "+grounding[v.grounding]:"Qwen: "+quality[r.grade.answer_quality]+" · "+grounding[r.grade.grounding]}</Text><div style={{whiteSpace:"pre-wrap",lineHeight:1.75,padding:"14px 0",borderBottom:`1px solid ${t.stroke.secondary}`}}>{r.answer?.text||r.error}</div>
 {v&&<Text size="small">Проверка Codex: {v.reason}</Text>}<Text size="small" tone="secondary">Qwen: {r.grade?.reason}</Text>
 {r.calculation_audit&&<Text size="small">Механическая проверка числа и единицы: {r.calculation_audit.verified?"пройдена":"не пройдена"}. Ожидается: {r.calculation_audit.expected_values.join("; ")} {r.calculation_audit.expected_unit}.</Text>}
 <details><summary>Фактический контекст генератора</summary><pre style={{whiteSpace:"pre-wrap",fontSize:12,lineHeight:1.6,maxHeight:600,overflow:"auto"}}>{mode==="oracle"?"[E1]\\n"+q.oracle_context:D.context_pool[q.contexts[mode]]}</pre></details></section>;
}
function Cases(){const [cat,setCat]=useState("all");const [id,setId]=useState(D.questions[0].id);const [left,setLeft]=useState("VB");const [right,setRight]=useState("VBN");const qs=D.questions.filter((q:any)=>cat==="all"||q.category===cat);const q=qs.find((r:any)=>r.id===id)||qs[0];
 return <><H2>Проверить каждый ответ</H2><Row wrap gap={12}><Select value={cat} onChange={setCat} options={Object.entries(cats).filter(([v])=>!["test","validation"].includes(v)).map(([value,label])=>({value,label}))}/><Select value={q.id} onChange={setId} options={qs.map((r:any)=>({value:r.id,label:r.id+" · "+r.question}))} style={{maxWidth:"100%"}}/></Row>
 <H3>{q.question}</H3><Text size="small" tone="secondary">Источник {q.source_id} · {q.source_split} · {q.doc_id}</Text><Text>Эталон: {q.reference}</Text><Row gap={12} wrap><Select value={left} onChange={setLeft} options={modes.map(value=>({value,label:names[value]}))}/><Select value={right} onChange={setRight} options={modes.map(value=>({value,label:names[value]}))}/></Row>
 <Grid columns="repeat(auto-fit,minmax(330px,1fr))" gap={28} align="start"><Answer q={q} mode={left}/><Answer q={q} mode={right}/></Grid>
 <details><summary>Исходный источник и граф вопроса</summary><Text size="small">{q.oracle_context}</Text><pre style={{whiteSpace:"pre-wrap",fontSize:12}}>{JSON.stringify(q.query_graph,null,2)}</pre></details></>;
}
function Protocol(){return <><H2>Что именно проверялось</H2><Text>30 разных русских вопросов без переводов; 28 исходных фрагментов, 17 документов. 20 вопросов взяты из существующего нативного QA-набора. 10 расчётов составлены по десяти разным отложенным фрагментам: операнды надо найти, затем выполнить вычисление. 25 вопросов используют test-документы, пять химических — прежний validation. Обучающих документов нет.</Text>
 <Text>Полный индекс: 582375 подграфов. Дообученный expanded-0, seed0, checkpoint SHA256 {D.config.checkpoint_sha256}. Вопрос → Qwen3:8b parser → граф запроса → E5 и две GAT → кандидаты → RRF/защита пула → BGE reranker → до восьми Evidence → Qwen-ответ. Генератор и автоматический Judge — Qwen3:8b, seed2026, temperature0. До 1600 символов на Evidence и10000 на весь контекст.</Text>
 <Text>VBG использует настоящий прежний graph_core на Neo4j в READ_ACCESS. Oracle получает исходный QA-фрагмент и показывает ошибки генератора даже при доступном исходном тексте. Это однопроходный локальный бенчмарк; адаптивный цикл веб-приложения отключён.</Text>
 <Text>При обрыве/пустом ответе действует единое ограниченное восстановление для всех режимов: генерация 256→512 токенов, оценка 320→640, один повтор. Было три повтора генерации. Ранние ошибки и точные payload сохранены отдельно.</Text><H3>Границы вывода</H3>{D.limitations.map((x:string,i:number)=><Text size="small" key={i}>{x}</Text>)}<Text>Пять вопросов относятся к validation и не являются новым независимым test. Проверка Codex не равнозначна научной экспертизе. Корпус содержит источники на обоих языках; сами тестовые вопросы и эталоны не переводились. Повторное обучение и подбор порогов по этому тесту не выполнялись.</Text>
 <Text>Поисковые и reranker-вычисления переиспользуются между режимами. Поэтому записанные затраты отражают фактически выполненную общую работу, а не изолированную задержку каждого режима. Отсутствие известной цитаты среди Statement отдельно отмечается; источник может существовать в тексте, не образовав графового фрейма.</Text></>;
}
export default function Report(){const t=useHostTheme();const [page,setPage]=useState("overview");return <div style={{padding:28,maxWidth:1450,color:t.text.primary,lineHeight:1.6}}><H1>RAG · 30 вопросов · полный индекс GNN</H1><Text tone="secondary">Завершённый локальный бенчмарк · 3 декабря 2026 · формулы, числа с единицами, вычисления</Text><Callout tone="info" title="Результат">{D.headline||"Все режимы проверены на одном наборе. Качество ответов и сохранение GNN-кандидатов показаны раздельно."}</Callout><Row gap={32} wrap><Stat value="30" label="разных вопросов"/><Stat value="10" label="режимов с oracle"/><Stat value="256" label="кандидатов на режим"/><Stat value="0" label="переведённых вопросов"/></Row><Select value={page} onChange={setPage} options={[{value:"overview",label:"Результаты"},{value:"cases",label:"Все вопросы и ответы"},{value:"protocol",label:"Протокол и ограничения"}]}/>{page==="overview"?<Overview/>:page==="cases"?<Cases/>:<Protocol/>}<Text size="small" tone="tertiary">Источник: reports/rag_stratified30_20261203_v1 · audit.json, cases/, retrieval/, calls.sqlite, review.json. Все данные этого отчёта встроены в файл.</Text></div>}
'''


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--canvas',type=Path,default=Path('/private/tmp/RAG-stratified30-results.canvas.tsx'))
    args=p.parse_args();data=json.loads((args.out/'audit.json').read_text())
    if data['completed']!=30 or any(len(q['results'])!=10 for q in data['questions']):
        raise ValueError('Refusing to export an incomplete benchmark')
    for q in data['questions']:
        for r in q['results'].values():
            if 'error' in r:raise ValueError('Resolve benchmark errors before export')
    # Keep every displayed scientific context, but share identical strings and
    # leave machine-only traces/call metadata in audit.json.
    contexts={};questions=[]
    for q in data['questions']:
        compact={k:q[k] for k in ('id','category','source_split','doc_id','source_id','question',
            'reference','oracle_context','query_graph','review')}
        compact['contexts']={mode:contexts.setdefault(text,len(contexts)) for mode,text in q['contexts'].items()}
        compact['results']={mode:dict(answer={'text':r['answer']['text']},
            grade={k:r['grade'][k] for k in ('reason','answer_quality','grounding')},
            calculation_audit=r['calculation_audit']) for mode,r in q['results'].items()}
        questions.append(compact)
    data={k:data[k] for k in ('headline','selection','config','summaries','limitations','runtime','coverage')}
    data.update(questions=questions,context_pool=list(contexts))
    args.canvas.write_text(TEMPLATE.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))))
    print(args.canvas)


if __name__=='__main__':main()
