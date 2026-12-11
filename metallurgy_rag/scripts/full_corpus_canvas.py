"""Render completed experiment as one self-contained Codex Canvas source."""
from __future__ import annotations

import json
from pathlib import Path

from full_corpus_search import RUN
from full_corpus_dataset import DATA

TEMPLATE = '''import {useState,useHostTheme,H1,H2,H3,Text,Table,Row,Grid,Stat,Select,Callout,BarChart} from "cursor/canvas";
const D:any=__DATA__;
const names:Record<string,string>={small_frozen:"Прежний малый индекс · те же GAT",frozen:"Полный индекс · прежние GAT",expanded:"Полный индекс · дообученные GAT",e5_hints:"E5 + словарные подсказки",e5_raw:"E5 · исходный вопрос",live_graph_core:"Прежний graph_core · Neo4j",old_graph_core:"graph_core · локальная привязка"};
const groupNames:Record<string,string>={native50_new_test_ru:"Новые 50 · русские вопросы и источники",native50_REL_bound:"Новые 15 · источник доступен через REL",native50_frame_only:"Новые 35 · источник только в локальных фреймах",regression50:"Прежние 50 · русские вопросы",regression50_ru:"Прежние 30 · русские источники",regression50_en:"Прежние 20 · английские источники",synthetic_test:"50 синтетических · русский test",synthetic_validation:"29 синтетических · validation"};
const order=["small_frozen","frozen","expanded","e5_hints","e5_raw","live_graph_core"];
const fmt=(x:number)=>Number(x.toFixed(1)).toLocaleString("ru-RU");
const range=(x:any)=>x.min===x.max?fmt(x.mean):`${fmt(x.mean)} [${fmt(x.min)}–${fmt(x.max)}]`;
function Overview(){const [group,setGroup]=useState("native50_new_test_ru");
 const rows=D.seed_spread.filter((r:any)=>r.group===group&&r.mode==="auto");
 const methods=order.filter(m=>rows.some((r:any)=>r.method===m));
 const rs=methods.map(m=>rows.find((r:any)=>r.method===m));
 return <><H2>Известный исходный фрагмент в top-8</H2><Select value={group} onChange={setGroup} options={Object.entries(groupNames).map(([value,label])=>({value,label}))}/>
 <Text size="small">Ось Y — метод поиска. Ось X — доля задач, где найден известный фрагмент, %. Каждая GNN показана средним по seed0/1/2; E5 и graph_core — один контрольный запуск. Широкий пул: полный RRF-союз двух списков по128, у E5 — один список256.</Text>
 <BarChart categories={methods.map(m=>names[m])} series={[{name:"Top-8 · среднее по запускам",data:rs.map((r:any)=>100*r.hit8.mean/r.n),tone:"neutral"},{name:"Широкий пул · среднее по запускам",data:rs.map((r:any)=>100*r.hit_pool.mean/r.n),tone:"info"}]} horizontal yMin={0} yMax={100} valueSuffix="%" showValues height={450}/>
 <Text tone="tertiary" size="small">Источник: завершённые трассы full_corpus_20261201_v1 · 1 декабря 2026. Поиск без reranker, генератора ответов и LLM Judge.</Text>
 <Table headers={["Метод","N","Источник в коллекции","Попадания top-8","Попадания в пуле","Средний размер пула"]} rows={rs.map((r:any)=>[names[r.method],r.n,range(r.source_covered),range(r.hit8),range(r.hit_pool),range(r.mean_returned)])}/>
 <Text size="small">Скобки — минимум и максимум по трём seed, это не доверительный интервал. «Источник в коллекции» для graph_core не означает доступность через REL: в новых 50 только 15 исходных фрагментов имеют привязанный Statement на глобальном ребре. Неизвестная релевантность других найденных фрагментов не считается ошибкой.</Text>
 <H3>Что показало сравнение</H3>
 <Text>На новых50 русских задачах дообучение сохранило40 попаданий top-8 и46 в широком пуле во всех трёх запусках. E5 без расширения вопроса получил42 и47 соответственно. Преимущество этой GNN над простым E5 на данном наборе не подтвердилось.</Text>
 <Text>На прежних50 вопросах малый индекс давал37 попаданий top-8. Полная коллекция стала сложнее: прежние веса дали28–30, новые —30. Расширение покрытия и точность ранжирования не растут автоматически вместе.</Text>
 <H3>Межъязыковый поиск остаётся слабым местом</H3>
 <Text>Русские вопросы к20 английским источникам: дообученная GNN нашла3 в top-8. В диагностике E5 те же русские вопросы дали0/20, их ранее подготовленные английские переводы —{D.language_probe.hits.hit_at_8}/20. Это проверка причины языкового разрыва на тех же задачах, не независимый тест и не готовый производственный переводчик.</Text>
 <Text>В дообучении было252 пары «английский вопрос → английский источник» и162 пары «русский → русский». Пары «русский вопрос → английский источник» не добавлялись. Включение английских документов само по себе не даёт такого обучающего сигнала.</Text>
 <H3>Два канала стали разнообразнее, но известные источники не прибавились</H3>
 <Text>Для seed0 средний размер союза вырос с{fmt(D.residual_probe.heads.frozen.mean_union)} до{fmt(D.residual_probe.heads.expanded.mean_union)} Statement. Перекрытие каждого списка снизилось с{fmt(100*D.residual_probe.heads.frozen.mean_fraction_shared_per_head)}% до{fmt(100*D.residual_probe.heads.expanded.mean_fraction_shared_per_head)}%. Известных источников в пуле осталось46/50. Релевантность остальных добавленных фрагментов полностью не размечена.</Text>
 <Text size="small">На2048 равномерно выбранных подграфах74–84% энергии обучаемой поправки новых GAT приходится на общий компонент. Это наблюдение о геометрии, а не выполненная причинная абляция передачи сообщений.</Text>
 </>}
function Training(){return <><H2>Полный индекс и расширенное обучение — разные изменения</H2>
 <Grid columns="repeat(auto-fit,minmax(210px,1fr))" gap={24}>
 <Stat value="289 / 290" label="документов с Statement / вся метаинформация"/>
 <Stat value={D.corpus.counts.singletons.toLocaleString("ru-RU")} label="Statement в поиске, без лимита600"/>
 <Stat value={(D.corpus.counts.singletons+D.corpus.counts.pairs).toLocaleString("ru-RU")} label="локальных подграфов в новом индексе"/>
 <Stat value={String(D.training.train_inputs_used)} label="обучающих формулировок после проверки parser"/>
 </Grid>
 <H3>Что получает сеть</H3><Text>Вопрос → прежний словарь синонимов → Qwen-граф вопроса → две независимые GAT → два списка по128 → весь RRF-союз. Qwen переводит текст; GAT сравнивает графы. Вопрос, правильный ответ и адрес нужного Statement не подмешиваются друг в друга.</Text>
 <Text>В индекс вошли все Statement и {D.corpus.counts.pairs.toLocaleString("ru-RU")} связанные пары из одного предложения. Пару связывает только известная сущность. Отсутствующие слоты остаются разными неизвестными вершинами. У {D.corpus.counts.partial_frame.toLocaleString("ru-RU")} записей один или оба слота не восстановлены; исходный Sentence сохраняется. Эти дефекты не исправляются догадками.</Text>
 <Text size="small">У {D.corpus.sentence_coverage.sentences_without_statement.toLocaleString("ru-RU")} из333244 предложений нет извлечённого Statement. Они не превращаются в выдуманные отношения; полный индекс Statement не равен индексу всех исходных текстовых предложений.</Text>
 <H3>Что именно дообучали</H3><Text>Две небольшие PairEncoder GAT одинаковой архитектуры, с отдельными весами: в одной pooling по сущностям, в другой по отношениям. Два слоя, четыре attention-головы, скрытая размерность64. К замороженному E5-вектору добавляется ограниченная обучаемая поправка.</Text>
 <Text>Новые вопросы получены из нашего графа: объект источника скрыт, формулировки перефразированы. Из train исключены исходные предложения и тройки, совпадающие с отложенными документами. Обучение использует {D.training.train_origin_groups} задач из {D.training.train_families} семейств. Это слабые синтетические соответствия; градиенты не вычислялись по всем554919 Statement.</Text>
 <Text>Дообучение начато с прежних весов seed0/1/2, AdamW, lr0.001, batch8,12 эпох. Последняя эпоха выбрана заранее, без подбора по test. Loss сближает известную пару «вопрос–источник» и ограничивает поправку к E5. Неразмеченные кандидаты не превращаются в отрицательные. E5 и Qwen остаются замороженными.</Text>
 <Table headers={["Seed","Эпохи","Исходных задач","Формулировок","Семейств"]} rows={[0,1,2].map(seed=>[seed,12,D.training.train_origin_groups,D.training.train_inputs_used,D.training.train_families])}/>
 <Text size="small">Контроль E5 использует те же подграфы и тот же словарь. Разность GAT/E5 сама по себе не доказывает, что помогает именно передача сообщений: общей E5-базы и обучаемой поправки в этой постановке тоже достаточно для изменения ранжирования.</Text>
 </>}
function Questions(){const t=useHostTheme();const [method,setMethod]=useState("expanded");const [id,setId]=useState(D.examples[0].id);const q=D.examples.find((x:any)=>x.id===id)||D.examples[0];const r=q.methods[method];const gold=D.gold[q.id];
 return <><H2>Разбор всех 50 новых русских задач</H2><Row wrap gap={12}>
 <Select value={method} onChange={setMethod} options={["small_frozen","frozen","expanded","e5_raw","e5_hints","live_graph_core"].map(value=>({value,label:names[value]}))}/>
 <Select value={q.id} onChange={setId} options={D.examples.map((x:any)=>({value:x.id,label:x.id+" · "+x.question}))} style={{maxWidth:"100%"}}/>
 </Row><H3>{q.question}</H3>
 <Row wrap gap={24}><Stat value={r.hit_at_8?"Найден":"Промах"} label="известный фрагмент в top-8"/><Stat value={r.first_source_rank??"Вне пула"} label="первый ранг известного источника"/><Stat value={r.returned_count} label="Statement в фактическом пуле"/></Row>
 <Text size="small">{r.parser_error?"Parser вернул ошибку, скрытого fallback нет.":method==="e5_raw"?"Прямое E5-сопоставление исходного текста вопроса.":method==="e5_hints"?"E5-сопоставление вопроса со словарными подсказками.":method==="live_graph_core"?"Прежний поиск по Alias/fulltext и REL.":"Автоматический граф вопроса Qwen."} Исходный фрагмент {r.source_in_index?"есть":"отсутствует"} в коллекции.{method==="live_graph_core"&&` Привязка исходного фрагмента к REL: ${D.rel[q.id]?"есть":"отсутствует"}.`}</Text>
 <Grid columns="repeat(auto-fit,minmax(330px,1fr))" gap={28} align="start"><section><H3>Проверяемый исходный фрагмент</H3><blockquote style={{margin:0,paddingLeft:14,borderLeft:`2px solid ${t.stroke.secondary}`,fontSize:13,lineHeight:1.7}}>{gold.sentence}</blockquote><Text tone="tertiary" size="small">{gold.doc_id} · стр. {gold.page}</Text><Text size="small">Эталон существующего QA-набора, не сгенерированный здесь ответ: {gold.reference_answer}</Text>{D.source_review.source_scope_caveats[q.id]&&<Text size="small">Оговорка о полноте исходного фрагмента: {D.source_review.source_scope_caveats[q.id]}</Text>}</section>
 {r.top_evidence.length>0&&<section><H3>Первые найденные Statement</H3>{r.top_evidence.map((e:any,i:number)=><div key={e.uid} style={{padding:"10px 0",borderBottom:`1px solid ${t.stroke.tertiary}`}}><Text weight="semibold" size="small">{i+1}. {e.target?"Известный исходный фрагмент":"Другой фрагмент; полная релевантность не размечена"}</Text><Text size="small">{e.sentence}</Text><Text tone="tertiary" size="small">{e.doc_id} · стр. {e.page} · {e.uid}</Text></div>)}</section>}</Grid>
 <H3>Сравнение на выбранном вопросе</H3><Table headers={["Метод","Источник в коллекции","Top-8","В пуле","Ранг"]} rows={Object.entries(q.methods).map(([m,v]:[string,any])=>[names[m],m==="live_graph_core"&&!D.rel[q.id]?"есть в базе; нет REL":v.source_in_index?"да":"нет",v.hit_at_8?"да":"нет",v.hit_at_256?"да":"нет",v.first_source_rank??"вне пула"])}/>
 </>}
function Limits(){return <><H2>Что означают эти числа</H2>
 <Text>50 новых вопросов относятся к47 исходным предложениям и12 новым отложенным документам. Это существующий QA1000 с модельной, а не экспертной проверкой. Выбор теста требует точной привязки цитаты к Sentence: отсутствующие в графе источники и полнота релевантности здесь не измеряются.</Text>
 <Text>У семи задач есть оговорки к исходному фрагменту: он может покрывать часть ответа, содержать обрезанный текст или ссылку на предыдущее предложение. Все50 сохранены в знаменателе. Найденный Sentence означает попадание в известный источник, а не доказанную достаточность научного ответа.</Text>
 <Text>У35 новых фрагментов нет carrier на глобальном REL. Поэтому выигрыш над старым обходом на этих задачах может объясняться доступностью локального Statement, а не лучшим нейросетевым ранжированием. На прежних50 регрессионных вопросах все источники доступны через REL.</Text>
 <Text>RAG-ответы, reranker и LLM Judge в этом эксперименте не запускались. Неизвестные по разметке фрагменты продолжают участвовать в поиске. Полный индекс строится независимо от gold.</Text>
 </>}
export default function Results(){const t=useHostTheme();const [tab,setTab]=useState("results");const a=D.seed_spread.find((r:any)=>r.group==="native50_new_test_ru"&&r.mode==="auto"&&r.method==="frozen");const b=D.seed_spread.find((r:any)=>r.group==="native50_new_test_ru"&&r.mode==="auto"&&r.method==="expanded");
 return <div style={{maxWidth:1400,padding:28,color:t.text.primary,lineHeight:1.6}}><H1>Полный корпус · две GNN · проверка поиска</H1>
 <Text tone="secondary">Завершённый эксперимент · 1 декабря2026 · отдельно размер коллекции и влияние дообучения.</Text>
 <Callout tone="info" title="Новые 50 русских задач">Прежние веса на полном индексе: {range(a.hit8)}/50 в top-8. После расширенного обучения: {range(b.hit8)}/50. Это поиск известного исходного фрагмента; качество RAG-ответов здесь не измерялось.</Callout>
 <Row gap={12} wrap><Select value={tab} onChange={setTab} options={[{value:"results",label:"Результаты и контроли"},{value:"training",label:"Индекс и обучение"},{value:"questions",label:"Разобрать 50 вопросов"},{value:"limits",label:"Покрытие и ограничения"}]}/></Row>
 {tab==="results"&&<Overview/>}{tab==="training"&&<Training/>}{tab==="questions"&&<Questions/>}{tab==="limits"&&<Limits/>}
 <Text tone="tertiary" size="small">Источник: reports/graph_search/full_corpus_20261201_v1/report.json; полные трассы, manifest, веса и контрольные суммы сохранены локально. Стандартный backend выбирается отдельно; этот индекс подключается явным index_manifest.</Text>
 </div>}
'''


def run():
    report=json.loads((RUN/'report.json').read_text())
    assert report['status']=='complete'
    data={k:report[k] for k in ('corpus','training','seed_spread','examples','source_review','language_probe','residual_probe')}
    data['source_review']['source_scope_caveats']={
        'N50-MET-RU-0583':'Вопрос о двух учреждениях; найденное исходное предложение упоминает одно.',
        'N50-MET-RU-0926':'В предложении есть общее изменение формы; точные температуры и формы требуют соседнего контекста.',
        'N50-MET-RU-0746':'Предложение подтверждает фазу потерь кобальта, но не запрошенный процент извлечения.',
        'N50-MET-RU-0895':'Предложение описывает санитарные и экологические преимущества; в эталоне есть дополнительные детали.',
        'N50-MET-RU-0048':'Извлечённое предложение обрезано после описания лабораторной стадии.',
        'N50-MET-RU-0732':'Предложение ссылается на ранее упомянутый поток; нужен соседний контекст.',
        'N50-MET-RU-0509':'Предложение ссылается на ранее упомянутую машину; нужен соседний контекст.'}
    for q in data['examples']:
        for r in q['methods'].values():r['top_evidence']=r['top_evidence'][:3]
    data['gold']={r['id']:r for r in map(json.loads,(DATA/'native50/gold.jsonl').open())}
    data['rel']={r['id']:r['can_be_reached_through_existing_REL'] for r in report['source_access_coverage']['native50']['rows']}
    output=Path('/private/tmp/GNN-full-corpus-results.canvas.tsx')
    output.write_text(TEMPLATE.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))))
    print(output)


if __name__=='__main__':run()
