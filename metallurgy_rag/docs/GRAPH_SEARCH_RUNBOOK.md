# Запуск прототипа GAT-поиска

**Актуальная задача с 6 ноября 2026:** вопрос → граф запроса → GNN-поиск подграфа реализована отдельно. [Новая архитектура и команды](SUBGRAPH_SEARCH.md), [результаты](SUBGRAPH_SEARCH_RESULTS.md). Далее описан прежний эксперимент обучения обхода; его интерфейсы и оценки не смешивать с новым поиском.

Реализован экспериментальный обход **по сохранённому снимку**. Сеть выбирает расширения и STOP; она не получает снимок целиком на вход. Экспорт снимка выполняется отдельно. Автоматический перевод свободного вопроса в query graph и живая пошаговая выдача из Neo4j пока не реализованы. Основной backend по умолчанию остаётся прежним.

## Окружение

Проверено на Python 3.14.7, PyTorch 2.13.0, arm64, CPU. GAT реализован на PyTorch, без PyG и без загрузки предобученных моделей. Признаки текста — фиксированный signed hashing на 64 компоненты: он воспроизводим, но не понимает синонимы, языковой перенос и металлургические закономерности.

Нужны установленные зависимости проекта и extra `graph-learning`. В имеющемся `venv` необходимые пакеты уже были. Для другого окружения сначала проверить совместимость выбранного PyTorch с Python/устройством; не менять окружение парсинга PDF без необходимости.

## Быстрая проверка

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pytest -q -p no:cacheprovider tests/test_learned_graph.py tests/test_retrieval.py tests/test_retrieval_modes.py tests/test_answering.py tests/test_web_api.py
```

Новые тесты проверяют видимость будущих Statement, воспроизводимость, направление, ветвление, лимиты, STOP, неизвестные метки, GAT attention/градиенты, независимость от ID, checkpoint и совместимость с Evidence.

## Обучение и независимый синтетический тест

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph benchmark --out reports/graph_search/my_benchmark --train-tasks 48 --val-tasks 18 --test-tasks 36 --epochs 24 --seeds 0 1 2
```

Директория `--out` должна быть новой. В синтетических задачах нужные цепочки и ветви известны по построению; отвлекающие предикаты не удовлетворяют запросу. Генератор не выдаёт такие метки для реальных задач. Train/validation/test имеют непересекающиеся графы и task ID, но общую небольшую синтетическую грамматику.

Для каждого метода используется одна среда с максимумом 8 выбранных расширений, 2000 прочитанных соседних рёбер, 300 Statement, 64 соседями на узел и 8 Statement на связь. В сравнении есть BFS, частотная эвристика, случайная политика, MLP без GNN и GAT. Порог STOP выбирается только по validation. Синтетический benchmark не проверяет работу с естественным языком, научную корректность или качество реального RAG.

В директории появятся `manifest.json`, `tasks.json`, `training_states.json`, `results.json`, checkpoint `gat-<seed>.pt` / `mlp-<seed>.pt` и per-question трассы. Поддиректория `implementation/` сохраняет исходники запуска; manifest содержит checksum исходников. Веса и отчёты исключены из Git.

## Диагностика на реальной базе

При работающем Neo4j:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph export-pilot --out data/graph_search/my_pilot_snapshot
```

Команда читает `.env`/окружение для `NEO4J_*`. Секреты не записываются в артефакты. Экспорт использует только вопрос и лексические seeds; gold из карточек применяется после выгрузки для расчёта покрытия. Лимиты экспорта: 2 слоя, 24 соседних REL на узел, максимум 32 раскрытых узла и 384 REL, 8 Statement на связь с порядком по UID. Это ограниченный экспериментальный снимок, не полный граф.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph pilot-eval --index data/graph_search/my_pilot_snapshot/index.json --checkpoints reports/graph_search/my_benchmark/gat-0.pt reports/graph_search/my_benchmark/gat-1.pt reports/graph_search/my_benchmark/gat-2.pt --out reports/graph_search/my_pilot_results --budget 8
```

Инференс после экспорта не требует Neo4j. Стоимость первоначального экспорта не входит в счётчики обхода по снимку; в manifest она отмечена отдельно. Реальные восемь задач имеют только предварительно принятые query graphs и известные подтверждения. Это диагностика переноса, а не независимый размеченный металлургический тест. Исходные карточки остаются `training_eligible=false`.

## Вызов из основного retrieval

Python API поддерживает явный выбор backend; API/UI этот выбор пока не предоставляют. Пример после подготовки снимка и checkpoint:

```python
from pdfscan.rag.retrieval import retrieve

# query_graph и seeds нужно взять из проверенного входного задания,
# например из index.json выгрузки. Gold-поля в config передавать нельзя.
profile, evidence = retrieve(
    question,
    methods=['graph'],
    graph_backend='learned',
    learned_graph_config={
        'checkpoint': 'reports/graph_search/my_benchmark/gat-0.pt',
        'snapshot': 'data/graph_search/my_pilot_snapshot/G001-graph.json',
        'query_graph': query_graph,
        'seeds': seeds,
        'budget': {'expansions': 8},
    },
)
```

Общий reranker остаётся включённым. Для проверки самой политики использовать `pilot-eval`, где reranker и LLM отсутствуют. Результат сохраняет `kg:<uid>`, страницу, документ, подграф и `execution_mode=offline_snapshot`. При ошибке checkpoint/снимка fallback не выполняется.

## Обучение по будущей предметной разметке

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph train --states datasets/graph_search/reviewed_train_states.json --out reports/graph_search/domain_policy.pt --epochs 24 --variant gat
```

Этот путь входных данных ещё нужно подготовить; файл в репозитории не существует. Команда принимает JSON-массив состояний с `observation`, `action_labels` (0/1/null), `stop_label` (0/1/null), `split=train`, `training_eligible=true`, `review_decision=accept` и provenance меток. `observation` должен иметь ровно поля, выдаваемые `Environment.observation()`. Не подавать вместо него файл восьми исходных карточек.

Неизвестные метки исключаются из BCE. При обучении предметной модели отдельно готовить validation rollout и выбирать порог STOP; команда `train` сохраняет значение 0.5 с предупреждением, что оно не калибровано. Готового автоматического процесса превращения непроверенного реального вопроса в научно корректные gold-переходы нет. Ниже доступен отдельный опыт с точными формальными запросами к нашему графу; его метки не заменяют предметную проверку.

## Открытый MatKG и парные EN/RU запросы

Скачать `SUBRELOBJ.csv` из [MatKG 1.3](https://zenodo.org/records/10022727) и сохранить как `data/graph_search/open_sources/MatKG_1_3_SUBRELOBJ.csv`. Лицензия данных CC BY 4.0; авторы Vineeth Venugopal и Elsa Olivetti. Проверенный размер 184088025 байт, MD5 `8e131f1daff1bb1f30d19710b21d1dcc`. Это отдельный источник, не выгрузка нашей Neo4j.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph open-benchmark --csv data/graph_search/open_sources/MatKG_1_3_SUBRELOBJ.csv --out reports/graph_search/my_matkg --train-roots 48 --val-roots 18 --test-roots 36 --epochs 24 --seeds 0 1 2
```

Команда строит металлургический срез из реальных статистических ассоциаций, непересекающиеся по рёбрам split и парные шаблонные query graphs. Формальные пути и допустимые альтернативы перечислены точно в пределах среза; это не экспертные научные метки и не готовый свободный русский QA-корпус. В EN-only английские состояния повторяются для равного числа обновлений с EN+RU. Для GAT и MLP текстовые предикаты доступны в признаках v2; старые checkpoint v1 с ними несовместимы и явно отклоняются.

Для отдельной проверки, насколько ошибки связаны с STOP, без переобучения:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph open-ablation --run reports/graph_search/my_matkg --out reports/graph_search/my_matkg_fixed_stop
```

В этом режиме сеть продолжает оценивать действия, но не завершает эпизод по своей голове STOP. Это абляция с фиксированным бюджетом, не результат полной политики. В отчёте показывать её рядом с исходным режимом. Генератор случайной политики сбрасывается для каждой языковой версии, чтобы шум RNG не выглядел языковым эффектом.

[Фактические результаты EN/RU](GRAPH_SEARCH_OPEN_DATA_RESULTS.md) включают оба режима, baseline без GNN, исходный граф и ограничения языкового эксперимента. Исходники, версии, группы корней, графы и все трассы находятся в директориях запусков; не перезаписывать существующий `--out`.

## Наш граф: обучение с нуля и перенос MatKG

Для новой read-only выгрузки запустить локальную Neo4j и выполнить:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph.own_data --out data/graph_search/my_own_documents --uri bolt://localhost:7690
```

Команда читает реквизиты из `.env`, группирует дубликаты документов, исключает семейство пилотной книги, фиксирует split 24/8/10 и берёт до 600 Statement на документ. Нужны уже загруженные данные и существующие REL. Базу не изменяет. Если сервис запускался только ради выгрузки, остановить его после завершения. Сохранённая выгрузка фактического запуска — `data/graph_search/own_documents_v1`.

После этого Neo4j не нужна:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph.own_benchmark --export data/graph_search/own_documents_v1 --pretrained reports/graph_search/matkg_bilingual_v1 --out reports/graph_search/my_own_benchmark --epochs 24
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph.own_analysis --run reports/graph_search/my_own_benchmark
```

В `--pretrained` нужны совместимые `bilingual-{0,1,2}.pt` (GAT) и `bilingual_mlp-{0,1,2}.pt` (MLP), создаваемые `open-benchmark`. Сравниваются замороженные веса, новые модели и реальные fine-tune с копированием весов и свежим optimizer. Порог STOP каждого checkpoint калибруется на локальной EN validation; дополнительные MatKG-обновления не входят в равный локальный бюджет. Сохраняются полная политика и отдельная абляция без STOP. Имеющиеся каталоги вывода не перезаписываются.

`own_analysis` создаёт `analysis.json` со средними, диапазонами seed и парными интервалами по документам. Не считать EN/RU и seed независимыми новыми вопросами.

Диагностика восьми вопросов, например для одного checkpoint:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph pilot-eval --index data/graph_search/pilot_snapshot_v1/index.json --checkpoints reports/graph_search/my_own_benchmark/matkg_to_own-gat-0.pt --out reports/graph_search/my_own_pilot_stop
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.learned_graph pilot-eval --index data/graph_search/pilot_snapshot_v1/index.json --checkpoints reports/graph_search/my_own_benchmark/matkg_to_own-gat-0.pt --out reports/graph_search/my_own_pilot_fixed --fixed-stop
```

`--checkpoints` принимает несколько путей; в фактической проверке использованы все 18 checkpoint. Локальные задачи — формальное исполнение REL-запроса внутри заранее известного документа и малого графа. Это не автоматически размеченные научные QA и не проверка поиска источника или перевода свободного вопроса. [Результаты и ограничения](GRAPH_SEARCH_OWN_DATA_RESULTS.md).

## Что делать дальше

1. Расширить доступ к соседям без потери редких полезных связей и сравнить способы выдачи на новой validation-выборке. Не увеличивать лимиты незаметно только для GAT.
2. Согласовать словарь отношений query graph и базы, проверить привязки и квалификаторы.
3. Разметить предметные действия и STOP на нескольких независимых документах; проверить полярность, числа и фреймы.
4. Обучить и проверить на отложенных источниках. Только после этого проверять автоматический перевод запроса и полный RAG.

Первый фактический результат описан в [отчёте](GRAPH_SEARCH_RESULTS.md). Детальная постановка и ограничения сохраняются в [плане](LEARNED_GRAPH_SEARCH.md), [контракте данных](GRAPH_SEARCH_DATA.md) и [протоколе](GRAPH_SEARCH_EXPERIMENTS.md).
