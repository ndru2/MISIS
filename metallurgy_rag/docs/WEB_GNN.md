# Две GNN в веб-приложении

API и Streamlit подключены к `query_subgraph`: вопрос → граф через Qwen →
два GAT encoder → полный индекс → общий отбор → BGE reranker → Evidence → ответ.
В интерфейсе по умолчанию выбраны `vector + bm25 + graph` и «Две GNN — поиск
подграфов». В этом режиме `fusion_policy='preserve_gnn'`: объединение двух
списков по 128 Statement сохраняется до reranker в общем бюджете 256.
Reranker, порог релевантности и итоговый top-k могут исключить любой результат.

«Прежний поиск Neo4j» явно выбирает `heuristic`. Backend основного Python
`retrieve()` по умолчанию остаётся `heuristic`; веб задаёт свой выбор отдельно.
Сами GNN, веса и правила научной достаточности этой интеграцией не меняются.

## Локальный API и UI

Настройки сервера (секреты по-прежнему только в `.env`):

```dotenv
RAG_GRAPH_BACKEND=query_subgraph
RAG_GNN_RUN_DIR=./reports/graph_search/full_corpus_20261201_v1
RAG_GNN_INDEX_MANIFEST=expanded-0-index.json
RAG_GRAPH_PARSER_URL=http://127.0.0.1:11434
RAG_GRAPH_PARSER_MODEL=qwen3:8b
```

Относительный `RAG_GNN_RUN_DIR` задаётся от рабочей директории API.
Без переменной используется путь этого проекта. Parser работает через Ollama
отдельно от генератора и Judge: выбор MetalGPT для ответа не меняет parser.
Если `RAG_GRAPH_PARSER_URL` не задан, используется `RAG_OLLAMA_URL`, затем
`http://127.0.0.1:11434`.

Запуск из корня проекта в двух терминалах:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m uvicorn pdfscan.web.api:app --host 127.0.0.1 --port 8000
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m streamlit run src/pdfscan/web/app.py
```

В каталоге индекса необходимы `corpus.sqlite`, `corpus.json`, `lexicon.json`,
`expanded-0-index.json`, `expanded-0.pt`, `expanded-0-node.npy` и
`expanded-0-edge.npy`. Это локальные артефакты, они не включены в Git.
Построение описано в [FULL_CORPUS_GNN.md](FULL_CORPUS_GNN.md).
Для замороженных текстовых признаков нужна локальная модель
`intfloat/multilingual-e5-base`; для общего reranker —
`BAAI/bge-reranker-v2-m3`. Ollama должна иметь `qwen3:8b`.

Индекс можно перенести в другую директорию или контейнер: runtime сначала
ищет файл весов рядом с manifest и проверяет его прежний SHA256. Абсолютный
путь из исторического manifest не требует такого же пути на новом сервере.
При переносе SQLite нужна согласованная копия базы, включая незавершённый WAL,
либо SQLite backup; копировать только открытый `.sqlite` недостаточно.
Каталог должен быть доступен для записи служебных SQLite WAL и кеша текстов
запросов. Поиск не перестраивает индекс и не обращается к Neo4j.

## Docker Compose

Compose передаёт `RAG_GRAPH_BACKEND`, имя manifest и настройки parser в API.
Каталог `${RAG_GNN_HOST_RUN_DIR}` (по умолчанию тот же каталог в `reports/`)
монтируется в `/app/gnn`, а `RAG_GNN_RUN_DIR` API устанавливается в `/app/gnn`.
В `.env` для Docker нужен доступный из контейнера адрес Ollama:

```dotenv
RAG_GNN_HOST_RUN_DIR=./reports/graph_search/full_corpus_20261201_v1
RAG_GRAPH_PARSER_URL=http://host.docker.internal:11434
```

E5 и reranker должны быть доступны в Hugging Face кеше контейнера (`hf_cache`).
Кеш моделей хоста автоматически в этот named volume не переносится.
Веса и индекс монтируются отдельно, не копируются в образ и не попадают в Git.
Существующий Compose также поднимает Neo4j для прежнего backend; GNN к нему
не обращается. Не запускайте восстановление или переиндексацию существующей
Neo4j ради GNN-интеграции.

## Контракт запроса и диагностика

```json
{
  "question": "Как углерод влияет на температуру плавления сплавов?",
  "methods": ["vector", "bm25", "graph"],
  "graph_backend": "query_subgraph",
  "evidence_k": 8
}
```

Без `graph_backend` API использует серверный `RAG_GRAPH_BACKEND`.
Без метода `graph` этот параметр передавать нельзя. Пути к весам и индексу
клиент не задаёт. Старый клиент без `methods` сохраняет `vector + bm25`.

`/health` показывает выбранный backend и `gnn_index_present` — наличие файла
manifest, а не гарантию его целостности или доступности всех зависимостей.
При поиске проверяются формат, SHA256 весов и векторов, отображение строк
на Statement. Отсутствие manifest даёт HTTP 503; ошибки индекса, parser или
поиска возвращаются явно. Перехода к `heuristic` при ошибке GNN нет.

Ответ содержит `profile.graph_settings.backend` и режим исполнения;
`profile.candidate_selection` показывает сохранённый GNN-пул. UI отображает
выбранный графовый поиск и число кандидатов, сохранённых до reranker.
Явный повтор «без источников» сохраняет backend исходного запроса,
даже если настройки боковой панели уже изменились.

Холодный запрос включает проверку большого индекса и загрузку моделей.
UI ожидает ответ до 600 секунд. Эта интеграция не обещает качества или
задержки сверх измеренных в [RAG-аудите](RAG_STRATIFIED30_RESULTS.md):
адаптивный Judge-цикл веба отличается от прежнего однопроходного benchmark.

## Проверка 11 декабря 2026

Полный набор из 319 тестов прошёл. В тестах HTTP-запрос проходит реальный
`answer_question` и `retrieve` с новым отбором при подменённых внешних моделях;
Streamlit AppTest проверяет выбор backend и сохранение выбора при явном повторе.
Также проверены перенос checkpoint между директориями, сохранение SHA256-проверки,
ошибки без подмены backend и синтаксис Compose.

Отдельно выполнен один запрос через FastAPI TestClient с настоящими локальными
Qwen3:8b, E5, двумя GAT, полным индексом, Qdrant и BGE. Внешние LLM не вызывались,
Judge был отключён. Вопрос: «Как углерод влияет на температуру плавления сплавов?».
HTTP 200; все 152 GNN-кандидата сохранены до reranker в пуле 256;
получены 8 Evidence и ответ в режиме `hybrid_unverified`.
Холодный вызов занял 106,61 секунды на локальной машине; это единичный замер.
Генератор не проставил ссылки `[E#]`, хотя Evidence возвращены API; научная
верность ответа и адаптивный Judge-цикл этим прогоном не подтверждены.

Ответ и техническая сводка сохранены локально в
`reports/web_gnn_integration_20261211_v1/` и исключены из Git.
Для проверки временно запускался существующий Qdrant, затем он возвращён
в остановленное состояние. Neo4j не запускалась и не менялась.
