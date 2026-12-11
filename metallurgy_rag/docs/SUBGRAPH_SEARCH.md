# Вопрос → граф запроса → обучаемый поиск подграфа

Постановка уточнена 6 ноября 2026 года. Код: `src/pdfscan/rag/subgraph_search/`. Прежний `learned_graph/` остаётся отдельным опытом обучения обхода; его результаты не относятся к новому поиску.

## Реализованная архитектура

1. **Вопрос → query graph.** Локальная Qwen3:8B через Ollama выделяет известные сущности, переменные ответа, направленные отношения и ограничения с областью действия. Выход проверяется строгим валидатором. Последняя версия использует JSON-schema constrained decoding. Нет ручной подстановки правильного графа или скрытого fallback.
2. **Независимый индекс.** Все одиночные REL и детерминированная выборка соединённых пар внутри документа. Индексатор не получает вопросы или gold. Лимиты: 24 инцидентных отношения по хеш-ключу, до 1000 пар на документ. Одиночные REL не усекаются. До восьми Statement на отношение сохранены вместе с UID, фреймами, страницами и Sentence.
3. **Графовый encoder.** Замороженная локальная multilingual E5 кодирует атрибуты. Два направленных GAT-слоя, четыре головы, hidden=64 кодируют структуру. Предикат — отдельный узел; subject→relation и relation→object имеют разные типы сообщений. Переменные отмечены явно. После pooling — отдельные проекции запроса и кандидата.
4. **Обучение соответствия.** Multi-positive contrastive loss сопоставляет query graph с подходящими подграфами. Метки точно определены исполнением формального запроса, включая альтернативы; используются трудные отрицательные примеры с теми же сущностями. Это supervision закрытой формальной задачи, не отрицательная научная разметка произвольного вопроса.
5. **Поиск.** Представление графа запроса сравнивается со всем индексом. Правильный документ не передаётся. Возвращаются ранжированные подграфы и исходные Statement. Это GNN retrieval, без действий/STOP и без предварительного отбора старой эвристикой.

Векторы здесь представляют графы с отношениями, а не только исходный текст. Польза структуры проверяется текстовым baseline и той же сетью с удалённой инцидентностью. Само наличие GAT не гарантирует улучшения.

Контекст подхода: [Neural Subgraph Matching](https://arxiv.org/abs/2007.03092), [GAT](https://arxiv.org/abs/1710.10903). Это собственный небольшой dual-encoder прототип, не воспроизведение NeuroMatch и не универсальный решатель изоморфизма. JSON schema используется по [документации Ollama](https://docs.ollama.com/capabilities/structured-outputs).

## Ограничения

- Индекс поддерживает подграфы из одного или двух REL. Усечение пар может ограничивать полноту, даже когда отдельные связи присутствуют.
- Encoder получает метки Term/REL, но не полную смысловую структуру Statement-фреймов. Фреймы возвращаются как доказательства; состав, отрицание и диапазоны не проверяются автоматически.
- Ограничения запроса сохраняются и кодируются, но не имеют предметного верификатора. Результат явно содержит `scientific_sufficiency_verified=false`; при ограничениях — `constraints_status=unverified`.
- Синтаксически допустимый граф parser может быть смыслово неверным. Валидный JSON не равен пониманию вопроса.
- Обучение — на формальных шаблонах реального графа, без экспертных научных меток.
- Индекс офлайн, после изменения Neo4j его нужно перестроить. UI и backend по умолчанию не переключены.

## Воспроизведение

Нужны ранее сохранённые документы `own_benchmark_v1`, локальный cache multilingual E5 и Ollama с `qwen3:8b`. Семейства train/validation/test не меняются.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 venv/bin/python -m pdfscan.rag.subgraph_search.benchmark --source-run reports/graph_search/own_benchmark_v1 --out reports/graph_search/my_subgraph_run --epochs 12
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.subgraph_search.parse_questions --run reports/graph_search/my_subgraph_run --out reports/graph_search/my_parser
```

По три seed и одинаковые 12 эпох для GAT и структурной абляции. Эпоха выбирается только по validation Hit@5. Английские и русские шаблоны после нормализации имеют одинаковые графы; имена сущностей сохранены. Свободный язык проверяется отдельно локальной моделью. Существующие каталоги вывода не перезаписываются.

Для восьми настоящих вопросов нужна полная read-only выгрузка книги `data/graph_search/subgraph_pilot_full_book_v1`, а не прежние неполные окрестности:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 venv/bin/python -m pdfscan.rag.subgraph_search.evaluate_pipeline --run reports/graph_search/my_subgraph_run --parser-run reports/graph_search/my_parser --book-export data/graph_search/subgraph_pilot_full_book_v1 --out reports/graph_search/my_pipeline
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.subgraph_search.analysis --run reports/graph_search/my_subgraph_run --pipeline reports/graph_search/my_pipeline --parser-run reports/graph_search/my_parser
```

Текущий протокол ожидает 28 validation, 38 test и 8 pilot записей parser; при другой выборке ожидаемый размер меняется осознанно. Пилот ранее просматривался и независимым новым тестом не называется.

Новый индекс можно построить без переобучения:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 venv/bin/python -m pdfscan.rag.subgraph_search.build --documents reports/graph_search/my_pipeline/documents.json --checkpoint reports/graph_search/my_subgraph_run/gat-0.pt --text-cache reports/graph_search/my_subgraph_run/text-features.pt --out reports/graph_search/my_new_index
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 venv/bin/python -m pdfscan.rag.subgraph_search.engine --run reports/graph_search/my_new_index --question 'Как присутствие углерода влияет на температуру плавления сплавов?' --out reports/graph_search/my_question.json
```

`--text-cache` переиспользует только замороженные E5-признаки. Проверяются checksum весов и кандидатов, число векторов. Ошибка перевода явно завершает запрос без fallback.

## Подключение к RAG

### Дополнительное сравнение переводчика OpenRouter

После явного разрешения пользователя можно запустить тот же протокол с настроенной `OPENROUTER_MODEL` и ключом из `.env`:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src venv/bin/python -m pdfscan.rag.subgraph_search.parse_questions --run reports/graph_search/subgraph_retrieval_v1 --out reports/graph_search/my_openrouter_parser --provider openrouter
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src HF_HUB_OFFLINE=1 venv/bin/python -m pdfscan.rag.subgraph_search.evaluate_pipeline --run reports/graph_search/subgraph_retrieval_v1 --parser-run reports/graph_search/my_openrouter_parser --book-export data/graph_search/subgraph_pilot_full_book_v1 --out reports/graph_search/my_openrouter_pipeline
```

Этот opt-in отправляет только вопросы, общую схему и при необходимости предыдущий ошибочный ответ модели для одного структурного повтора. Корпус, книги, gold и UID не передаются. Ключ используется в заголовке авторизации OpenRouter и не сохраняется в результатах. Используются обязательная JSON schema, отключённый reasoning и лимит 900 выходных токенов, как у локального переводчика. Сохраняются реальные provider/model, usage и стоимость из ответа API. Веса GAT и индекс не переобучаются. [Фактическое сравнение переводчиков](SUBGRAPH_OPENROUTER_RESULTS.md).

### Python retrieval

```python
from pdfscan.rag.retrieval import retrieve

profile, evidence = retrieve(
    question,
    methods=['graph'],
    graph_backend='subgraph',
    subgraph_config={
        'run_dir': 'reports/graph_search/subgraph_full_index_v1',
        'checkpoint': 'gat-0.pt',
    },
)
```

Граф вопроса строится автоматически локальной Qwen. Gold или правильный query graph через config передать нельзя. Сохраняются `kg:<Statement UID>`, документ, страницы и graph metadata; результаты проходят существующий Evidence/RRF/reranker. По умолчанию остаётся `graph_backend='heuristic'`. При проверке самого поиска reranker и генерация ответов исключены.

[Фактические результаты](SUBGRAPH_SEARCH_RESULTS.md).
