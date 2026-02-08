# QA-ассистент по Гражданскому кодексу РФ

Учебный NLP-проект: доменный QA-ассистент по ГК РФ с полным пайплайном `data preparation -> dataset generation -> RAG agents -> benchmark -> demo`.

Основной актуальный код в корне репозитория:

- `data_prepare.py`
- `generate_datasets.py`
- `rag.py`
- `rag_streamlit_app.py`

## Что сделано

1. Подготовлен структурированный корпус ГК РФ.
2. Собран собственный benchmark из 5 датасетов (по 600 задач каждый).
3. Реализованы 7 QA-агентов (baseline + RAG-варианты).
4. Реализован единый evaluation loop с task- и retrieval-метриками.
5. Сделано интерактивное Streamlit-демо для сравнения агентов.

## Ключевые артефакты

По данным в `data`:

- `1735` статей: `data/gk_1_structured_articles_v2_with_id.jsonl`
- `2015` чанков: `data/gk_1_chunks_v1.jsonl`
- эмбеддинги + meta для dense retrieval:
  - `data/gk_1_chunks_frida_embeddings.npy`
  - `data/gk_1_chunks_frida_meta.jsonl`
- benchmark (5 x 600): `data/generated_datasets_gk_v8_600/*.jsonl`

Результаты оценки в текущем рабочем окружении:

- `data/eval_out/eval_raw.csv`
- `data/eval_out/table__*.csv`

## Архитектура пайплайна

`GK text -> structured articles -> chunks -> embeddings -> dataset generation -> agents -> benchmark -> tables`

## 1) Подготовка корпуса (`data_prepare.py`)

Скрипт содержит три последовательных этапа.

### Этап A: нормализация сырого текста

- Вход: `data/gk_1_cleaned3.txt`
- Логика:
  - добавляет переносы перед `Статья N.` / `Статья N.M.`
  - схлопывает лишние пустые строки
- Выход: `data/gk_1_cleaned3_articles.txt`

### Этап B: парсинг структуры ГК и детерминированные ID

- Вход: `data/gk_1_cleaned3_articles.txt`
- Парсится иерархия:
  - часть, раздел, подраздел, глава, параграф, статья
- Для каждой статьи формируется устойчивый `id` вида:
  - `gk_rf_p1_s1_ss2_ch4_par1_art50`
- Выход:
  - `data/gk_1_structured_articles_v2.jsonl` (без `id`)
  - `data/gk_1_structured_articles_v2_with_id.jsonl` (с `id`)

### Этап C: чанкинг + dense-индекс

- Чанкинг:
  - `MAX_CHARS = 2000`, `OVERLAP_CHARS = 0`
  - попытка резать по границам предложений (`. ? ! ; :`)
  - в каждый чанк добавляется заголовок статьи
- Выход чанков: `data/gk_1_chunks_v1.jsonl`
- Dense-представление:
  - модель: `ai-forever/FRIDA`
  - нормализованные эмбеддинги, сохранение `.npy` + `.jsonl meta`

## 2) Генерация датасетов (`generate_datasets.py`)

Скрипт формирует 5 датасетов и сохраняет их в `data/generated_datasets_gk_v8_600`.

### Общие принципы генерации

- LLM-генерация в строгом JSON (`llm_json`, `safe_extract_json`).
- Стратифицированный самплинг статей по структуре ГК (`stratified_article_sampler`).
- Дедупликация вопросов (`is_duplicate_question`).
- Привязка `evidence_quote` к `chunk_id` (`find_best_chunk_id`).
- Единый формат записи:
  - `id, dataset, task_type, question, gold, evidence, meta, eval_prompts`

### Дополнительные фильтры качества

- Проверка, что `evidence_quote` реально встречается в статье (`quote_exists_in_article`).
- Для MCQ: проверка опоры правильной опции на цитату (`option_supported_by_quote`).
- Для multi-hop: жесткие ограничения на использование ровно нужных статей и покрытие evidence обеих статей.

### Датасет 1: `gk_fact_short_v1` (`short_qa`)

- Короткие фактологические QA по одной статье.
- `gold.answers`: основной ответ + алиасы.
- Обязательный `evidence_quote`.

### Датасет 2: `gk_mcq_v1` (`mcq`)

- 5 опций:
  - 4 содержательных (1 верная, 3 дистрактора)
  - фиксированная опция `"Я не знаю"` (индекс 4)
- `correct_option_idx` только `0..3`.

### Датасет 3: `gk_abstain_unanswerable_v1` (`abstain`)

- Правдоподобные, но неразрешимые по одному ГК РФ вопросы.
- `gold.should_answer = false`, `evidence = []`.
- Цель: измерять склонность модели к галлюцинациям.

### Датасет 4: `gk_multihop_points_v1` (`multihop_points`)

- Вопросы требуют объединения двух связанных статей.
- Используются заранее собранные пары ссылок между статьями (`gk_multihop_pairs_v1.jsonl`).
- `gold.gold_points` + evidence по пунктам.
- Фильтры гарантируют реальный multi-hop, а не single-hop.

### Датасет 5: `gk_entailment_yesno_v1` (`entailment_yesno`)

- Утверждение + проверка истинности по статье.
- Метка `yes/no`, для `no` — `corrected_claim`.
- Ответ в бенчмарке приводится к бинарному виду.

## 3) Агенты и бенчмарк (`rag.py`)

### Реализованные агенты

1. `baseline_qwen3` (без retrieval)
2. `baseline_gpt5` (без retrieval)
3. `simple_vector_rag` (dense cosine по FRIDA)
4. `bm25_rag` (sparse BM25)
5. `hybrid_rag` (dense+bm25, min-max нормализация, вес `alpha`)
6. `llm_rerank_rag` (hybrid candidates -> LLM rerank -> answer)
7. `multiquery_hybrid_rag` (LLM query expansion -> hybrid per query -> merge max score)

### Benchmark protocol

- Читает все `.jsonl` из `DATASETS_DIR` (по умолчанию `data/generated_datasets_gk_v8_600`).
- Один и тот же item прогоняется через всех агентов.
- Кэш LLM-вызовов в append-only JSONL (`data/eval_cache.jsonl`).
- Параллелизм через `asyncio` + semaphore (`MAX_CONCURRENCY`).
- Выход:
  - `data/eval_out/eval_raw.csv`
  - `data/eval_out/table__*.csv`
  - `data/eval_out/tables_index.csv`
  - `data/eval_out/demo_first_items.txt`

### Метрики

- `short_qa`: `em_strict`, `word_f1`, `token_f1`, `judge_accuracy`
- `mcq`: `accuracy`
- `entailment_yesno`: `accuracy`
- `abstain`: `abstain_correct`, `hallucinated`
- `multihop_points`: `multihop_precision`, `multihop_recall`, `multihop_f1`
- retrieval (где есть evidence): `hit@k`, `recall@k`, `mrr@k`, `ndcg@k` (`k=20`)

### Важный момент конфигурации

В текущем коде для быстрого прогона зафиксировано:

- `LIMIT_PER_DATASET = 60`

Поэтому опубликованные таблицы `data/eval_out/table__*.csv` соответствуют сэмплу `n=60` на датасет, а не полным `600`.

## 4) Streamlit-демо (`rag_streamlit_app.py`)

Интерактивный чат по ГК РФ с переключением агентов и настройкой retrieval-параметров.

Функции интерфейса:

- выбор агента (`baseline`, `dense`, `bm25`, `hybrid`, `llm-rerank`, `multiquery`)
- управление `TOP_K`, `alpha`, размером candidate pools
- показ источников (чанков) и debug-информации
- кеширование ресурсов (`@st.cache_resource`) и BM25-индекса

## Краткие результаты (из `data/eval_out/table__*.csv`, текущий прогон)

- `gk_entailment_yesno_v1`: лучший `accuracy` у `llm_rerank_rag` (`0.9333`)
- `gk_mcq_v1`: лучший `accuracy` у `bm25_rag` и `multiquery_hybrid_rag` (`1.0000`)
- `gk_fact_short_v1`: лучший `judge_accuracy` у `simple_vector_rag` и `llm_rerank_rag` (`0.9167`)
- `gk_abstain_unanswerable_v1`: лучший `abstain_correct` у `bm25_rag` (`0.4833`)
- `gk_multihop_points_v1`: лучший `multihop_f1` у `simple_vector_rag` (`0.0313`)

Вывод: retrieval-агенты уверенно улучшают retrieval-метрики и прикладные task-метрики, но multi-hop формулировка итогового ответа остается самым сложным участком.

## Что выкладывать в GitHub (портфолио-версия)

Минимальный набор:

- `README.md`
- `data_prepare.py`
- `generate_datasets.py`
- `rag.py`
- `rag_streamlit_app.py`
- `data/generated_datasets_gk_v8_600/*.jsonl`
- (опционально) `data/eval_out/table__*.csv` для демонстрации результатов

## Быстрый запуск

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install streamlit numpy pandas tqdm litellm httpx sentence-transformers orjson
```

### Streamlit demo

```bash
streamlit run rag_streamlit_app.py
```

### Генерация benchmark-наборов

```bash
python generate_datasets.py
```

### Оценка агентов

```bash
python rag.py
```