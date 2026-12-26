# Агент поиска курсов LMS МАИ

Локальный поиск курсов из LMS Moodle: PostgreSQL + pgvector, RAG/GraphRAG и LLM через Ollama. Веб-интерфейс работает на Streamlit.

## Структура проекта

```text
agent/          агент, поиск RAG/GraphRAG, подготовка карточек ответа
scripts/        сбор каталога, загрузка данных, описания и эмбеддинги
sql/            схема PostgreSQL и правила тематических связей
experiments/    оценка поиска, аудит и диагностические эксперименты
docs/          материалы презентации, история экспериментов и аудит
data/          локальные данные, отчёты и резервные копии (вне Git)
app.py          веб-чат Streamlit
.env.example    образец конфигурации
requirements.txt зависимости Python
CLAUDE.md       инструкции и журнал разработки
```

Внутри `data/`:

| Папка | Содержимое |
|---|---|
| `raw/` | Исходные ответы LMS и ранние результаты проверок |
| `evaluation/` | Запросы, эталоны, метрики, CSV и отчёты сравнений |
| `embedding_runs/` | История экспериментов с эмбеддингами и исходные резервные копии |
| `embedding_restores/` | Отчёты восстановления эмбеддингов и копии состояния до восстановления |
| `backups/` | Дампы базы, включая локальный `lms.dump` |
| `logs/` | Диагностические логи |

Эксперименты и результаты сохранены. Локальные данные, дампы, кэши, логи и `.env` исключены из Git через `.gitignore`.

## Настройка

Рабочее окружение проекта — Python 3.13 и `.venv`. Если окружение ещё не создано: PowerShell — `py -3.13 -m venv .venv`, macOS/Linux — `python3 -m venv .venv`. При первой настройке создай `.env` по образцу [.env.example](.env.example):

- `PG_HOST`, `PG_PORT`, `PG_DB`, `PG_USER`, `PG_PASSWORD` — подключение к PostgreSQL с pgvector.
- `LMS_TOKEN` — токен Moodle для сбора каталога; для работы с готовой базой не требуется.
- `AGENT_MODEL` — установленная в Ollama модель агента. В образце используется `qwen2.5:3b`; значение по умолчанию в коде — `qwen3:8b`.
- `OLLAMA_URL` — адрес Ollama, по умолчанию `http://localhost:11434/v1/chat/completions`.

PostgreSQL должен содержать загруженный каталог и эмбеддинги, Ollama — выбранную модель. Если модель ещё не установлена, например для CPU-конфигурации: `ollama pull qwen2.5:3b`.

Для CPU в `.env` используются `OLLAMA_NUM_GPU=0` и `EMBEDDING_DEVICE=cpu`. `OLLAMA_TIMEOUT=300` задаёт ожидание каждого запроса LLM; стандартное значение в коде — 120 секунд. Для уже скачанной модели эмбеддингов можно установить `EMBEDDING_LOCAL_FILES_ONLY=1` и загружать её из кеша без обращений к Hugging Face.

## Запуск интерфейса

Команды выполняются из корня проекта.

Windows / PowerShell:

```powershell
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m streamlit run app.py
```

macOS / Linux:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Открой http://127.0.0.1:8501 и выбери RAG или GraphRAG. Для поиска по каталогу отключи демонстрационный режим. При отсутствии `PG_DB` он включается по умолчанию. После изменения `.env` перезапусти приложение.

Для запуска без интерфейса:

```powershell
& .\.venv\Scripts\python.exe -m agent.chat
& .\.venv\Scripts\python.exe -m agent.graph_search
```

## Поиск и данные

RAG объединяет векторный и лексический поиск с фильтрами. Явное условие «ведет Давыдов» передаётся в обязательный фильтр `teacher`. Полные слова ФИО сопоставляются в пределах одного преподавателя; «Давыдов» не совпадает с «Давыдова» или отчеством «Давыдович». При отсутствии совпадений выдача остаётся пустой.

GraphRAG использует общий агент с `topic_search=graph_search`: расширяет и ранжирует кандидатов по связям курсов, институтов, преподавателей и тем. Отдельного маршрута поиска по преподавателю нет. Произвольные многошаговые условия по графу не гарантируются.

Используются прежние эмбеддинги: один вектор на курс из `course_embeddings`, без частей текста и с исходным ограничением длины модели.

Для загрузки каталога создай папку `data/raw/` и схему через `sql/schema.sql`. Затем запускай модули из `scripts/` в порядке: `fetch_categories`, `collect_courses`, `load_categories`, `load_teachers`, `load_courses`, `load_course_teachers`, `description_candidates`, `generate_descriptions`, `load_descriptions`, `course_embeddings`, `vector_index`. Например: `python -m scripts.fetch_categories`. Тематические связи создаются через `sql/course_topics.sql` после загрузки каталога.

## Эксперименты

```powershell
& .\.venv\Scripts\python.exe -m experiments.evaluate_search
& .\.venv\Scripts\python.exe -m experiments.evaluate_search --agent
& .\.venv\Scripts\python.exe -m experiments.benchmark_diverse
```

`evaluate_search` проверяет точные названия; `--agent` выполняет запросы через LLM. `benchmark_diverse` сравнивает поисковый слой на 50 запросах, считая P@5, Recall@5, MRR@5, nDCG@5, отказы и время.

Эталон для 50 запросов автоматически построен по наблюдаемым данным каталога: это silver-разметка, а не экспертная оценка смысловой релевантности. Обычные фильтры выделены вручную; tool calling и тексты ответов Ollama здесь не оцениваются. Результаты находятся в `data/evaluation/`: `REPORT.md`, `diverse_50.json`, `diverse_50_results.json`, `diverse_50_details.csv`. Для воспроизведения нужна та же база, что в сохранённом снимке каталога. Разные версии можно сохранять через `--output-dir`.

Дополнительные утилиты: `experiments.audit_rag` — аудит данных и эмбеддингов, `experiments.probe_tools` — диагностика вызова инструментов, `experiments.restore_legacy_embeddings` — восстановление прежних векторов из проверенного бэкапа.

## Документация

- [Материалы для презентации](docs/RAG_PRESENTATION.md).
- [Архив первых экспериментов](docs/early_experiments.md).
- [Исторический аудит и результаты проверок](docs/RAG_AUDIT.md).
