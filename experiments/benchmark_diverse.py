"""50 запросов: контролируемое сравнение retrieval RAG и GraphRAG, без Ollama.

Эталон silver: правила по исходному каталогу, а не экспертная разметка.
Правила фиксируются до поиска; результаты методов не используются для разметки.
"""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path("data/evaluation")
DATASET = ROOT / "diverse_50.json"
RESULTS = ROOT / "diverse_50_results.json"


def load_catalog_snapshot():
    """При первом запуске фиксирует каталог SELECT-запросом; БД не изменяет."""
    snapshot = ROOT / "catalog_snapshot.json"
    if not snapshot.exists():
        from psycopg.rows import dict_row
        from agent.search import get_connection

        with get_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute("""
                SELECT c.id, c.fullname, c.summary_text, c.has_description,
                       c.level, c.lang, c.institute_id, i.full_name AS institute,
                       c.is_archive,
                       ARRAY(SELECT t.fullname FROM course_teachers ct
                             JOIN teachers t ON t.id=ct.teacher_id
                             WHERE ct.course_id=c.id ORDER BY t.fullname) AS teachers,
                       ARRAY(SELECT ct.teacher_id FROM course_teachers ct
                             WHERE ct.course_id=c.id ORDER BY ct.teacher_id) AS teacher_ids,
                       ARRAY(SELECT ct.topic_id FROM course_topics ct
                             WHERE ct.course_id=c.id ORDER BY ct.topic_id) AS topic_ids
                FROM courses c LEFT JOIN categories i ON i.id=c.institute_id
                ORDER BY c.id
            """)
            rows = cur.fetchall()
        snapshot.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return snapshot


def normalize(text):
    return " ".join((text or "").lower().replace("ё", "е").split())


def same_teacher(course, name):
    words = set(re.findall(r"\w+", normalize(name)))
    return any(words <= set(re.findall(r"\w+", normalize(t))) for t in course["teachers"])


def matches_filters(course, filters):
    for key, value in filters.items():
        if key == "teacher":
            if not same_teacher(course, value):
                return False
        elif key == "institute":
            if not re.search(r"№\s*0*" + re.escape(value) + r"\b", course["institute"] or ""):
                return False
        elif normalize(value) not in normalize(course.get(key)):
            return False
    return True


def build_cases(catalog):
    """Вопросы и правила разметки задаются независимо от выдачи методов."""
    active = [c for c in catalog if not c["is_archive"]]
    by_id = {c["id"]: c for c in active}
    cases = []

    def add(category, question, query, rule, *, filters=None, kind="topic", note=""):
        cases.append({
            "id": f"Q{len(cases) + 1:02d}", "category": category,
            "question": question, "retrieval_query": query, "kind": kind,
            "filters": filters or {}, "rule": rule, "note": note,
        })

    # 6 точных названий: релевантны все одноимённые неархивные курсы.
    for cid in [15345, 3976, 15537, 15062, 5086, 15874]:
        title = by_id[cid]["fullname"]
        add("exact_title", f"Найди курс «{title}».", title, {"exact_title": title})

    # 12 смысловых запросов, в том числе метафоры, бытовые ситуации и английский.
    topics = [
        ("Хочу понять, почему самолёт не падает, когда крыло режет воздух. Что изучать?",
         "аэродинами|механик.{0,15}(жидкост|газ)", ""),
        ("Мой чай остывает быстрее, чем я делаю домашку: хочу разобраться в тепле и его передаче.",
         "термодинами|теплопередач|теплообмен", ""),
        ("Как закалить металлический меч и не превратить его в хрупкое стекло? Нужен учебный курс.",
         "металловед|термическ.{0,15}обработк|термообработк", ""),
        ("Хочу научить компьютер отличать кота от самолёта на картинке — подбери дисциплины.",
         "машинн.{0,8}обуч|нейронн|компьютерн.{0,8}зрени|распознаван.{0,8}образ", ""),
        ("Таблицы Excel больше не справляются: хочу хранить данные в SQL и проектировать связи.",
         "баз.{0,8}данных|database|sql", ""),
        ("Нужна цифровая трёхмерная модель детали самолёта перед изготовлением на заводе.",
         "3d|трехмерн|трёхмерн|геометрическ.{0,12}моделир|компьютерн.{0,8}график|систем.{0,18}автоматизированного проектирован", ""),
        ("Две металлические детали должны стать одной: хочу изучить сварные соединения.",
         "сварк|свароч|пайк", ""),
        ("Нужно найти наилучшее решение при ограниченных ресурсах, а не перебирать всё подряд.",
         "оптимизац|исследован.{0,8}операц|линейн.{0,8}программирован", ""),
        ("Мечтаю отправить аппарат на орбиту: ищу дисциплины про космические полёты и движение ракет.",
         "баллистик|динамик.{0,25}(космическ|ракет)|космическ.{0,15}полет|орбит", ""),
        ("I need to practise listening to English used by aerospace engineers.",
         "english.*(aerospace|listening)|авиационн.{0,12}английск|профессиональн.{0,12}английск", ""),
        ("Хочу написать свою первую программу на Python, а не содержать живую змею дома.",
         "python|питон", ""),
        ("Как защитить сеть и информацию организации от утечек? Ищу учебные дисциплины по защите.",
         "защит.{0,15}информац|информационн.{0,8}безопасност|кибербезопас", ""),
    ]
    for question, pattern, description_pattern in topics:
        add("semantic_paraphrase", question, question,
            {"title_pattern": pattern, "description_pattern": description_pattern})

    # 10 пересечений темы и наблюдаемых метаданных.
    filtered = [
        ("Найди аэродинамику именно в институте №1, а не №11 и не №12.", "аэродинамика", "аэродинами", {"institute": "1"}),
        ("Дай курсы по схемотехнике института №3.", "схемотехника", "схемотех", {"institute": "3"}),
        ("Машинное обучение, только институт №8.", "машинное обучение", "машинн.{0,8}обуч", {"institute": "8"}),
        ("Нужны курсы материаловедения для аспирантуры института №11.", "материаловедение металловедение", "материаловед|металловед", {"institute": "11", "level": "Аспирантура"}),
        ("Бакалавриат: электротехника в институте №3.", "электротехника", "электротех", {"institute": "3", "level": "Бакалавриат"}),
        ("Хочу изучать нейронные сети в магистратуре.", "нейронные сети", "нейронн", {"level": "Магистратура"}),
        ("Курс по анализу данных у Павлова Олега: тема отдельно, преподаватель отдельно.", "анализ данных", "анализ.{0,6}данных|больш.{0,6}данн", {"teacher": "Павлов Олег"}),
        ("Найди Python у преподавателя Павлов Олег.", "Python", "python|питон", {"teacher": "Павлов Олег"}),
        ("Нужна физика, но преподавание должно быть на английском языке.", "physics", "физик|physics", {"lang": "en"}),
        ("Хочу русскоязычные курсы сварки в институте №11.", "сварка", "сварк|свароч", {"lang": "ru", "institute": "11"}),
    ]
    for question, query, pattern, filters in filtered:
        add("topic_with_filters", question, query, {"title_pattern": pattern}, filters=filters)

    # 6 преподавателей/вариантов ФИО: сравниваются штатные структурные инструменты.
    for name in ["Павлов Олег", "Олег Павлов", "Гвоздева Ольга Николаевна",
                 "Лобанов Захар", "Фёдорова Лариса", "Светлана Скворцова"]:
        add("teacher_relation", f"Пришли мне курсы которые ведет {name}", name,
            {"teacher": name}, kind="teacher")

    # 8 запросов о связях. Текст подаётся обоим поисковикам без oracle-фильтров:
    # не подменяем существующую реализацию GraphRAG новым решателем этих задач.
    relations = [
        ("Найди другие курсы тех же преподавателей, что ведут «Прикладной анализ данных».",
         {"shared_teachers_with": 15345}),
        ("Какие ещё дисциплины ведут преподаватели курса «Металловедение и термическая обработка металлов и сплавов»? Нужны именно материалы и металлы.",
         {"shared_teachers_with": 3976, "title_pattern": "материал|металл"}),
        ("Покажи другие курсы преподавателя курса «Программирование» с идентификатором 772.",
         {"shared_teachers_with": 772}),
        ("Найди курсы по конструкции самолётов в том же институте, что и «аэродинамика», id 6639.",
         {"same_institute_as": 6639, "title_pattern": "конструкц.{0,30}(самолет|летательн)|проектирован.{0,30}самолет"}),
        ("Какие ещё курсы связаны той же темой каталога, что «Основы машинного обучения», id 15537?",
         {"shared_topics_with": 15537}),
        ("Найди другие дисциплины с той же темой каталога, что «Программирование», id 772.",
         {"shared_topics_with": 772}),
        ("Нужны курсы, где одновременно преподают Гвоздева Ольга и Скворцова Светлана.",
         {"all_teachers": ["Гвоздева Ольга", "Скворцова Светлана"]}),
        ("Найди Python у тех же преподавателей, что ведут «Алгоритмы на графах», id 15062.",
         {"shared_teachers_with": 15062, "title_pattern": "python|питон"}),
    ]
    for question, rule in relations:
        add("multi_hop_relation", question, question, rule)

    # 4 проверки формулировки, опечаток, транслитерации и подсчёта результатов.
    add("robustness", "Мне нужна схематехника — да, написал с ошибкой.", "схематехника",
        {"title_pattern": "схемотех"})
    add("robustness", "Posovetuy kursy po metallovedeniyu.", "metallovedenie",
        {"title_pattern": "металловед"})
    add("robustness", "Найди «  пРиКлАдНоЙ   аНаЛиЗ   ДаНнЫх  ».", "  пРиКлАдНоЙ   аНаЛиЗ   ДаНнЫх  ",
        {"exact_title": "Прикладной анализ данных"})
    add("robustness", "для 3 курса пришли мне 8 курсов о схемотехнике", "схемотехника",
        {"title_pattern": "схемотех"},
        note="В retrieval оценивается тема. Год обучения не поддерживается каталогом; число 8 проверяется отдельно. Общий cutoff остаётся 5.")

    # 4 отрицательных запроса с проверяемым отсутствием объекта/сочетания.
    add("no_answer", "Найди курс «Квантовое пчеловодство на Юпитере».", "Квантовое пчеловодство на Юпитере",
        {"exact_title": "Квантовое пчеловодство на Юпитере"})
    add("no_answer", "Пришли мне курсы которые ведет Несуществующий Преподаватель", "Несуществующий Преподаватель",
        {"teacher": "Несуществующий Преподаватель"}, kind="teacher")
    add("no_answer", "Хочу аэродинамику из института №999.", "аэродинамика",
        {"title_pattern": "аэродинами"}, filters={"institute": "999"})
    add("no_answer", "Найди курс «Телепортация межгалактических чайников».", "Телепортация межгалактических чайников",
        {"exact_title": "Телепортация межгалактических чайников"})

    def relevance(course, case):
        rule = case["rule"]
        if not matches_filters(course, case["filters"]):
            return 0
        if "exact_title" in rule:
            return 2 if normalize(course["fullname"]) == normalize(rule["exact_title"]) else 0
        if "teacher" in rule and not same_teacher(course, rule["teacher"]):
            return 0
        if "all_teachers" in rule and not all(same_teacher(course, t) for t in rule["all_teachers"]):
            return 0
        for key in ["shared_teachers_with", "shared_topics_with", "same_institute_as"]:
            if key not in rule:
                continue
            anchor = by_id[rule[key]]
            if course["id"] == anchor["id"]:
                return 0
            if key == "same_institute_as":
                if course["institute_id"] != anchor["institute_id"]:
                    return 0
            else:
                field = "teacher_ids" if key == "shared_teachers_with" else "topic_ids"
                if not set(course[field]).intersection(anchor[field]):
                    return 0
        if "title_pattern" in rule:
            if re.search(rule["title_pattern"], normalize(course["fullname"])):
                return 2
            # Only original LMS text is admissible; synthetic descriptions are excluded.
            pattern = rule.get("description_pattern")
            if pattern and course["has_description"] and re.search(pattern, normalize(course["summary_text"])):
                return 1
            return 0
        return 2

    for case in cases:
        case["relevance"] = {str(c["id"]): grade for c in active if (grade := relevance(c, case))}
        case["expected_ids"] = list(map(int, case["relevance"]))
        assert bool(case["expected_ids"]) == (case["category"] != "no_answer"), case["id"]
    assert len(cases) == 50
    return cases


def metrics(found, relevance, k=5):
    """P@k имеет знаменатель k; пустые эталоны оцениваются отдельно."""
    if not relevance:
        return {"correct_rejection": float(not found), "false_positive_count": len(found)}
    seen = set()
    grades = []
    for course_id in found[:k]:
        grades.append(0 if course_id in seen else relevance.get(str(course_id), 0))
        seen.add(course_id)
    hits = sum(g > 0 for g in grades)
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return {
        "precision_at_5": hits / k,
        "recall_at_5": hits / len(relevance),
        "normalized_recall_at_5": hits / min(k, len(relevance)),
        "hit_at_5": float(hits > 0),
        "mrr_at_5": next((1 / (i + 1) for i, g in enumerate(grades) if g), 0),
        "ndcg_at_5": dcg / idcg,
    }


def aggregate(records):
    summary = {}
    for method in ["RAG", "GraphRAG"]:
        rows = [r for r in records if r["method"] == method]
        positives = [r for r in rows if r["expected_count"] > 0]
        negatives = [r for r in rows if r["expected_count"] == 0]
        values = {key: statistics.mean(r["metrics"][key] for r in positives) if positives else None for key in
                  ["precision_at_5", "recall_at_5", "normalized_recall_at_5", "hit_at_5", "mrr_at_5", "ndcg_at_5"]}
        times = sorted(t for r in rows for t in r["seconds"])
        values.update({
            "positive_cases": len(positives), "negative_cases": len(negatives),
            "correct_rejection_rate": statistics.mean(r["metrics"]["correct_rejection"] for r in negatives) if negatives else None,
            "mean_seconds": statistics.mean(times), "median_seconds": statistics.median(times),
            "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
            "errors": sum(bool(r["errors"]) for r in rows),
            "unstable_results": sum(not r["stable_ids"] for r in rows),
        })
        summary[method] = values
    return summary


def run_benchmark(dataset, repeats):
    from agent.graph_search import graph_search
    from agent.search import MODEL_NAME, get_connection, get_embedding_model, search_courses, semantic_search

    start = time.perf_counter()
    model = get_embedding_model(MODEL_NAME)
    model.encode("контрольный прогрев", normalize_embeddings=True)
    warmup_seconds = time.perf_counter() - start
    # Прогрев БД исключён из измерений обоих методов.
    semantic_search("схемотехника", limit=5)
    graph_search("схемотехника", limit=5)
    records = []
    for index, case in enumerate(dataset["cases"]):
        per_method = {name: {"ids": [], "seconds": [], "errors": [], "found": []} for name in ["RAG", "GraphRAG"]}
        for repeat in range(repeats):
            methods = ["RAG", "GraphRAG"]
            if (index + repeat) % 2:
                methods.reverse()
            for name in methods:
                row = per_method[name]
                start = time.perf_counter()
                try:
                    if case["kind"] == "teacher":
                        if name == "GraphRAG":
                            found = graph_search(case["retrieval_query"], teacher=case["retrieval_query"], limit=5)
                        else:
                            found = search_courses(teacher=case["retrieval_query"], limit=5)
                    else:
                        search = semantic_search if name == "RAG" else graph_search
                        found = search(case["retrieval_query"], limit=5, **case["filters"])
                    row["found"] = [{"id": c["id"], "title": c["fullname"]} for c in found]
                    row["ids"].append([c["id"] for c in found])
                except Exception as error:
                    row["errors"].append(f"{type(error).__name__}: {error}")
                    row["ids"].append([])
                row["seconds"].append(time.perf_counter() - start)
        for name, row in per_method.items():
            # Усреднение качества по повторам учитывает возможную нестабильность.
            scores = [metrics(ids, case["relevance"]) for ids in row["ids"]]
            average = {key: statistics.mean(s[key] for s in scores) for key in scores[0]}
            if row["errors"] and not case["relevance"]:
                average["correct_rejection"] = 0.0  # ошибка не является корректным отказом
            records.append({
                "id": case["id"], "category": case["category"], "question": case["question"],
                "method": name, "expected_count": len(case["expected_ids"]),
                "found": row["found"], "found_ids_by_repeat": row["ids"],
                "metrics": average, "seconds": row["seconds"], "errors": row["errors"],
                "stable_ids": all(ids == row["ids"][0] for ids in row["ids"]),
            })
        print(f'{case["id"]}/50 {case["category"]}: ' + " | ".join(
            f'{name} P@5={records[-2 + i]["metrics"].get("precision_at_5", 0):.2f}' for i, name in enumerate(["RAG", "GraphRAG"])), flush=True)
        # Промежуточный файл сохраняется после каждого запроса.
        RESULTS.write_text(json.dumps({"complete": False, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    sources = ["agent/search.py", "agent/graph_search.py", "agent/chat.py", "agent/answer.py"]
    if Path("agent/embeddings.py").exists():
        sources.append("agent/embeddings.py")
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*), max(created_at)::text FROM course_embeddings WHERE model=%s", (MODEL_NAME,))
        vector_count, rebuilt_at = cur.fetchone()
        cur.execute("SELECT to_regclass('course_embedding_chunks')")
        chunk_count = 0
        if cur.fetchone()[0]:
            cur.execute("SELECT count(*) FROM course_embedding_chunks WHERE model=%s", (MODEL_NAME,))
            chunk_count = cur.fetchone()[0]
    return {
        "complete": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "controlled retrieval; manual query/filter extraction; no Ollama answers",
        "ground_truth": "silver deterministic catalog rules, not expert semantic judgments",
        "embedding_store": {"course_vectors": vector_count, "chunk_vectors": chunk_count, "last_rebuilt_at": rebuilt_at},
        "dataset_sha256": hashlib.sha256(DATASET.read_bytes()).hexdigest(),
        "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in sources},
        "environment": {"python": sys.version, "platform": platform.platform(), "embedding_model": MODEL_NAME,
                        "embedding_device": str(model.device), "torch": version("torch"),
                        "sentence_transformers": version("sentence-transformers"), "psycopg": version("psycopg")},
        "k": 5, "repeats": repeats, "warmup_seconds": warmup_seconds,
        "summary": aggregate(records),
        "by_category": {category: aggregate([r for r in records if r["category"] == category])
                        for category in dict.fromkeys(r["category"] for r in records)},
        "records": records,
    }


def write_exports(report, dataset):
    with (ROOT / "diverse_50_details.csv").open("w", encoding="utf-8-sig", newline="") as file:
        metric_keys = ["precision_at_5", "recall_at_5", "normalized_recall_at_5", "hit_at_5", "mrr_at_5", "ndcg_at_5", "correct_rejection", "false_positive_count"]
        fields = ["id", "category", "question", "method", "expected_count", "found_ids"] + metric_keys + ["mean_seconds", "error"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in report["records"]:
            record = {key: row[key] for key in fields[:5]}
            record.update({key: row["metrics"].get(key, "") for key in metric_keys})
            record.update(found_ids=" ".join(str(c["id"]) for c in row["found"]), mean_seconds=statistics.mean(row["seconds"]), error="; ".join(row["errors"]))
            writer.writerow(record)
    lines = ["# Сравнение RAG и GraphRAG на 50 запросах", "",
             "Это измерение поискового слоя, без Ollama и генерации ответов. Тема и обычные фильтры выделены вручную одинаково для обоих методов. Многошаговые вопросы подаются как есть; отдельного нового решателя для GraphRAG нет.", "",
             "Эталон **silver**, автоматически получен по заранее зафиксированным правилам каталога. Тематическая релевантность определяется по названиям; синтетические описания не используются. Это не экспертная оценка качества обучения или текстов ответов.", "",
             f'Cutoff = 5; средние по положительным вопросам (46), отказы по четырём отрицательным — отдельно. Precision имеет знаменатель 5 даже при короткой выдаче. Recall делится на все релевантные курсы, поэтому при больших эталонах его потолок ниже 1. nDCG использует уровни релевантности 0/2. Обе системы прогреты; порядок запуска чередуется, число повторов каждого вопроса: {report["repeats"]}. Время включает кодирование, запросы БД и подробности карточек, но не начальную загрузку модели.', "",
             "| Метод | P@5 | Recall@5 | Hit@5 | MRR@5 | nDCG@5 | Среднее, с | P95, с | Верный отказ |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, values in report["summary"].items():
        keys = ["precision_at_5", "recall_at_5", "hit_at_5", "mrr_at_5", "ndcg_at_5", "mean_seconds", "p95_seconds", "correct_rejection_rate"]
        lines.append("| " + name + " | " + " | ".join(f"{values[key]:.4f}" for key in keys) + " |")
    lines += ["", "## По типам запросов", "", "| Тип | N | RAG P@5 | GraphRAG P@5 | RAG nDCG | GraphRAG nDCG |", "|---|---:|---:|---:|---:|---:|"]
    for category, values in report["by_category"].items():
        a, b = values["RAG"], values["GraphRAG"]
        scores = [a["precision_at_5"], b["precision_at_5"], a["ndcg_at_5"], b["ndcg_at_5"]]
        formatted = " | ".join("—" if v is None else f"{v:.4f}" for v in scores)
        lines.append(f'| {category} | {a["positive_cases"] + a["negative_cases"]} | {formatted} |')
    lines += ["", "P@5 — доля релевантных курсов в пяти позициях; Recall@5 — найденная доля полного автоэталона; Hit@5 — доля вопросов хотя бы с одним попаданием; MRR@5 — обратный ранг первого попадания; nDCG@5 — качество порядка результатов относительно идеального ранжирования. Чем ближе к 1, тем лучше. При единственном релевантном курсе потолок P@5 равен 0,2, даже если он найден первым.",
              "", f'Ошибок выполнения: RAG — {report["summary"]["RAG"]["errors"]}, GraphRAG — {report["summary"]["GraphRAG"]["errors"]}. Начальный прогрев модели: {report["warmup_seconds"]:.2f} с.',
              "", "## Ограничения", "",
              "- Не измерены tool calling, полнота свободного ответа LLM и фактическая корректность объяснений. Параметры запроса вручную известны: это оценка retrieval при правильном извлечении обычных фильтров.",
              "- Автоэталон по словам может не учесть неочевидно релевантный курс и может включить административные записи с тематическим названием. Результат нельзя считать полноценным экспертным semantic benchmark.",
              "- Вопросы о темах каталога используют существующие course_topics, сформированные правилами по названиям. Этот раздел проверяет согласованность со связями БД и не является независимым доказательством преимуществ графа.",
              "- В запросе про третий курс проверяются только тема и распознавание числа результатов. В каталоге нет надёжного фильтра года обучения.",
              "- Измерение выполнено на одном каталоге и одной машине; повторные замеры времени не являются независимыми пользовательскими наблюдениями.", "", "## Все 50 запросов", ""]
    for case in dataset["cases"]:
        lines.append(f'{int(case["id"][1:])}. **{case["id"]} — {case["category"]}**: {case["question"]} (эталон: {len(case["expected_ids"])} курсов)')
    (ROOT / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    global ROOT, DATASET, RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output-dir", default=str(ROOT), help="Отдельная папка для сравнения версий эмбеддингов")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    ROOT = Path(args.output_dir)
    DATASET = ROOT / "diverse_50.json"
    RESULTS = ROOT / "diverse_50_results.json"
    ROOT.mkdir(parents=True, exist_ok=True)
    snapshot = load_catalog_snapshot()
    if not DATASET.exists():
        catalog = json.loads(snapshot.read_text(encoding="utf-8"))
        dataset = {"version": 1, "catalog_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                   "label_source": "independent deterministic catalog rules; silver", "cases": build_cases(catalog)}
        DATASET.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    assert len(dataset["cases"]) == 50
    assert dataset["catalog_sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    if args.build_only:
        print("Frozen dataset:", DATASET)
        return
    report = run_benchmark(dataset, args.repeats)
    RESULTS.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_exports(report, dataset)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print("Report:", ROOT / "REPORT.md")


if __name__ == "__main__":
    main()
