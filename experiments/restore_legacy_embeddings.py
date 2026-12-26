"""Восстанавливает прежние эмбеддинги из проверенного CSV-бэкапа."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql


def backup_current(conn, table, model, directory):
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass(%s)", (table,))
        if cur.fetchone()[0] is None:
            return None
        query = sql.SQL("COPY (SELECT * FROM {} WHERE model={}) TO STDOUT WITH (FORMAT CSV, HEADER true)").format(
            sql.Identifier(table), sql.Literal(model),
        )
        path = directory / f"{table}.csv.gz"
        with cur.copy(query) as copy, gzip.open(path, "wb") as file:
            for block in copy:
                file.write(block)
    return {"file": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    load_dotenv(".env")
    manifest = json.loads((args.run_directory / "report.json").read_text(encoding="utf-8"))
    model = manifest["model"]
    source = next(b for b in manifest["backups"] if Path(b["file"]).name == "course_embeddings.csv.gz")
    path = Path(source["file"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source["sha256"], "Контрольная сумма бэкапа не совпала"
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        assert next(reader) == ["course_id", "model", "text", "embedding", "created_at"]
        assert sum(1 for _ in reader) == source["rows"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = Path("data/embedding_restores") / stamp
    output.mkdir(parents=True, exist_ok=False)
    backups = []
    with psycopg.connect(host=os.getenv("PG_HOST"), port=os.getenv("PG_PORT"), dbname=os.getenv("PG_DB"),
                         user=os.getenv("PG_USER"), password=os.getenv("PG_PASSWORD"), connect_timeout=5) as conn:
        for table in ["course_embeddings", "course_embedding_chunks"]:
            backup = backup_current(conn, table, model, output)
            if backup:
                backups.append(backup)
        with conn.cursor() as cur:
            cur.execute("SELECT to_regclass('course_embedding_chunks')")
            if cur.fetchone()[0] is not None:
                cur.execute("SELECT count(*) FROM course_embedding_chunks WHERE model<>%s", (model,))
                assert cur.fetchone()[0] == 0, "Есть части другой модели: автоматическое удаление отменено"
            cur.execute("CREATE TEMP TABLE legacy_embeddings (LIKE course_embeddings INCLUDING DEFAULTS) ON COMMIT DROP")
            with gzip.open(path, "rb") as file, cur.copy("COPY legacy_embeddings(course_id,model,text,embedding,created_at) FROM STDIN WITH (FORMAT CSV, HEADER true)") as copy:
                while block := file.read(1024 * 1024):
                    copy.write(block)
            cur.execute("SELECT count(*), count(DISTINCT course_id), min(vector_dims(embedding)), max(vector_dims(embedding)) FROM legacy_embeddings WHERE model=%s", (model,))
            assert cur.fetchone() == (source["rows"], source["rows"], 384, 384)
            cur.execute("SELECT count(*) FROM legacy_embeddings WHERE model<>%s", (model,))
            assert cur.fetchone()[0] == 0
            cur.execute("SELECT count(*) FROM course_embeddings e WHERE e.model=%s AND NOT EXISTS (SELECT 1 FROM legacy_embeddings b WHERE b.course_id=e.course_id AND b.model=e.model)", (model,))
            assert cur.fetchone()[0] == 0, "Появились новые курсы вне бэкапа; восстановление отменено"
            cur.execute("""
                INSERT INTO course_embeddings(course_id,model,text,embedding,created_at)
                SELECT course_id,model,text,embedding,created_at FROM legacy_embeddings
                ON CONFLICT(course_id,model) DO UPDATE SET
                    text=EXCLUDED.text, embedding=EXCLUDED.embedding, created_at=EXCLUDED.created_at
            """)
            # Совместимый алиас для уже запущенного приложения, пока оно не перезапущено.
            cur.execute("CREATE OR REPLACE VIEW course_search_embeddings AS SELECT course_id,model,text,embedding FROM course_embeddings")
            cur.execute("DROP TABLE IF EXISTS course_embedding_chunks")
            cur.execute("""
                SELECT count(*) FROM legacy_embeddings b LEFT JOIN course_embeddings e
                ON e.course_id=b.course_id AND e.model=b.model
                WHERE e.course_id IS NULL OR e.text IS DISTINCT FROM b.text
                   OR e.embedding::text IS DISTINCT FROM b.embedding::text
                   OR e.created_at IS DISTINCT FROM b.created_at
            """)
            assert cur.fetchone()[0] == 0, "Данные восстановлены не полностью"
            cur.execute("SELECT count(*) FROM course_embeddings WHERE model=%s", (model,))
            count = cur.fetchone()[0]
            assert count == source["rows"]
    report = {"complete": True, "model": model, "restored_records": count,
              "source_backup": str(path), "source_sha256": source["sha256"],
              "all_texts_vectors_and_timestamps_match_backup": True,
              "chunk_table_removed": True, "current_state_backups": backups}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("Отчёт:", output / "report.json")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
