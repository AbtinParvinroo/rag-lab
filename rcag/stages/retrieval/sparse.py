"""Persistent BM25 sparse retrieval backed by a SQLite inverted index.

Only postings for query terms are visited at query time; the corpus text is not
scanned for each query. The index is a separate artifact and should be built in
the same immutable generation as its vector store.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import threading
from pathlib import Path
from collections import Counter

from rcag.core import ComponentError, RetrievedChunk

_TOKEN_RE = re.compile(r"\w+", flags=re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.casefold())


class BM25Index:
    """SQLite inverted index using Okapi BM25 (k1=1.5, b=0.75 by default)."""
    capabilities = frozenset({"sparse_search", "inverted_index", "persistence", "metadata_filter", "upsert", "delete"})

    def __init__(self, path: str, k1: float = 1.5, b: float = 0.75):
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("BM25 k1 must be positive and b must be between 0 and 1.")
        self.path = str(Path(path).expanduser())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.k1, self.b = float(k1), float(b)
        self._db_lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, timeout=30.0, check_same_thread=False)
        try:
            self.connection.execute("PRAGMA foreign_keys=ON")
            self.connection.execute("PRAGMA journal_mode=WAL")
            self.connection.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, text TEXT NOT NULL,
                    source TEXT NOT NULL, metadata_json TEXT NOT NULL, doc_len INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS postings (
                    term TEXT NOT NULL, chunk_id TEXT NOT NULL REFERENCES documents(chunk_id) ON DELETE CASCADE,
                    term_freq INTEGER NOT NULL, PRIMARY KEY(term, chunk_id)
                );
                CREATE INDEX IF NOT EXISTS idx_postings_chunk ON postings(chunk_id);
                CREATE INDEX IF NOT EXISTS idx_documents_doc_id ON documents(doc_id);
                CREATE TABLE IF NOT EXISTS sparse_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS term_stats (term TEXT PRIMARY KEY, document_frequency INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS corpus_stats (id INTEGER PRIMARY KEY CHECK(id=1), document_count INTEGER NOT NULL, total_doc_len INTEGER NOT NULL);
                INSERT OR IGNORE INTO corpus_stats(id,document_count,total_doc_len) VALUES(1,0,0);
                CREATE TRIGGER IF NOT EXISTS postings_insert_stats AFTER INSERT ON postings BEGIN
                    INSERT INTO term_stats(term,document_frequency) VALUES(NEW.term,1)
                    ON CONFLICT(term) DO UPDATE SET document_frequency=document_frequency+1;
                END;
                CREATE TRIGGER IF NOT EXISTS postings_delete_stats AFTER DELETE ON postings BEGIN
                    UPDATE term_stats SET document_frequency=document_frequency-1 WHERE term=OLD.term;
                    DELETE FROM term_stats WHERE term=OLD.term AND document_frequency<=0;
                END;
                CREATE TRIGGER IF NOT EXISTS documents_insert_stats AFTER INSERT ON documents BEGIN
                    UPDATE corpus_stats SET document_count=document_count+1,total_doc_len=total_doc_len+NEW.doc_len WHERE id=1;
                END;
                CREATE TRIGGER IF NOT EXISTS documents_delete_stats AFTER DELETE ON documents BEGIN
                    UPDATE corpus_stats SET document_count=document_count-1,total_doc_len=total_doc_len-OLD.doc_len WHERE id=1;
                END;
            """)
            version = self.connection.execute("SELECT value FROM sparse_meta WHERE key='format_version'").fetchone()
            if version is None:
                with self.connection:
                    self.connection.execute("DELETE FROM term_stats")
                    self.connection.execute("INSERT INTO term_stats(term,document_frequency) SELECT term,COUNT(*) FROM postings GROUP BY term")
                    self.connection.execute("UPDATE corpus_stats SET document_count=(SELECT COUNT(*) FROM documents),total_doc_len=COALESCE((SELECT SUM(doc_len) FROM documents),0) WHERE id=1")
                    self.connection.execute("INSERT INTO sparse_meta(key,value) VALUES('format_version','1')")
            self.connection.commit()

        except BaseException as original_error:
            try:
                self.connection.close()
            except Exception as cleanup_error:
                if hasattr(original_error, "add_note"):
                    original_error.add_note(f"SQLite connection cleanup also failed: {type(cleanup_error).__name__}")
            finally:
                self.connection = None
            raise

    @staticmethod
    def _record(chunk):
        tokens = tokenize(chunk.text)
        return (chunk.chunk_id, chunk.doc_id, chunk.text, str(chunk.metadata.get("source", "")),
                json.dumps(chunk.metadata, ensure_ascii=False, sort_keys=True), len(tokens), Counter(tokens))

    def upsert(self, chunks):
        with self._db_lock:
            return self._upsert_unlocked(chunks)

    def _upsert_unlocked(self, chunks):
        records = [self._record(chunk) for chunk in chunks]
        try:
            with self.connection:
                for chunk_id, doc_id, text, source, metadata, doc_len, frequencies in records:
                    self.connection.execute("DELETE FROM documents WHERE chunk_id=?", (chunk_id,))
                    self.connection.execute("INSERT INTO documents VALUES (?,?,?,?,?,?)", (chunk_id, doc_id, text, source, metadata, doc_len))
                    self.connection.executemany("INSERT INTO postings(term,chunk_id,term_freq) VALUES(?,?,?)",
                        [(term, chunk_id, frequency) for term, frequency in frequencies.items()])
        except sqlite3.Error as exc:
            raise ComponentError(f"BM25 index write failed: {type(exc).__name__}.") from exc

    def replace_all(self, chunks):
        with self._db_lock:
            return self._replace_all_unlocked(chunks)

    def _replace_all_unlocked(self, chunks):
        records = [self._record(chunk) for chunk in chunks]
        try:
            with self.connection:
                self.connection.execute("DELETE FROM postings")
                self.connection.execute("DELETE FROM documents")
                for chunk_id, doc_id, text, source, metadata, doc_len, frequencies in records:
                    self.connection.execute("INSERT INTO documents VALUES(?,?,?,?,?,?)", (chunk_id, doc_id, text, source, metadata, doc_len))
                    self.connection.executemany("INSERT INTO postings(term,chunk_id,term_freq) VALUES(?,?,?)",
                        [(term, chunk_id, frequency) for term, frequency in frequencies.items()])
                self.connection.execute("INSERT INTO sparse_meta(key,value) VALUES('format_version','1') ON CONFLICT(key) DO UPDATE SET value='1'")
        except sqlite3.Error as exc:
            raise ComponentError(f"BM25 index replacement failed: {type(exc).__name__}.") from exc

    def search(self, query: str, top_k: int = 5, metadata_filter: dict | None = None):
        with self._db_lock:
            return self._search_unlocked(query, top_k, metadata_filter)

    def _search_unlocked(self, query: str, top_k: int = 5, metadata_filter: dict | None = None):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        terms = sorted(set(tokenize(query)))
        if not terms:
            return []
        placeholders = ",".join("?" for _ in terms)
        total_docs, total_length = self.connection.execute("SELECT document_count,total_doc_len FROM corpus_stats WHERE id=1").fetchone()
        if not total_docs:
            return []
        avg_len = total_length / total_docs if total_docs else 0.0
        if avg_len <= 0:
            return []
        # Primary-key lookups touch only postings for query terms; document frequency and
        # corpus length are maintained transactionally by SQLite triggers.
        rows = self.connection.execute(f"""
            SELECT d.chunk_id,d.doc_id,d.text,d.source,d.metadata_json,d.doc_len,p.term,p.term_freq,
                   df.document_frequency
            FROM postings p
            JOIN documents d ON d.chunk_id=p.chunk_id
            JOIN term_stats df ON df.term=p.term
            WHERE p.term IN ({placeholders})
            ORDER BY d.chunk_id
        """, terms).fetchall()
        by_chunk = {}
        for chunk_id, doc_id, text, source, metadata_json, doc_len, term, tf, df in rows:
            record = by_chunk.setdefault(chunk_id, {"doc_id": doc_id, "text": text, "source": source,
                "metadata": json.loads(metadata_json), "doc_len": doc_len, "terms": {}})
            record["terms"][term] = (tf, df)
        ranked = []
        for chunk_id, record in by_chunk.items():
            metadata = record["metadata"]
            if metadata_filter and not all(metadata.get(key) == value for key, value in metadata_filter.items()):
                continue
            score = 0.0
            for tf, df in record["terms"].values():
                idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * record["doc_len"] / avg_len)
                score += idf * (tf * (self.k1 + 1.0) / denom)
            if score > 0:
                ranked.append(RetrievedChunk(chunk_id, record["doc_id"], record["text"], score, record["source"], metadata))
        ranked.sort(key=lambda item: (-item.score, item.chunk_id))
        return ranked[:top_k]

    def delete(self, chunk_ids):
        with self._db_lock:
            return self._delete_unlocked(chunk_ids)

    def _delete_unlocked(self, chunk_ids):
        try:
            with self.connection:
                self.connection.executemany("DELETE FROM documents WHERE chunk_id=?", [(str(value),) for value in chunk_ids])
        except sqlite3.Error as exc:
            raise ComponentError(f"BM25 index delete failed: {type(exc).__name__}.") from exc

    def count(self):
        with self._db_lock:
            return self._count_unlocked()

    def _count_unlocked(self):
        return int(self.connection.execute("SELECT document_count FROM corpus_stats WHERE id=1").fetchone()[0])

    def close(self):
        with self._db_lock:
            return self._close_unlocked()

    def _close_unlocked(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
