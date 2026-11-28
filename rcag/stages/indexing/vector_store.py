import json
import math
import sqlite3
import threading
from pathlib import Path
from rcag.core import Chunk, RetrievedChunk, ComponentError

class SQLiteVectorStore:
    """Persistent local store with explicit vector-dimension checks and metadata filtering."""
    def __init__(self, path: str, vector_dim: int | None = None):
        self.path = str(Path(path).expanduser())
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            self.connection.execute("CREATE TABLE IF NOT EXISTS chunks (chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, text TEXT NOT NULL, source TEXT NOT NULL, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL, metadata_json TEXT NOT NULL, vector_json TEXT NOT NULL, vector_dim INTEGER NOT NULL)")
            self.connection.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id)")
            self.connection.commit()
            self.vector_dim = vector_dim
            row = self.connection.execute("SELECT DISTINCT vector_dim FROM chunks LIMIT 2").fetchall()
            if len(row) > 1:
                raise ComponentError("Store contains inconsistent vector dimensions.")
            if row:
                if vector_dim is not None and row[0][0] != vector_dim:
                    raise ComponentError(f"Stored vector dimension {row[0][0]} does not match configured dimension {vector_dim}.")
                self.vector_dim = row[0][0]

        except BaseException as original_error:
            try:
                self.connection.close()
            except Exception as cleanup_error:
                if hasattr(original_error, "add_note"):
                    original_error.add_note(f"SQLite connection cleanup also failed: {type(cleanup_error).__name__}")
            finally:
                self.connection = None
            raise

    def upsert(self, chunks, vectors):
        with self._db_lock:
            return self._upsert_unlocked(chunks, vectors)

    def _upsert_unlocked(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ.")
        if not chunks:
            return
        dims = {len(vector) for vector in vectors}
        if len(dims) != 1:
            raise ComponentError("Batch contains inconsistent vector dimensions.")
        dim = dims.pop()
        if self.vector_dim is not None and dim != self.vector_dim:
            raise ComponentError(f"Vector dimension mismatch: expected {self.vector_dim}, received {dim}.")
        if any(not all(math.isfinite(float(value)) for value in vector) for vector in vectors):
            raise ComponentError("Vectors must contain only finite numeric values.")
        records = []
        for chunk, vector in zip(chunks, vectors):
            records.append((chunk.chunk_id, chunk.doc_id, chunk.text, str(chunk.metadata.get("source", "")), chunk.start_offset, chunk.end_offset, json.dumps(chunk.metadata, ensure_ascii=False), json.dumps(vector), dim))
        try:
            with self.connection:
                self.connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(chunk_id) DO UPDATE SET doc_id=excluded.doc_id, text=excluded.text, source=excluded.source, start_offset=excluded.start_offset, end_offset=excluded.end_offset, metadata_json=excluded.metadata_json, vector_json=excluded.vector_json, vector_dim=excluded.vector_dim", records)
        except sqlite3.Error as exc:
            raise ComponentError(f"SQLite vector write failed: {type(exc).__name__}") from exc
        self.vector_dim = dim

    def replace_all(self, chunks, vectors):
        with self._db_lock:
            return self._replace_all_unlocked(chunks, vectors)

    def _replace_all_unlocked(self, chunks, vectors):
        """Atomically replace the indexed corpus, allowing a new vector dimension."""
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ.")
        if not chunks:
            with self.connection:
                self.connection.execute("DELETE FROM chunks")
            self.vector_dim = None
            return
        dims = {len(vector) for vector in vectors}
        if len(dims) != 1:
            raise ComponentError("Batch contains inconsistent vector dimensions.")
        dim = dims.pop()
        if dim < 1 or any(not all(math.isfinite(float(value)) for value in vector) for vector in vectors):
            raise ComponentError("Vectors must have a positive dimension and contain only finite numeric values.")
        records = [(chunk.chunk_id, chunk.doc_id, chunk.text, str(chunk.metadata.get("source", "")), chunk.start_offset, chunk.end_offset, json.dumps(chunk.metadata, ensure_ascii=False), json.dumps(vector), dim) for chunk, vector in zip(chunks, vectors)]
        try:
            with self.connection:
                self.connection.execute("DELETE FROM chunks")
                self.connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(chunk_id) DO UPDATE SET doc_id=excluded.doc_id, text=excluded.text, source=excluded.source, start_offset=excluded.start_offset, end_offset=excluded.end_offset, metadata_json=excluded.metadata_json, vector_json=excluded.vector_json, vector_dim=excluded.vector_dim", records)
        except sqlite3.Error as exc:
            raise ComponentError(f"SQLite corpus replacement failed: {type(exc).__name__}") from exc
        self.vector_dim = dim

    def search(self, query_vector, top_k=5, metadata_filter=None, min_score=0.0):
        with self._db_lock:
            return self._search_unlocked(query_vector, top_k, metadata_filter, min_score)

    def _search_unlocked(self, query_vector, top_k=5, metadata_filter=None, min_score=0.0):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if self.vector_dim is not None and len(query_vector) != self.vector_dim:
            raise ComponentError(f"Query vector dimension mismatch: expected {self.vector_dim}, received {len(query_vector)}.")
        if not all(math.isfinite(float(value)) for value in query_vector):
            raise ComponentError("Query vector must contain finite numeric values.")
        query_norm = math.sqrt(sum(float(v) ** 2 for v in query_vector))
        if query_norm == 0:
            return []
        rows = self.connection.execute("SELECT chunk_id, doc_id, text, source, metadata_json, vector_json FROM chunks").fetchall()
        matches = []
        for chunk_id, doc_id, text, source, metadata_json, vector_json in rows:
            metadata = json.loads(metadata_json)
            if metadata_filter and not all(metadata.get(key) == value for key, value in metadata_filter.items()):
                continue
            vector = json.loads(vector_json)
            if len(vector) != len(query_vector):
                raise ComponentError(f"Stored vector dimension mismatch for chunk '{chunk_id}'.")
            norm = math.sqrt(sum(value * value for value in vector))
            score = sum(a * b for a, b in zip(query_vector, vector)) / (query_norm * norm) if norm else 0.0
            if score >= min_score:
                matches.append(RetrievedChunk(chunk_id, doc_id, text, score, source, metadata))
        matches.sort(key=lambda item: (-item.score, item.chunk_id))
        return matches[:top_k]

    def delete(self, chunk_ids):
        with self._db_lock:
            return self._delete_unlocked(chunk_ids)

    def _delete_unlocked(self, chunk_ids):
        with self.connection:
            self.connection.executemany("DELETE FROM chunks WHERE chunk_id = ?", [(value,) for value in chunk_ids])

    def count(self):
        with self._db_lock:
            return self._count_unlocked()

    def _count_unlocked(self):
        return self.connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    def close(self):
        with self._db_lock:
            return self._close_unlocked()

    def _close_unlocked(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

class FaissVectorStore:
    """Optional FAISS exact inner-product index persisted alongside JSON metadata.

    Intended for small/medium local corpora; upsert rebuilds the flat index atomically.
    """
    def __init__(self, path: str, vector_dim: int):
        try:
            import faiss
        except ImportError as exc:
            raise ComponentError("FaissVectorStore requires the 'faiss-cpu' optional dependency.") from exc
        if vector_dim < 1:
            raise ValueError("vector_dim must be positive.")
        self.faiss = faiss
        self.path = str(Path(path).expanduser())
        self.vector_dim = vector_dim
        self.meta_path = self.path + ".json"
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.records = {}
        self.vectors = {}
        if Path(self.meta_path).exists():
            try:
                payload = json.loads(Path(self.meta_path).read_text(encoding="utf-8"))
                if payload["vector_dim"] != vector_dim:
                    raise ComponentError("Persisted FAISS dimension does not match configured dimension.")
                self.records = payload["records"]
                self.vectors = {key: value for key, value in payload["vectors"].items()}
                if not isinstance(self.records, dict) or set(self.records) != set(self.vectors):
                    raise ComponentError("Persisted FAISS records and vectors do not match.")
                for key, record in self.records.items():
                    if not isinstance(record, dict) or record.get("chunk_id") != key or not isinstance(record.get("metadata"), dict):
                        raise ComponentError("Persisted FAISS metadata record is invalid.")
                    vector = self.vectors[key]
                    if not isinstance(vector, list) or len(vector) != vector_dim or not all(math.isfinite(float(value)) for value in vector):
                        raise ComponentError("Persisted FAISS vector is invalid.")
            except ComponentError:
                raise
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ComponentError("Persisted FAISS metadata is invalid.") from exc
        self._rebuild()

    def _rebuild(self):
        self.index = self.faiss.IndexFlatIP(self.vector_dim)
        self.ids = sorted(self.records)
        if self.ids:
            import numpy as np
            matrix = np.asarray([self.vectors[key] for key in self.ids], dtype="float32")
            if matrix.shape != (len(self.ids), self.vector_dim) or not np.isfinite(matrix).all():
                raise ComponentError("Persisted FAISS vectors have inconsistent dimensions or non-finite values.")
            self.index.add(matrix)

    def _persist(self):
        import os
        import tempfile
        target = Path(self.meta_path)
        index_target = Path(self.path)
        metadata_fd, metadata_temp = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=str(target.parent))
        index_fd, index_temp = tempfile.mkstemp(prefix=index_target.name + ".", suffix=".tmp", dir=str(index_target.parent))
        os.close(index_fd)
        try:
            with os.fdopen(metadata_fd, "w", encoding="utf-8") as handle:
                json.dump({"vector_dim": self.vector_dim, "records": self.records, "vectors": self.vectors}, handle, ensure_ascii=False)
                handle.flush()
                os.fsync(handle.fileno())
            # The FAISS file is a derived artifact; JSON metadata is the commit record
            # because reopen can rebuild the index from its vector snapshot.
            self.faiss.write_index(self.index, index_temp)
            os.replace(index_temp, index_target)
            os.replace(metadata_temp, target)
        finally:
            for temporary in (metadata_temp, index_temp):
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def upsert(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ.")
        updated_records = dict(self.records)
        updated_vectors = dict(self.vectors)
        for chunk, vector in zip(chunks, vectors):
            values = [float(value) for value in vector]
            if len(values) != self.vector_dim or not all(math.isfinite(value) for value in values):
                raise ComponentError("FAISS vector dimension or value validation failed.")
            updated_records[chunk.chunk_id] = {"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id, "text": chunk.text, "source": str(chunk.metadata.get("source", "")), "start_offset": chunk.start_offset, "end_offset": chunk.end_offset, "metadata": chunk.metadata}
            updated_vectors[chunk.chunk_id] = values
        old_records, old_vectors = self.records, self.vectors
        self.records, self.vectors = updated_records, updated_vectors
        try:
            self._rebuild()
            self._persist()
        except Exception:
            self.records, self.vectors = old_records, old_vectors
            self._rebuild()
            raise

    def replace_all(self, chunks, vectors):
        old_records, old_vectors = self.records, self.vectors
        self.records, self.vectors = {}, {}
        try:
            self.upsert(chunks, vectors)
        except Exception:
            self.records, self.vectors = old_records, old_vectors
            self._rebuild()
            raise

    def search(self, query_vector, top_k=5, metadata_filter=None, min_score=0.0):
        if len(query_vector) != self.vector_dim:
            raise ComponentError(f"Query vector dimension mismatch: expected {self.vector_dim}, received {len(query_vector)}.")
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        import numpy as np
        query = np.asarray([query_vector], dtype="float32")
        if not np.isfinite(query).all():
            raise ComponentError("Query vector must contain finite numeric values.")
        if not self.ids:
            return []
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        query /= norm
        candidate_limit = min(len(self.ids), max(top_k * 4, top_k))
        results = []
        while True:
            scores, indexes = self.index.search(query, candidate_limit)
            results = []
            for score, index in zip(scores[0], indexes[0]):
                if index < 0 or float(score) < min_score:
                    continue
                record = self.records[self.ids[int(index)]]
                metadata = record["metadata"]
                if metadata_filter and not all(metadata.get(key) == value for key, value in metadata_filter.items()):
                    continue
                results.append(RetrievedChunk(record["chunk_id"], record["doc_id"], record["text"], float(score), record["source"], metadata))
            if len(results) >= top_k or candidate_limit >= len(self.ids):
                break
            candidate_limit = min(len(self.ids), candidate_limit * 2)
        return sorted(results, key=lambda item: (-item.score, item.chunk_id))[:top_k]

    def count(self):
        return len(self.records)

    def delete(self, chunk_ids):
        for chunk_id in chunk_ids:
            self.records.pop(chunk_id, None)
            self.vectors.pop(chunk_id, None)
        self._rebuild()
        self._persist()

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class QdrantVectorStore:
    """Optional Qdrant dense store. Supports local persistent mode or a Qdrant service.

    For pipeline generation builds, RCAG assigns a generation-specific collection so
    the active manifest switches generations without overwriting the old collection.
    """
    capabilities = frozenset({"persistence", "dense_search", "metadata_filter", "upsert", "delete", "service_backed"})

    def __init__(self, path: str, vector_dim: int, collection: str = "rcag", url: str | None = None,
                 api_key_env: str | None = None, timeout: float = 30.0):
        import os
        from urllib.parse import urlsplit
        if not isinstance(vector_dim, int) or isinstance(vector_dim, bool) or vector_dim < 1 or not isinstance(collection, str) or not collection.strip():
            raise ValueError("Qdrant vector_dim and collection must be valid.")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Qdrant timeout must be positive.")
        if url is not None:
            parsed_url = urlsplit(url) if isinstance(url, str) else None
            if parsed_url is None or parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname or parsed_url.username or parsed_url.password or parsed_url.query or parsed_url.fragment:
                raise ValueError("Qdrant url must be a valid HTTP(S) endpoint without credentials, query, or fragment.")
        if api_key_env is not None and (not isinstance(api_key_env, str) or not api_key_env.strip()):
            raise ValueError("api_key_env must be a non-empty environment variable name or null.")
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as exc:
            raise ComponentError("QdrantVectorStore requires the optional 'qdrant-client' dependency; install rcag[qdrant].") from exc
        self.models = models
        self.vector_dim = int(vector_dim)
        self.collection = collection
        self.path = str(Path(path).expanduser())
        self.url = url
        api_key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not api_key:
            raise ComponentError(f"Required Qdrant API key environment variable '{api_key_env}' is not set.")
        try:
            if url:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=float(timeout))
            else:
                Path(self.path).mkdir(parents=True, exist_ok=True)
                self.client = QdrantClient(path=self.path, timeout=float(timeout))
            if self.client.collection_exists(collection):
                info = self.client.get_collection(collection)
                size = getattr(info.config.params.vectors, "size", None)
                if size is not None and int(size) != self.vector_dim:
                    raise ComponentError("Existing Qdrant collection has a different vector dimension.")
            else:
                self.client.create_collection(collection_name=collection, vectors_config=models.VectorParams(size=self.vector_dim, distance=models.Distance.COSINE))
        except ComponentError:
            if hasattr(self, "client"):
                try:
                    self.client.close()
                except Exception:
                    pass
            raise
        except Exception as exc:
            if hasattr(self, "client"):
                try:
                    self.client.close()
                except Exception:
                    pass
            raise ComponentError(f"Unable to initialize Qdrant collection '{collection}': {type(exc).__name__}.") from exc

    @staticmethod
    def _point_id(chunk_id):
        import uuid
        return str(uuid.uuid5(uuid.NAMESPACE_URL, "rcag:" + str(chunk_id)))

    def upsert(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ.")
        points = []
        for chunk, vector in zip(chunks, vectors):
            values = [float(value) for value in vector]
            if len(values) != self.vector_dim or not all(math.isfinite(value) for value in values):
                raise ComponentError("Qdrant vector dimension or value validation failed.")
            points.append(self.models.PointStruct(id=self._point_id(chunk.chunk_id), vector=values, payload={
                "chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id, "text": chunk.text,
                "source": str(chunk.metadata.get("source", "")), "start_offset": chunk.start_offset,
                "end_offset": chunk.end_offset, "metadata": chunk.metadata,
            }))
        if points:
            try:
                self.client.upsert(collection_name=self.collection, points=points, wait=True)
            except Exception as exc:
                raise ComponentError(f"Qdrant upsert failed: {type(exc).__name__}.") from exc

    def replace_all(self, chunks, vectors):
        if len(chunks) != len(vectors):
            raise ValueError("Chunk and vector counts differ.")
        try:
            self.client.delete_collection(self.collection)
            self.client.create_collection(collection_name=self.collection, vectors_config=self.models.VectorParams(size=self.vector_dim, distance=self.models.Distance.COSINE))
        except Exception as exc:
            raise ComponentError(f"Qdrant collection reset failed: {type(exc).__name__}.") from exc
        self.upsert(chunks, vectors)

    def search(self, query_vector, top_k=5, metadata_filter=None, min_score=0.0):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        if len(query_vector) != self.vector_dim:
            raise ComponentError(f"Query vector dimension mismatch: expected {self.vector_dim}, received {len(query_vector)}.")
        if not all(math.isfinite(float(value)) for value in query_vector):
            raise ComponentError("Query vector must contain finite numeric values.")
        if not any(float(value) != 0.0 for value in query_vector):
            return []
        query_filter = None
        if metadata_filter:
            conditions = [self.models.FieldCondition(key=f"metadata.{key}", match=self.models.MatchValue(value=value)) for key, value in metadata_filter.items()]
            query_filter = self.models.Filter(must=conditions)
        try:
            response = self.client.query_points(collection_name=self.collection, query=[float(value) for value in query_vector], query_filter=query_filter, limit=top_k, with_payload=True, score_threshold=min_score)
            points = response.points
        except Exception as exc:
            raise ComponentError(f"Qdrant query failed: {type(exc).__name__}.") from exc
        results = []
        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            results.append(RetrievedChunk(payload.get("chunk_id", str(point.id)), payload.get("doc_id", ""), payload.get("text", ""), float(point.score or 0.0), payload.get("source", ""), metadata))
        return sorted(results, key=lambda item: (-item.score, item.chunk_id))

    def delete(self, chunk_ids):
        ids = [self._point_id(value) for value in chunk_ids]
        if ids:
            try:
                self.client.delete(collection_name=self.collection, points_selector=self.models.PointIdsList(points=ids), wait=True)
            except Exception as exc:
                raise ComponentError(f"Qdrant delete failed: {type(exc).__name__}.") from exc

    def count(self):
        try:
            return int(self.client.count(collection_name=self.collection, exact=True).count)
        except Exception as exc:
            raise ComponentError(f"Qdrant count failed: {type(exc).__name__}.") from exc

    def close(self):
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
