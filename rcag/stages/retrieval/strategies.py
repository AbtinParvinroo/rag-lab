import re
import math
from dataclasses import replace
from rcag.core import RetrievedChunk

class LexicalReranker:
    """Deterministic Okapi BM25 reranker over the candidate set; not a neural cross-encoder.

    Corpus statistics come from the supplied candidates: inverse document
    frequency rewards discriminative query terms, ``k1`` saturates repeated term
    occurrences, and ``b`` normalizes by document length so long passages no
    longer dominate by raw term count alone.
    """
    capabilities = frozenset({"reranking", "local", "deterministic", "bm25"})

    def __init__(self, query_weight: float = 1.0, k1: float = 1.5, b: float = 0.75):
        if isinstance(query_weight, bool) or not isinstance(query_weight, (int, float)) or not math.isfinite(query_weight) or query_weight <= 0:
            raise ValueError("query_weight must be a positive finite number.")
        if isinstance(k1, bool) or not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be a positive finite number.")
        if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be a finite number between 0 and 1.")
        self.query_weight = float(query_weight)
        self.k1 = float(k1)
        self.b = float(b)

    def rerank(self, query: str, candidates, top_k: int | None = None):
        from collections import Counter
        from rcag.stages.retrieval.textnorm import tokenize
        items = list(candidates)
        if not items:
            return []
        query_counts = Counter(tokenize(query))
        term_counts = [Counter(tokenize(item.text)) for item in items]
        lengths = [sum(counts.values()) for counts in term_counts]
        total = len(items)
        average_length = sum(lengths) / total if total else 0.0
        document_frequency = Counter(term for counts in term_counts for term in counts)
        scored = []
        for index, item in enumerate(items):
            score = 0.0
            if average_length > 0 and query_counts:
                length_norm = self.k1 * (1 - self.b + self.b * lengths[index] / average_length)
                for term, query_frequency in query_counts.items():
                    tf = term_counts[index].get(term, 0)
                    if not tf:
                        continue
                    df = document_frequency.get(term, 0)
                    idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                    score += query_frequency * idf * (tf * (self.k1 + 1)) / (tf + length_norm)
            scored.append((self.query_weight * score, item))
        scored.sort(key=lambda pair: (-pair[0], -pair[1].score, pair[1].chunk_id))
        output = [replace(item, score=float(score)) for score, item in scored]
        return output[:top_k] if top_k is not None else output

class ContextAssembler:
    """Rank-ordered, deduplicated context with character fallback and optional token limits.

    Token accounting is enabled only when a tokenizer encoding is explicitly configured.
    The stable chunk ID is included as a citation handle; this does not verify factual support.
    """
    def __init__(self, max_chars: int = 24000, separator: str = "\n\n", max_tokens: int | None = None, tokenizer_encoding: str | None = None):
        if max_chars < 1 or (max_tokens is not None and max_tokens < 1):
            raise ValueError("Context character/token budgets must be positive.")
        if (max_tokens is None) != (tokenizer_encoding is None):
            raise ValueError("max_tokens and tokenizer_encoding must be configured together.")
        self.max_chars = max_chars
        self.separator = separator
        self.max_tokens = max_tokens
        self.encoding = None
        if tokenizer_encoding:
            try:
                import tiktoken
            except ImportError as exc:
                from rcag.core import ComponentError
                raise ComponentError("Token-aware context assembly requires the optional 'tiktoken' dependency; install rcag[tokenizer].") from exc
            try:
                self.encoding = tiktoken.get_encoding(tokenizer_encoding)
            except Exception as exc:
                from rcag.core import ConfigurationError
                raise ConfigurationError(f"Unknown tokenizer encoding '{tokenizer_encoding}'.") from exc

    def _fits(self, value: str) -> bool:
        if len(value) > self.max_chars:
            return False
        return self.encoding is None or len(self.encoding.encode(value)) <= self.max_tokens

    def assemble(self, chunks):
        parts = []
        sources = []
        seen = set()
        for item in chunks:
            if item.chunk_id in seen:
                continue
            seen.add(item.chunk_id)
            prefix = f"[Source: {item.source} | Chunk: {item.chunk_id}]\n"
            full_part = prefix + item.text
            candidate = self.separator.join(parts + [full_part])
            if self._fits(candidate):
                parts.append(full_part)
                sources.append(item)
                continue
            current = self.separator.join(parts)
            separator = self.separator if parts else ""
            prefix_part = separator + prefix
            if not self._fits(current + prefix_part):
                break
            low, high = 0, len(item.text)
            best = ""
            while low <= high:
                mid = (low + high) // 2
                candidate_part = prefix + item.text[:mid]
                candidate_context = self.separator.join(parts + [candidate_part])
                if self._fits(candidate_context):
                    best = candidate_part
                    low = mid + 1
                else:
                    high = mid - 1
            if len(best) > len(prefix):
                parts.append(best)
                sources.append(item)
            break
        return self.separator.join(parts), sources


class CrossEncoderReranker:
    """Optional neural cross-encoder reranker backed by sentence-transformers.

    Scores query/document pairs with the configured model; unlike LexicalReranker,
    this is a neural reranking stage and requires model weights to be available.
    """
    capabilities = frozenset({"reranking", "neural", "cross_encoder"})

    def __init__(self, model_name: str, device: str = "cpu", batch_size: int = 16):
        if not model_name or not model_name.strip() or batch_size < 1:
            raise ValueError("model_name and positive batch_size are required.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string.")
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            from rcag.core import ComponentError
            raise ComponentError("CrossEncoderReranker requires the optional 'sentence-transformers' dependency; install rcag[rerank].") from exc
        self.model_name = model_name
        self.batch_size = int(batch_size)
        try:
            self.model = CrossEncoder(model_name, device=device)
        except Exception as exc:
            from rcag.core import ComponentError
            raise ComponentError(f"Failed to load cross-encoder model '{model_name}': {type(exc).__name__}.") from exc

    def rerank(self, query: str, candidates, top_k: int | None = None):
        from rcag.core import ComponentError
        if not candidates:
            return []
        pairs = [(query, item.text) for item in candidates]
        try:
            scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
            scores = [float(score) for score in scores]
        except Exception as exc:
            raise ComponentError(f"Cross-encoder reranking failed: {type(exc).__name__}.") from exc
        if len(scores) != len(candidates) or not all(math.isfinite(score) for score in scores):
            raise ComponentError("Cross-encoder returned invalid scores.")
        output = [replace(item, score=score) for item, score in zip(candidates, scores)]
        output.sort(key=lambda item: (-item.score, item.chunk_id))
        return output[:top_k] if top_k is not None else output


class DenseRetrievalStrategy:
    """Select a validated, stable dense candidate ranking."""
    capabilities = frozenset({"retrieval_strategy", "dense", "deterministic"})

    def combine(self, dense, sparse=(), *, top_k=5, candidate_k=10, rrf_k=60, reranker_enabled=False):
        from rcag.core import ComponentError, ConfigurationError
        if not isinstance(dense, (list, tuple)) or not all(isinstance(item, RetrievedChunk) for item in dense):
            raise ComponentError("Dense retrieval candidates must be a sequence of RetrievedChunk objects")
        if type(top_k) is not int or not 1 <= top_k <= 1000:
            raise ConfigurationError("top_k must be in 1..1000")
        if type(candidate_k) is not int or not 1 <= candidate_k <= 1000:
            raise ConfigurationError("candidate_k must be in 1..1000")
        unique, seen = [], set()
        for item in dense:
            if item.chunk_id not in seen:
                unique.append(item)
                seen.add(item.chunk_id)
        return unique if reranker_enabled else unique[:top_k]


class HybridRetrievalStrategy:
    """Reciprocal-rank fusion of dense and sparse candidate lists."""
    capabilities = frozenset({"retrieval_strategy", "dense_sparse_fusion", "rrf", "deterministic"})
    def __init__(self, rrf_k=60):
        if not isinstance(rrf_k, int) or isinstance(rrf_k, bool) or rrf_k < 1:
            raise ValueError("rrf_k must be a positive integer.")
        self.rrf_k = rrf_k

    def combine(self, dense, sparse=(), *, top_k=5, candidate_k=10, rrf_k=None, reranker_enabled=False):
        from rcag.core import ComponentError, ConfigurationError
        if not isinstance(dense, (list, tuple)) or not isinstance(sparse, (list, tuple)):
            raise ComponentError("Hybrid retrieval requires dense and sparse candidate sequences.")
        if not all(isinstance(item, RetrievedChunk) for item in (*dense, *sparse)):
            raise ComponentError("Hybrid retrieval candidates must be RetrievedChunk objects.")
        k = self.rrf_k if rrf_k is None else rrf_k
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("rrf_k must be a positive integer.")
        if type(top_k) is not int or not 1 <= top_k <= 1000:
            raise ConfigurationError("top_k must be in 1..1000")
        if type(candidate_k) is not int or not 1 <= candidate_k <= 1000:
            raise ConfigurationError("candidate_k must be in 1..1000")
        scores = {}
        objects = {}
        # Rank each chunk once per retriever. Duplicate IDs in one provider's
        # response must not artificially improve a candidate's fusion score.
        for ranking in (dense, sparse):
            seen_in_ranking = set()
            rank = 0
            for item in ranking:
                if item.chunk_id in seen_in_ranking:
                    continue
                seen_in_ranking.add(item.chunk_id)
                rank += 1
                scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
                objects[item.chunk_id] = item
        fused_ids = sorted(scores, key=lambda key: (-scores[key], key))[:candidate_k]
        fused = [replace(objects[key], score=scores[key]) for key in fused_ids]
        # Without a downstream reranker, return the requested top_k results.
        # With a reranker, keep the wider candidate pool for reranking.
        return fused if reranker_enabled else fused[:top_k]
