"""RAPTOR-style recursive clustering and summarization tree.

This implementation is intentionally explicit about its limits: it implements
recursive embedding-based clustering and summaries, but is not claimed to be a
bit-for-bit reproduction of the RAPTOR paper or its evaluation setup.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Callable, Sequence

from rcag.core import Chunk, ComponentError, ConfigurationError, Document
from rcag.stages.chunking.recursive import RecursiveChunker

_TOKEN = re.compile(r"\w+", flags=re.UNICODE)
_SENTENCE = re.compile(r"(?<=[.!?؟。！？])\s+|\n{2,}")


def _cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    norm_left = math.sqrt(sum(a * a for a in left))
    norm_right = math.sqrt(sum(b * b for b in right))
    return dot / (norm_left * norm_right) if norm_left and norm_right else 0.0


def _centroid(vectors: Sequence[Sequence[float]]) -> tuple[float, ...]:
    if not vectors:
        return ()
    dimension = len(vectors[0])
    return tuple(sum(vector[i] for vector in vectors) / len(vectors) for i in range(dimension))


def _extractive_summary(texts: Sequence[str], max_chars: int) -> str:
    """Select representative source sentences without pretending to be abstractive."""
    sentences: list[str] = []
    for text in texts:
        sentences.extend(part.strip() for part in _SENTENCE.split(text) if part.strip())
    if not sentences:
        return " ".join(texts)[:max_chars].strip()
    frequencies = Counter(token.casefold() for sentence in sentences for token in _TOKEN.findall(sentence)
                          if len(token) > 1)
    ranked = []
    for index, sentence in enumerate(sentences):
        tokens = [token.casefold() for token in _TOKEN.findall(sentence) if len(token) > 1]
        score = sum(frequencies[token] for token in tokens) / max(1, len(tokens))
        ranked.append((score, -index, sentence))
    selected: list[str] = []
    current_length = 0
    for _, _, sentence in sorted(ranked, reverse=True):
        extra = len(sentence) + (1 if selected else 0)
        if current_length + extra > max_chars:
            continue
        selected.append(sentence)
        current_length += extra
        if current_length >= max_chars * 0.8:
            break
    # Restore source order after selecting representative sentences.
    selected_set = set(selected)
    ordered = [sentence for sentence in sentences if sentence in selected_set]
    summary = " ".join(ordered).strip()
    if not summary:
        summary = " ".join(texts).strip()[:max_chars].rstrip()
    return summary[:max_chars].rstrip()


class RaptorTreeBuilder:
    """Build leaf chunks plus recursively clustered summary nodes.

    `embedder.embed_batch` is required. A trusted `summarizer(text) -> str` may
    be supplied; otherwise an extractive summary is used and recorded in node
    metadata. Every summary node carries child IDs and an enclosing source-span
    envelope, not fabricated character offsets into the summary text.
    """

    capabilities = frozenset({"tree_processing", "recursive_clustering", "summarization",
                              "provenance", "deterministic_structure"})

    def __init__(self, embedder, *, summarizer: Callable[[str], str] | None = None,
                 chunk_size: int = 900, overlap: int = 100, max_cluster_size: int = 4,
                 max_depth: int = 4, summary_max_chars: int = 1200,
                 require_abstractive: bool = False):
        if not callable(getattr(embedder, "embed_batch", None)):
            raise ConfigurationError("RAPTOR-style tree requires an injected embedder with embed_batch")
        if type(chunk_size) is not int or not 64 <= chunk_size <= 10000:
            raise ConfigurationError("chunk_size must be an integer in 64..10000")
        if type(overlap) is not int or overlap < 0 or overlap >= chunk_size:
            raise ConfigurationError("overlap must be non-negative and smaller than chunk_size")
        if type(max_cluster_size) is not int or not 2 <= max_cluster_size <= 32:
            raise ConfigurationError("max_cluster_size must be in 2..32")
        if type(max_depth) is not int or not 1 <= max_depth <= 8:
            raise ConfigurationError("max_depth must be in 1..8")
        if type(summary_max_chars) is not int or not 100 <= summary_max_chars <= 8000:
            raise ConfigurationError("summary_max_chars must be in 100..8000")
        if type(require_abstractive) is not bool:
            raise ConfigurationError("require_abstractive must be a boolean")
        if summarizer is not None and not callable(summarizer):
            raise ConfigurationError("summarizer must be callable")
        if require_abstractive and summarizer is None:
            raise ConfigurationError("require_abstractive needs an injected trusted summarizer")
        self.embedder = embedder
        self.summarizer = summarizer
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.max_cluster_size = max_cluster_size
        self.max_depth = max_depth
        self.summary_max_chars = summary_max_chars
        self.require_abstractive = require_abstractive

    def _embed(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        try:
            raw = self.embedder.embed_batch(list(texts))
        except Exception as exc:
            raise ComponentError(f"Tree embedding failed: {type(exc).__name__}") from exc
        if not isinstance(raw, (list, tuple)) or len(raw) != len(texts):
            raise ComponentError("Tree embedder output count mismatch")
        vectors = []
        dimension = None
        for vector in raw:
            if not isinstance(vector, (list, tuple)) or not vector:
                raise ComponentError("Tree embedder returned an empty or invalid vector")
            if dimension is None:
                dimension = len(vector)
            if len(vector) != dimension or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) for v in vector):
                raise ComponentError("Tree embedder returned inconsistent or non-finite vectors")
            vectors.append(tuple(float(v) for v in vector))
        return vectors

    @staticmethod
    def _split(vectors: Sequence[Sequence[float]]) -> tuple[list[int], list[int]]:
        """Deterministic two-means split with a stable midpoint fallback."""
        count = len(vectors)
        if count < 2:
            return list(range(count)), []
        first = 0
        second = max(range(1, count), key=lambda i: (_cosine(vectors[first], vectors[i]) * -1, -i))
        if _cosine(vectors[first], vectors[second]) > 0.999999:
            midpoint = count // 2
            return list(range(midpoint)), list(range(midpoint, count))
        centers = [vectors[first], vectors[second]]
        labels = [0] * count
        for _ in range(8):
            next_labels = []
            for index, vector in enumerate(vectors):
                left, right = _cosine(vector, centers[0]), _cosine(vector, centers[1])
                next_labels.append(0 if left > right else 1 if right > left else index % 2)
            if len(set(next_labels)) < 2:
                midpoint = count // 2
                return list(range(midpoint)), list(range(midpoint, count))
            labels = next_labels
            centers = [_centroid([vectors[i] for i in range(count) if labels[i] == group]) for group in (0, 1)]
        left = [i for i, label in enumerate(labels) if label == 0]
        right = [i for i, label in enumerate(labels) if label == 1]
        if not left or not right:
            midpoint = count // 2
            return list(range(midpoint)), list(range(midpoint, count))
        return left, right

    def _summary(self, texts: Sequence[str]) -> tuple[str, str]:
        combined = "\n\n---\n\n".join(texts)
        if self.summarizer is not None:
            try:
                value = self.summarizer(combined)
            except Exception as exc:
                raise ComponentError(f"Tree summarization failed: {type(exc).__name__}") from exc
            if not isinstance(value, str) or not value.strip():
                raise ComponentError("Tree summarizer returned an empty/non-text summary")
            return value.strip()[:self.summary_max_chars], "abstractive_trusted_summarizer"
        if self.require_abstractive:
            raise ConfigurationError("An abstractive summarizer is required but none was provided")
        return _extractive_summary(texts, self.summary_max_chars), "extractive_heuristic"

    def build_document(self, document: Document) -> list[Chunk]:
        leaves = RecursiveChunker(self.chunk_size, self.overlap).chunk(document)
        if not leaves:
            return []
        vectors = self._embed([leaf.text for leaf in leaves])
        output: list[Chunk] = list(leaves)
        for leaf in leaves:
            leaf.metadata.update({"tree_method": "raptor_style_recursive_clustering", "node_type": "leaf", "tree_depth": 0})

        def summarize_group(items: list[tuple[Chunk, tuple[float, ...]]], depth: int) -> tuple[Chunk, tuple[float, ...]]:
            if len(items) == 1:
                return items[0]
            summary_text, summary_method = self._summary([item.text for item, _ in items])
            child_ids = [item.chunk_id for item, _ in items]
            start_offset = min(item.start_offset for item, _ in items)
            end_offset = max(item.end_offset for item, _ in items)
            stable_material = "|".join([document.doc_id, str(depth), *child_ids, summary_text])
            chunk_id = hashlib.sha256(("rcag-raptor-v1:" + stable_material).encode("utf-8")).hexdigest()
            metadata = {**document.metadata, "source": document.source,
                        "tree_method": "raptor_style_recursive_clustering", "node_type": "summary",
                        "tree_depth": depth, "child_chunk_ids": child_ids,
                        "leaf_chunk_ids": sorted({leaf_id for item, _ in items
                                                   for leaf_id in (item.metadata.get("leaf_chunk_ids") or
                                                                   ([item.chunk_id] if item.metadata.get("node_type") == "leaf" else []))}),
                        "summary_method": summary_method,
                        "offset_semantics": "enclosing_source_span_not_summary_text_offsets"}
            summary = Chunk(chunk_id, document.doc_id, summary_text, start_offset, end_offset, metadata)
            vector = _centroid([value for _, value in items])
            output.append(summary)
            return summary, vector

        def recurse(items: list[tuple[Chunk, tuple[float, ...]]], depth: int) -> tuple[Chunk, tuple[float, ...]]:
            if len(items) <= self.max_cluster_size or depth >= self.max_depth:
                return summarize_group(items, depth + 1)
            left_indices, right_indices = self._split([vector for _, vector in items])
            left = recurse([items[i] for i in left_indices], depth + 1)
            right = recurse([items[i] for i in right_indices], depth + 1)
            return summarize_group([left, right], depth + 1)

        if len(leaves) > 1:
            recurse(list(zip(leaves, vectors)), 0)
        return output

    def build(self, documents: Sequence[Document]) -> list[Chunk]:
        result: list[Chunk] = []
        for document in documents:
            if not isinstance(document, Document):
                raise ConfigurationError("RAPTOR tree input must contain Document objects")
            result.extend(self.build_document(document))
        return result
