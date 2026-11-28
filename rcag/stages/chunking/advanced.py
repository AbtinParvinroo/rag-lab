"""Deterministic structure-aware chunkers with stable provenance."""
from __future__ import annotations
import hashlib
import re
from rcag.core import Chunk, Document, ConfigurationError

_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|\n{2,}")
_HEADING = re.compile(r"^#{1,6}\s+.+$|^.{1,120}\n(?:=+|-+)\s*$", re.M)


def _stable_id(doc_id: str, start: int, end: int, method: str) -> str:
    return hashlib.sha256(f"{method}:{doc_id}:{start}:{end}".encode("utf-8")).hexdigest()


class SentenceAwareChunker:
    """Groups sentence spans under a character budget; this is not embedding-based semantic chunking."""
    def __init__(self, chunk_size: int = 1000, overlap_sentences: int = 1):
        if type(chunk_size) is not int or chunk_size < 1:
            raise ConfigurationError("chunk_size must be a positive integer")
        if type(overlap_sentences) is not int or overlap_sentences < 0 or overlap_sentences > 10:
            raise ConfigurationError("overlap_sentences must be an integer in 0..10")
        self.chunk_size, self.overlap_sentences = chunk_size, overlap_sentences

    def chunk(self, document: Document) -> list[Chunk]:
        text = document.text
        if not text.strip():
            return []
        spans = []
        start = 0
        for match in _SENTENCE_END.finditer(text):
            end = match.start()
            if text[start:end].strip(): spans.append((start, end))
            start = match.end()
        if text[start:].strip(): spans.append((start, len(text)))
        if not spans: return []
        groups, current = [], []
        for span in spans:
            if current and span[1] - current[0][0] > self.chunk_size:
                groups.append(current)
                current = current[-self.overlap_sentences:] if self.overlap_sentences else []
            current.append(span)
            # A single long sentence remains intact rather than being silently truncated.
            if current and current[-1][1] - current[0][0] >= self.chunk_size:
                groups.append(current); current = []
        if current: groups.append(current)
        chunks, seen = [], set()
        for group in groups:
            left, right = group[0][0], group[-1][1]
            while left < right and text[left].isspace(): left += 1
            while right > left and text[right-1].isspace(): right -= 1
            if left >= right or (left, right) in seen: continue
            seen.add((left, right)); body = text[left:right]
            chunks.append(Chunk(_stable_id(document.doc_id, left, right, "sentence-aware"), document.doc_id,
                                body, left, right, {**document.metadata, "source": document.source,
                                "chunking_method": "sentence-aware", "semantic_embedding_used": False}))
        return chunks


class MarkdownSectionChunker:
    """Splits Markdown by heading sections, then recursively chunks each section."""
    def __init__(self, chunk_size: int = 1000, overlap: int = 100):
        from .recursive import RecursiveChunker
        self.chunker = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)

    def chunk(self, document: Document) -> list[Chunk]:
        from .recursive import RecursiveChunker
        text = document.text
        if not text.strip(): return []
        headings = list(_HEADING.finditer(text))
        starts = [0] + [m.start() for m in headings if m.start() > 0]
        starts = sorted(set(starts))
        out = []
        for i, left in enumerate(starts):
            right = starts[i+1] if i+1 < len(starts) else len(text)
            section = text[left:right]
            if not section.strip(): continue
            title = section.splitlines()[0].strip()[:200] if section.lstrip().startswith("#") else None
            subdoc = Document(document.doc_id, section, document.source, dict(document.metadata))
            for chunk in self.chunker.chunk(subdoc):
                absolute_start, absolute_end = left + chunk.start_offset, left + chunk.end_offset
                out.append(Chunk(_stable_id(document.doc_id, absolute_start, absolute_end, "markdown-section"),
                                 document.doc_id, chunk.text, absolute_start, absolute_end,
                                 {**document.metadata, "source": document.source, "chunking_method": "markdown-section",
                                  **({"section_heading": title} if title else {})}))
        # A heading-only match at zero is handled as the beginning of a section; IDs remain stable.
        return out

class EmbeddingBoundaryChunker:
    """Split on adjacent sentence-embedding similarity drops using an injected embedder.

    This is a real embedding-driven boundary heuristic, not a summarization tree.
    Model quality and threshold must be benchmarked for the target corpus.
    """
    def __init__(self, embedder, *, max_chunk_chars: int = 1800, min_similarity: float = 0.45,
                 overlap_sentences: int = 0):
        import math
        if not callable(getattr(embedder, "embed_batch", None)):
            raise ConfigurationError("semantic-boundary requires an injected embedder with embed_batch")
        if type(max_chunk_chars) is not int or max_chunk_chars < 1:
            raise ConfigurationError("max_chunk_chars must be positive")
        if isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)) or not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1:
            raise ConfigurationError("min_similarity must be between -1 and 1")
        if type(overlap_sentences) is not int or not 0 <= overlap_sentences <= 10:
            raise ConfigurationError("overlap_sentences must be in 0..10")
        self.embedder, self.max_chunk_chars = embedder, max_chunk_chars
        self.min_similarity, self.overlap_sentences = float(min_similarity), overlap_sentences

    def chunk(self, document: Document) -> list[Chunk]:
        import math
        text = document.text
        matches = list(_SENTENCE_END.finditer(text))
        spans, start = [], 0
        for match in matches:
            if text[start:match.start()].strip(): spans.append((start, match.start()))
            start = match.end()
        if text[start:].strip(): spans.append((start, len(text)))
        if not spans: return []
        sentences = [text[a:b].strip() for a, b in spans]
        vectors = self.embedder.embed_batch(sentences)
        if len(vectors) != len(sentences) or not vectors:
            raise ConfigurationError("semantic-boundary embedder returned wrong vector count")
        dim = len(vectors[0])
        if not dim or any(len(v) != dim for v in vectors):
            raise ConfigurationError("semantic-boundary embedder returned inconsistent dimensions")
        if any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(float(x)) for v in vectors for x in v):
            raise ConfigurationError("semantic-boundary embedder returned non-finite values")
        def cosine(a, b):
            dot = sum(x*y for x, y in zip(a,b)); na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(x*x for x in b))
            return dot / (na*nb) if na and nb else 0.0
        groups, group_start = [], 0
        for i in range(1, len(spans)):
            current_chars = spans[i][1] - spans[group_start][0]
            if cosine(vectors[i-1], vectors[i]) < self.min_similarity or current_chars > self.max_chunk_chars:
                groups.append((group_start, i)); group_start = max(group_start, i - self.overlap_sentences)
        groups.append((group_start, len(spans)))
        output, seen = [], set()
        for first, last in groups:
            left, right = spans[first][0], spans[last-1][1]
            while left < right and text[left].isspace(): left += 1
            while right > left and text[right-1].isspace(): right -= 1
            if left >= right or (left,right) in seen: continue
            seen.add((left,right))
            output.append(Chunk(_stable_id(document.doc_id,left,right,"semantic-boundary"), document.doc_id,
                text[left:right], left, right, {**document.metadata,"source":document.source,
                "chunking_method":"embedding-boundary","boundary_similarity_threshold":self.min_similarity,
                "embedding_model":getattr(self.embedder,"model_name",None)}))
        return output
