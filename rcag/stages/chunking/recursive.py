import hashlib
import re
from rcag.core import Document, Chunk

class RecursiveChunker:
    def __init__(self, chunk_size: int = 900, overlap: int = 120):
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive.")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be >= 0 and smaller than chunk_size.")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, document: Document):
        text = document.text
        if not text.strip():
            return []
        spans = []
        page_markers = [(match.start(), int(match.group(1))) for match in re.finditer(r"(?m)^\[Page (\d+)\]", text)]
        start = 0
        while start < len(text):
            hard_end = min(start + self.chunk_size, len(text))
            end = hard_end
            if hard_end < len(text):
                floor = start + max(1, self.chunk_size // 2)
                candidates = [text.rfind("\n\n", floor, hard_end), text.rfind("\n", floor, hard_end), text.rfind(". ", floor, hard_end)]
                boundary = max(candidates)
                if boundary >= floor:
                    end = boundary + (2 if text[boundary:boundary+2] == ". " else 1 if text[boundary:boundary+1] == "\n" else 2)
            part = text[start:end].strip()
            if part:
                left = start + len(text[start:end]) - len(text[start:end].lstrip())
                right = start + len(text[start:end].rstrip())
                chunk_id = hashlib.sha256(f"{document.doc_id}:{left}:{right}".encode()).hexdigest()
                metadata = {**document.metadata, "source": document.source}
                if page_markers:
                    current_page = max((page for position, page in page_markers if position <= left), default=page_markers[0][1])
                    pages_in_chunk = {current_page}
                    pages_in_chunk.update(page for position, page in page_markers if left < position < right)
                    metadata["page_numbers"] = sorted(pages_in_chunk)
                spans.append(Chunk(chunk_id, document.doc_id, part, left, right, metadata))
            if end >= len(text):
                break
            next_start = max(start + 1, end - self.overlap)
            start = next_start
        return spans

class HierarchicalChunker:
    """Two-level parent/child chunker with stable IDs and explicit tree provenance.

    Parent chunks preserve broader context; child chunks provide finer retrieval
    granularity. This is hierarchical chunking, not a RAPTOR summarization tree.
    """
    capabilities = frozenset({"chunking", "tree_hierarchy", "parent_child", "provenance", "deterministic"})

    def __init__(self, parent_chunk_size: int = 1800, child_chunk_size: int = 450,
                 overlap: int = 60):
        if not isinstance(parent_chunk_size, int) or isinstance(parent_chunk_size, bool) or parent_chunk_size < 2:
            raise ValueError("parent_chunk_size must be an integer >= 2.")
        if not isinstance(child_chunk_size, int) or isinstance(child_chunk_size, bool) or child_chunk_size < 1:
            raise ValueError("child_chunk_size must be a positive integer.")
        if child_chunk_size >= parent_chunk_size:
            raise ValueError("child_chunk_size must be smaller than parent_chunk_size.")
        if not isinstance(overlap, int) or isinstance(overlap, bool) or overlap < 0 or overlap >= child_chunk_size:
            raise ValueError("overlap must be non-negative and smaller than child_chunk_size.")
        self.parent_chunk_size = parent_chunk_size
        self.child_chunk_size = child_chunk_size
        self.overlap = overlap
        self._parent_chunker = RecursiveChunker(parent_chunk_size, 0)
        self._child_chunker = RecursiveChunker(child_chunk_size, overlap)

    def chunk(self, document: Document):
        from dataclasses import replace
        import hashlib
        parents = self._parent_chunker.chunk(document)
        if not parents:
            return []
        output = []
        for parent in parents:
            local_doc = Document(document.doc_id, parent.text, document.source,
                                 {**document.metadata, "parent_source_offset": parent.start_offset})
            local_children = self._child_chunker.chunk(local_doc)
            children = []
            for child in local_children:
                absolute_start = parent.start_offset + child.start_offset
                absolute_end = parent.start_offset + child.end_offset
                child_id = hashlib.sha256(
                    f"{document.doc_id}:tree:{parent.start_offset}:{absolute_start}:{absolute_end}".encode("utf-8")
                ).hexdigest()
                metadata = {**parent.metadata, **child.metadata, "node_type": "child", "depth": 1,
                            "parent_chunk_id": parent.chunk_id,
                            "tree_path": [parent.chunk_id, child_id]}
                children.append(replace(child, chunk_id=child_id, start_offset=absolute_start,
                                        end_offset=absolute_end, metadata=metadata))
            parent_metadata = {**parent.metadata, "node_type": "parent", "depth": 0,
                               "parent_chunk_id": None,
                               "child_chunk_ids": [item.chunk_id for item in children],
                               "tree_path": [parent.chunk_id]}
            output.append(replace(parent, metadata=parent_metadata))
            output.extend(children)
        return output
