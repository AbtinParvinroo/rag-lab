"""Local, versioned evidence sidecar: explicit relation extraction and bounded tree expansion.

Only lines of the form ``Entity | relation | Entity`` are recognized; this is
an *explicit structured annotation*, NOT general language entity extraction.
Graph candidates always point back to stored chunk IDs and original source text.
"""
from __future__ import annotations
from dataclasses import asdict
import json
import re
from rcag.core import Chunk, RetrievedChunk, ConfigurationError
from rcag.knowledge_graph import KnowledgeGraph

RELATION = re.compile(r"^\s*([\w][\w .-]{0,60})\s*\|\s*([\w][\w -]{0,40})\s*\|\s*([\w][\w .-]{0,60})\s*$", re.UNICODE)

def build_evidence(chunks, *, graph_enabled=False):
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):
        raise ConfigurationError("Evidence index contains duplicate chunk IDs")
    graph = KnowledgeGraph()
    for chunk in chunks:
        if graph_enabled:
            for line in chunk.text.splitlines():
                match = RELATION.fullmatch(line)
                if not match:
                    continue
                a, relation, b = match.groups()
                left = graph.add_node(a)
                right = graph.add_node(b)
                # Multiple source chunks may support the same relation. Merge provenance
                # deterministically instead of silently losing additional evidence.
                graph.add_edge(left.node_id, right.node_id, relation, provenance=(chunk.chunk_id,),
                               metadata={"evidence_type": "explicit_annotation"}, merge_provenance=True)
    return {"schema_version": 1, "chunks": [asdict(c) for c in chunks], "graph": graph.to_dict()}

class EvidenceIndex:
    def __init__(self, payload):
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ConfigurationError("Invalid evidence schema")
        self.chunks = {}
        for item in payload.get("chunks", []):
            c = Chunk(**item)
            if c.chunk_id in self.chunks:
                raise ConfigurationError("Duplicate evidence chunk")
            self.chunks[c.chunk_id] = c
        self.graph = KnowledgeGraph.from_dict(payload["graph"])
        for edge in self.graph._edges.values():
            if any(cid not in self.chunks for cid in edge.provenance):
                raise ConfigurationError("Graph references missing source chunk")
        for c in self.chunks.values():
            parent = c.metadata.get("parent_chunk_id")
            if parent is not None and parent not in self.chunks:
                raise ConfigurationError("Hierarchy references missing parent chunk")

    def _result(self, chunk_id, score, *, metadata=None):
        c = self.chunks[chunk_id]
        return RetrievedChunk(c.chunk_id, c.doc_id, c.text, score, c.metadata.get("source", ""),
                              {**c.metadata, **(metadata or {})})

    def graph_search(self, query, *, depth=1, max_candidates=5, branching=10):
        """Only return chunks that support a stored edge reachable from an exact query entity."""
        for name, value, maximum in (("depth", depth, 8), ("max_candidates", max_candidates, 1000), ("branching", branching, 1000)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ConfigurationError(f"graph_search {name} must be between 1 and {maximum}")
        if not isinstance(query, str) or not query.strip():
            return []
        tokens = set(re.findall(r"\w+", query.casefold()))
        seeds = [n.node_id for n in self.graph._nodes.values()
                 if set(re.findall(r"\w+", n.label.casefold())).issubset(tokens)]
        if not seeds:
            return []
        paths = self.graph.traverse(seeds[:max_candidates], max_depth=depth, max_branching=branching, direction="both", max_paths=max(50, max_candidates * 10))
        ranked = {}
        for path in paths:
            for cid in path.provenance:
                # Nonsemantic bounded heuristic; connection alone does not prove entailment.
                score = 1.0 / (2 + path.depth)
                if cid not in ranked or score > ranked[cid][0]:
                    ranked[cid] = (score, path.edge_ids)
        return [self._result(cid, score, metadata={"evidence_type": "explicit_graph_relation", "graph_edge_ids": list(edges)})
                for cid, (score, edges) in sorted(ranked.items(), key=lambda row: (-row[1][0], row[0]))[:max_candidates]]

    def expand_parents(self, retrieved, *, max_parents=2):
        if max_parents < 1:
            return list(retrieved)
        result = list(retrieved); seen = {c.chunk_id for c in result}; added = 0
        for child in list(result):
            pid = child.metadata.get("parent_chunk_id")
            if not pid or pid in seen or pid not in self.chunks or added >= max_parents:
                continue
            parent = self.chunks[pid]
            if parent.doc_id != child.doc_id:
                continue
            result.append(self._result(pid, min(1.0, child.score * .9), metadata={"evidence_type": "parent_context", "expanded_from": child.chunk_id}))
            seen.add(pid); added += 1
        return result

    def merge(self, retrieved, graph_evidence, *, top_k):
        # Stable score-first union; original retrieval wins ties, no duplicate IDs.
        ranked = {}
        from dataclasses import replace
        graph_ids = {item.chunk_id: item for item in graph_evidence}
        retrieved_ids = {r.chunk_id for r in retrieved}
        for item in list(retrieved) + list(graph_evidence):
            if item.chunk_id not in ranked or item.score > ranked[item.chunk_id].score:
                ranked[item.chunk_id] = item
        for cid, evidence in graph_ids.items():
            if cid in ranked:
                prior = ranked[cid]
                ranked[cid] = replace(prior, metadata={**prior.metadata,
                    "evidence_type": "explicit_graph_relation", "graph_edge_ids": evidence.metadata["graph_edge_ids"],
                    "retrieval_origin": "graph_and_text" if cid in retrieved_ids else "graph"})
        return sorted(ranked.values(), key=lambda item: (-item.score, item.chunk_id))[:top_k]
