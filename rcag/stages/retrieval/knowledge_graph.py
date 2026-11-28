"""Small, deterministic knowledge-graph primitives for relation-aware evidence lookup.

This is a graph data/index utility, not a full automatic GraphRAG extractor: callers
must supply normalized entities and relations from trusted code or a separate extractor.
"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable
from rcag.core import ConfigurationError

@dataclass(frozen=True)
class GraphNode:
    node_id: str
    label: str
    node_type: str = "entity"
    metadata_json: str = "{}"

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self.metadata_json)

@dataclass(frozen=True)
class GraphEdge:
    edge_id: str
    source_id: str
    target_id: str
    relation: str
    provenance: tuple[str, ...] = ()
    metadata_json: str = "{}"

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self.metadata_json)

@dataclass(frozen=True)
class GraphPath:
    node_ids: tuple[str, ...]
    edge_ids: tuple[str, ...]
    relations: tuple[str, ...]
    provenance: tuple[str, ...]
    depth: int

class KnowledgeGraph:
    """In-memory directed graph with stable IDs, referential integrity and bounded BFS."""
    def __init__(self):
        self._nodes: dict[str, GraphNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._outgoing: dict[str, list[str]] = {}
        self._incoming: dict[str, list[str]] = {}

    @staticmethod
    def _metadata_json(metadata: dict[str, Any] | None) -> str:
        if metadata is None:
            metadata = {}
        if not isinstance(metadata, dict):
            raise ConfigurationError("Graph metadata must be a mapping.")
        try:
            return json.dumps(metadata, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError("Graph metadata must contain finite JSON-compatible values.") from exc

    @staticmethod
    def normalize_label(label: str) -> str:
        if not isinstance(label, str) or not label.strip():
            raise ConfigurationError("Graph node label must be a non-empty string.")
        return " ".join(label.casefold().split())

    def add_node(self, label: str, *, node_type: str = "entity", node_id: str | None = None,
                 metadata: dict[str, Any] | None = None) -> GraphNode:
        normalized = self.normalize_label(label)
        if not isinstance(node_type, str) or not node_type.strip():
            raise ConfigurationError("Graph node_type must be a non-empty string.")
        stable_id = node_id or hashlib.sha256(f"{node_type.casefold()}:{normalized}".encode()).hexdigest()[:24]
        if not isinstance(stable_id, str) or not stable_id.strip():
            raise ConfigurationError("Graph node_id must be a non-empty string.")
        serialized = self._metadata_json(metadata)
        candidate = GraphNode(stable_id, label.strip(), node_type.strip(), serialized)
        existing = self._nodes.get(stable_id)
        if existing is not None and (existing.label.casefold() != candidate.label.casefold() or existing.node_type != candidate.node_type):
            raise ConfigurationError(f"Graph node ID collision for '{stable_id}'.")
        self._nodes[stable_id] = candidate
        self._outgoing.setdefault(stable_id, [])
        self._incoming.setdefault(stable_id, [])
        return candidate

    def add_edge(self, source_id: str, target_id: str, relation: str, *,
                 provenance: Iterable[str] = (), metadata: dict[str, Any] | None = None,
                 edge_id: str | None = None, merge_provenance: bool = False) -> GraphEdge:
        if source_id not in self._nodes or target_id not in self._nodes:
            raise ConfigurationError("Graph edge endpoints must reference existing nodes.")
        if not isinstance(relation, str) or not relation.strip():
            raise ConfigurationError("Graph relation must be a non-empty string.")
        provenance_values = tuple(provenance)
        if not all(isinstance(x, str) and x for x in provenance_values):
            raise ConfigurationError("Graph provenance IDs must be non-empty strings.")
        provenance_tuple = tuple(sorted(set(provenance_values)))
        stable_id = edge_id or hashlib.sha256(f"{source_id}:{relation.casefold()}:{target_id}".encode()).hexdigest()[:24]
        edge = GraphEdge(stable_id, source_id, target_id, relation.strip(), provenance_tuple, self._metadata_json(metadata))
        old = self._edges.get(stable_id)
        if old is not None and old != edge:
            if merge_provenance and (old.source_id, old.target_id, old.relation, old.metadata_json) == (edge.source_id, edge.target_id, edge.relation, edge.metadata_json):
                edge = GraphEdge(stable_id, source_id, target_id, relation.strip(),
                    tuple(sorted(set(old.provenance) | set(provenance_tuple))), old.metadata_json)
                self._edges[stable_id] = edge
            else:
                raise ConfigurationError(f"Graph edge ID collision for '{stable_id}'.")
        if old is None:
            self._edges[stable_id] = edge
            self._outgoing[source_id].append(stable_id)
            self._incoming[target_id].append(stable_id)
            self._outgoing[source_id].sort()
            self._incoming[target_id].sort()
        return edge

    def node(self, node_id: str) -> GraphNode:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise ConfigurationError(f"Unknown graph node '{node_id}'.") from exc

    def traverse(self, start_ids: Iterable[str], *, max_depth: int = 2, max_branching: int = 25,
                 direction: str = "out", relation_types: set[str] | None = None, max_paths: int = 1000) -> list[GraphPath]:
        if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
            raise ConfigurationError("max_depth must be a non-negative integer.")
        if not isinstance(max_branching, int) or isinstance(max_branching, bool) or max_branching < 1:
            raise ConfigurationError("max_branching must be a positive integer.")
        if direction not in {"out", "in", "both"}:
            raise ConfigurationError("direction must be 'out', 'in', or 'both'.")
        if type(max_paths) is not int or not 1 <= max_paths <= 100000:
            raise ConfigurationError("max_paths must be an integer in 1..100000")
        starts = sorted(set(start_ids))
        if not starts or any(sid not in self._nodes for sid in starts):
            raise ConfigurationError("start_ids must contain known graph node IDs.")
        allowed_relations = {x.casefold() for x in relation_types} if relation_types else None
        queue = deque((sid, (sid,), (), (), ()) for sid in starts)
        results: list[GraphPath] = []
        while queue:
            node_id, node_path, edge_path, relations, evidence = queue.popleft()
            depth = len(edge_path)
            if depth:
                results.append(GraphPath(node_path, edge_path, relations, tuple(sorted(set(evidence))), depth))
                if len(results) >= max_paths:
                    break
            if depth >= max_depth:
                continue
            edge_ids = []
            if direction in {"out", "both"}:
                edge_ids.extend(self._outgoing[node_id])
            if direction in {"in", "both"}:
                edge_ids.extend(self._incoming[node_id])
            next_items = []
            for edge_id in sorted(set(edge_ids)):
                edge = self._edges[edge_id]
                if allowed_relations is not None and edge.relation.casefold() not in allowed_relations:
                    continue
                next_id = edge.target_id if edge.source_id == node_id else edge.source_id
                if next_id in node_path:
                    continue
                next_items.append((next_id, edge))
            for next_id, edge in next_items[:max_branching]:
                if len(queue) + len(results) >= max_paths:
                    break
                queue.append((next_id, node_path + (next_id,), edge_path + (edge.edge_id,),
                              relations + (edge.relation,), evidence + edge.provenance))
        results.sort(key=lambda path: (path.depth, path.node_ids, path.edge_ids))
        return results

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1,
                "nodes": [{"node_id": n.node_id, "label": n.label, "node_type": n.node_type, "metadata": n.metadata}
                          for n in sorted(self._nodes.values(), key=lambda x: x.node_id)],
                "edges": [{"edge_id": e.edge_id, "source_id": e.source_id, "target_id": e.target_id,
                           "relation": e.relation, "provenance": list(e.provenance), "metadata": e.metadata}
                          for e in sorted(self._edges.values(), key=lambda x: x.edge_id)]}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "KnowledgeGraph":
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ConfigurationError("Unsupported knowledge-graph schema.")
        nodes, edges = payload.get("nodes"), payload.get("edges")
        if not isinstance(nodes, list) or not isinstance(edges, list):
            raise ConfigurationError("Knowledge graph requires node and edge lists.")
        graph = cls()
        for node in nodes:
            if not isinstance(node, dict):
                raise ConfigurationError("Malformed graph node.")
            graph.add_node(node.get("label"), node_type=node.get("node_type", "entity"),
                           node_id=node.get("node_id"), metadata=node.get("metadata", {}))
        for edge in edges:
            if not isinstance(edge, dict):
                raise ConfigurationError("Malformed graph edge.")
            graph.add_edge(edge.get("source_id"), edge.get("target_id"), edge.get("relation"),
                           provenance=edge.get("provenance", []), metadata=edge.get("metadata", {}),
                           edge_id=edge.get("edge_id"))
        return graph
