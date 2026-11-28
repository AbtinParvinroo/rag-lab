# Evidence graph and hierarchical context — verified subset

Set `RAGConfig(graph_enabled=True)` before indexing. Only explicitly formatted
lines `Acme | manufactures | Widget` are converted into graph edges. Free text
is not automatically entity-extracted. Nodes get stable normalized IDs;
relations merge provenance from all supporting chunks. Each edge is marked as
an explicit annotation. Queries match stored entity tokens; BFS uses
`graph_max_depth` (0..4), `graph_max_branching` (1..100) and global path caps.
Candidates are ranked with a fixed traversal-depth heuristic and merged with
Dense/Hybrid retrieved results; each evidence item preserves its chunk ID and
source path. This is a *graph-grounded evidence lookup*, not semantic entailment.

For two-level parent context use:
```
RAGConfig(chunker_id='hierarchical',
  hierarchical_expand_parents=True, hierarchical_max_parents=2)
```
Retrieve children as before and append a bounded number of parent chunks
identified by metadata. Parent/child source IDs survive persistence/reload.
This is **not** RAPTOR, summarization, or recursive multilevel indexing.

Graph enablement must match the index manifest; reindex to change extraction.
Source-side evidence JSON is generation scoped and SHA-256 verified on load.


## 2.8.0 hierarchy ranking and bounded graph input

When hierarchical parent expansion is enabled, text retrieval fetches up to `4 * top_k` candidates, prefers scored child-chunk hits before parent hits, then appends at most `hierarchical_max_parents` unique parents from the evidence sidecar. This is a *child-first policy*, not a guarantee that children outrank all parents semantically. Graph query-depth and candidate/branching settings are bounded even for direct `EvidenceIndex.graph_search` callers. Graph scoring remains a bounded heuristic over **explicit relations** only.
