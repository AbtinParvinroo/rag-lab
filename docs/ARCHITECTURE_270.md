# Architecture and compatibility — 2.7.0

## Two clearly named execution entry points
- Schema-1 compiler + RAGPipeline: legacy canonical RAG operations, preserved.
  It executes its original ingestion/index/retrieve/generate path. Its execution
  plan remains an auditable description but is not an arbitrary port DAG.
- Schema-2 compiler + GraphRuntime: explicit-port stages with an allowlisted
  adapter table, backed by the **existing** `rcag.graph.StageGraph` scheduler.
  This does not introduce another independent scheduling algorithm.

RAG DAG stages call injected `RAGPipeline.retrieve`,
`context_assembler.assemble`, and `generator.generate` in the DAG's actual
execution order; an Agent DAG stage calls an injected `BoundedAgent`.

## Versioned data paths
Documents -> chunker -> embedder -> vector store + immutable evidence sidecar
with original chunk IDs and sources. When enabled, deterministic graph extraction
parses explicit relation annotations and stores a KnowledgeGraph with edge
provenance. Retrieval -> text candidate list + bounded graph candidates ->
score-first union -> optional bounded parent expansion -> context -> generator.

The evidence sidecar is written during generation staging and activated with the
new generation's manifest. New manifests include evidence SHA-256. Old indices
with no evidence sidecar remain loadable unless graph/parent expansion is enabled.
Schema-1 contract types remain unchanged. No migration of stored DB tables.

## Complexity caveats
`StageGraph` topological validation O(V + E), with ready sorting overhead.
Graph BFS is bounded by depth, branching and total paths. Evidence construction
is O(total chunk bytes + edge count) with a memory-resident chunk map; suitable
for local corpora, not an out-of-core knowledge graph. Parent expansion is O(k)
lookups with a capped number of added parents. Evaluation is O(queries*k +
label volume), ignoring the retriever cost. Retrieval benchmarking requires
identical datasets, runtime configuration, and comparable hardware.
