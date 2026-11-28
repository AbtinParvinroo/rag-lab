# RCAG 2.8.0 architecture and error contracts

Source files (not independent reimplementations):

- `compiler/yaml_parser.py` loads strict safe YAML; `compiler/dag_v2.py` validates schema-2 ports/edges and emits a fingerprinted normalized plan.
- `runtime/graph_runtime.py` resolves typed ports from predecessor outputs and invokes allowlisted processors. It passes `fail_fast` and worker count to the existing `StageGraph` in `graph.py`.
- `StageGraph`: stable lexical topo order; at most `max_workers` registered callable tasks; sync worker results are joined. On failure, dependent stages are blocked; with `fail_fast` all not-yet-started stages are skipped; without it independent branches may proceed. Failed stage exceptions survive on `GraphResult.causes` and `GraphExecution.causes` **in process only**. JSON diagnostics contain the safe type/string/state, not raw exception objects.
- `pipeline.py` retains the legacy indexing/retrieval/generation API. A generation-scoped evidence sidecar in `evidence.py` enables graph-annotation and parent expansion in the original retrieval path; the schema-2 RAG stage uses that original pipeline rather than a separate retriever.
- `agent.py` binds a trusted planner to `ToolExecutor`, which checks per-tool permissions/schema/timeout. Planner blocking cannot be hard-stopped by the synchronous API; after it returns, cancellation and deadline are checked **before** accepting success.
- `evaluation.py` computes metrics from judged IDs; `evaluation_suite.py` fingerprints datasets and compares measured reports.

### DAG output and cleanup semantics

Outputs of a stage only become visible after successful completion. Each input port has exactly one upstream provider; merging requires a declared method such as `merge/concat`, not implicit dictionary overwrites. Failure of a dependency blocks its descendants. A required failure => pipeline `failed` even if an independent branch produces a named output. Explicit cancellation => pipeline `cancelled`. Optional failures may yield `partial` when no required stage is affected. In-flight synchronous workers finish before run returns; completion of their `finally` blocks is guaranteed by normal worker exit, **not** forced cancellation. Traces store per-stage execution ID and relative start/end/duration.

### Complexity and performance caveats

Scheduler topological validation: `O(V+E)` ignoring ready-list sorting overhead; scheduling repeatedly scans remaining nodes in the current implementation (worst-case about `O(V²+E)` for large DAGs), intentional for small bounded local graphs. Graph expansion is bounded by configured depth/branching/path limits, but worst-case growth is exponential in depth before the cap; entity-query matching scans nodes. Hierarchy retrieval reads up to `4×top_k` vector/sparse candidates then prioritizes child metadata, adds at most `hierarchical_max_parents` unique parents. SQLite dense vector search may be an exact scan; indexing is currently batch-oriented, not stream processing. No speedup over 2.7.0 is claimed without matched benchmarks.
