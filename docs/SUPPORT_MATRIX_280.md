# RCAG 2.8.0 capability and verification status

Statuses: **Verified locally**, **Supported with limitations**, **Optional but not tested**, **Not implemented**, **Not tested on this platform**.

| Component | Status | Evidence and limitations |
|---|---|---|
| Legacy API (`RAGConfig`, `RAGPipeline`, `RCAG()` facade) | Verified locally | Existing regression tests + clean-installed wheel smoke |
| YAML 1 compiler and legacy artifact | Verified locally | Existing regression tests; recompilation needed across package versions |
| YAML 2 allowlisted port DAG | Verified locally | Branch/merge/failure tests, artifact execution and manifest hashes |
| `fail_fast` true/false | Verified locally | Independent branch, blocked descendants, started-worker drain, YAML propagation |
| DAG arbitrary Python methods/dynamic extension from YAML | Not implemented | Deliberate allowlist; no arbitrary user code discovery |
| Complete hard cancellation of running synchronous Python | Not implemented | Running tasks are drained; planner is checked only at boundaries |
| Agent permissions and step/deadline limits | Supported with limitations | Trusted planner, no implicit tool permission, thread timeout cannot kill worker |
| Graph text-to-relation extraction | Supported with limitations | Only explicit structured lines; not LLM entity extraction |
| Graph persistence and graph+text evidence | Verified locally | Source sidecar + bounded traversal + ranking heuristic; no community/global graph |
| Hierarchical parent/child retrieval | Verified locally | Child-first bounded candidate policy; parent expansion, provenance; no recursive summaries |
| Evaluation and comparison | Verified locally | Label metrics, membership validation, output JSON/Markdown; no entailment guarantee |
| FAISS/Qdrant | Optional but not tested | Dependencies absent, 2 skipped tests |
| Windows/Docker deployment | Not tested on this platform | CI/Docker configuration exists, not executed here |
| Distributed scheduler, hosted multi-tenant API, GraphRAG global summaries, RAPTOR, ColBERT | Not implemented | Not claimed by this release |
