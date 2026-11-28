# RCAG 2.7.0 capability matrix

| Capability | Status |
|---|---|
| Legacy RAGConfig/RAGPipeline and schema-1 compile | Implemented, regression tested |
| Schema-2 explicit text-port DAG and branch/merge | Implemented and locally tested |
| Schema-2 adapter for RAG retrieve/context/generate | Implemented, injected adapter required |
| Schema-2 deterministic concurrency of pure stages | Implemented, locally tested |
| Schema-2 arbitrary processors and custom graph methods | Not implemented |
| KnowledgeGraph explicit annotated relation extraction | Implemented with limitations |
| Offline graph persistence, bounded graph evidence retrieval | Implemented and locally tested |
| Hierarchical parent context expansion | Implemented and locally tested |
| RAPTOR/community/global GraphRAG | Not implemented |
| Agent bounded tool planning with explicit permissions | Implemented with limitations |
| Hard kill of blocked planner Python thread | Not implemented |
| Dataset-reproducible Retrieval/heuristic evidence evaluation | Implemented and locally tested |
| Model-based factual entailment guarantee | Not implemented |
| FAISS/Qdrant + external model providers | Optional dependency; not verified here |
| Windows / Docker deployment | Not tested in this environment |
| Secure multi-tenant hosted service / distributed scheduler | Not implemented |

Schema-1 compilation keeps its canonical runtime instead of using the new DAG.
Release should not be described as fully production-ready.
