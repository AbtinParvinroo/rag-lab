# RCAG 2.8.1 Capability Matrix (local test scope)

| Capability | Status | Evidence or limitation |
|---|---|---|
| Legacy `RAGPipeline` and uppercase facade | Implemented and verified | Existing regression tests remain unchanged |
| Catalog-driven typed port DAG | Implemented and locally tested | JSON method specs, `StageCatalog`, actual DAG adapters |
| Custom trusted Python method injection | Implemented and locally tested | StageMethod custom stage compiled and executed |
| Dynamic project object schemas | Implemented with limitations | Strict JSON Schema **subset**, object ports only |
| Ingestion → Chunking → TF-IDF DAG | Implemented and locally tested | Real temporary source file and vectors |
| Context and existing LLM HTTP integration | Implemented with limitations | Existing provider transport, fake-provider E2E |
| Prompted generator and JSON output | Implemented and locally tested | HTTP provider path code, deterministic fake generator |
| Citation reference membership | Implemented and locally tested | NOT proof of factual validity |
| Abstention on invalid/unverified citation | Implemented and locally tested | NOT model training or reliable hallucination classification |
| Bounded Agent/Graph/Tree (from 2.8.0) | Implemented with limitations | Regression tests; restrictions preserved |
| Structured graph execution logging | Implemented and locally tested | Trace ID and per-stage state; no raw prompts logged |
| Selected-source ZIP export | Implemented and locally tested | Only Python and JSON files; independent execution test |
| Unified StageInput/Output adapter | Implemented and locally tested | Covers 10 component families, not raw vector store |
| Typed vector-store index handles in arbitrary DAG | Not implemented | Legacy RAG indexing remains operational |
| Arbitrary custom-method code exporter | Not implemented | Vetted built-ins only; no user code serialization |
| Production multi-tenant Hosted API | Not implemented | No auth, quotas, isolation, HTTPS serving stack |
| Grounding/entailment model and trained Evolution | Not implemented | Only citation and abstention policies |
| 3–5 production models for *every* stage | Not implemented | Existing methods preserved, selected new stage algorithms only |
| FAISS/Qdrant optional integration | Optional dependency | Not tested in this environment |
| Windows / Docker / distributed scaling | Not tested | Local Linux tests only |
| Ready for unrestricted production deployment | Not certified | Requires auth, deployment, load/security and model-quality evaluation |
