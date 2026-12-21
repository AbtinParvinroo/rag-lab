# Functional stage-method matrix report

Generated: 2026-12-21T20:40:53.699530+00:00
Environment: Python 3.14.7 on Windows-11-10.0.26300-SP0, rcag 2.15.0

## Summary

- Catalog methods exercised in single-stage sweep: **86** (passed **85**, failed **1**)
- Full multi-stage lines: **10** (passed **10**, failed **0**)
- Bounded combination cases: **66** (passed **66**, failed **0**)
- Total wall time: 92.58s

## Single-stage sweep failures

| Method | Phase | Error | Classification |
|---|---|---|---|
| `parsing/image-ocr` | run | ComponentError: OCR failed for 'C:\Users\Abtin\AppData\Local\Temp\opencode\rcag-functional-o_651geu\corpora\corpus_image\diagram.png': TesseractNotFoundError. | environment_gap:tesseract |

## Full-line results

| Line | Status | Key measured output |
|---|---|---|
| `baseline_text_rag` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; final_answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; assessment={"status": "supported_refer |
| `contextual_prompted` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:0fcf17e7ec27860cfdb8e8c800a13a438adb40109772ac84416de7a09ba7018d]"; assessment={"method": "lexical_overlap_heuristic", "threshold": 0.25, "claims": {"count": 2, "items": [{"claim": "Ada Lovelace created notes about the Analytical Engine.",; proxies={ |
| `fusion_graph` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; final_answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; assessment={"status": "supported_refer |
| `openai_generation` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:5074561551c35d6a545582049af58a9af719c46c6647a1dc4c06232ef60c77c6]"; evidence={"count": 3, "items": [{"chunk_id": "6381127e10921077451754991594f40fa6340bf0475213a7d6fc4f0aa40917a3", "score": 0.38729833462074176, "text": "The notes by Ada  |
| `rag_handle` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; final_answer="Ada Lovelace created notes about the Analytical Engine. [cite:74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b]"; assessment={"status": "supported_refer |
| `raptor_tree` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:2560afe8aefc6005f04a4bd836cac67660b4790e90a4e80c28e16a452a99c876]"; evidence={"count": 3, "items": [{"chunk_id": "2560afe8aefc6005f04a4bd836cac67660b4790e90a4e80c28e16a452a99c876", "score": 0.3651483716701108, "text": "Ada Lovelace creat |
| `media_table` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:a85d7b4388e878d320c58a19bf2acd3797a6b7274324f496c63ad15f5fe1e232]"; evidence={"count": 2, "items": [{"chunk_id": "a85d7b4388e878d320c58a19bf2acd3797a6b7274324f496c63ad15f5fe1e232", "score": 0.2696799449852969, "text": "name: Ada Lovelace |
| `media_blob` | passed | answer="Ada Lovelace created notes about the Analytical Engine. [cite:84a4fa61918b3be02a596f238087f8097a334c646682cd374bf49dcfa2f11dbf]"; evidence={"count": 1, "items": [{"chunk_id": "84a4fa61918b3be02a596f238087f8097a334c646682cd374bf49dcfa2f11dbf", "score": 0.31728651399729507, "text": "Ada Lovelace crea |
| `utilities_agent_eval` | passed | proxies={"context_relevance_lexical_proxy": 0.4, "answer_relevance_lexical_proxy": 0.4, "answer_context_overlap_proxy": 1.0, "query_unique_terms": 5, "answer_unique_ter |
| `json_object_generation` | passed | evidence={"count": 3, "items": [{"chunk_id": "74cc36dc796caed186072c94576a62a5ede8bfce4a2d5b03faafffd14915164b", "score": 0.03278688524590164, "text": "Ada Lovelace crea |

## Combination matrices

### chunking_x_embedding: 25/25 passed

All cases in this matrix passed.

### retrieval_x_reranking: 21/21 passed

All cases in this matrix passed.

### retrieval_x_context_assembly: 14/14 passed

All cases in this matrix passed.

### context_window_x_generation: 6/6 passed

All cases in this matrix passed.

## Interpretation notes

- A sweep/full-line/combination status of `passed` means the compiled DAG executed and all declared stage outputs passed contract validation. It does not by itself assert semantic answer quality.
- `assessment` statuses such as `unverified` or proxy metrics with `semantic_judgment_performed: false` are method outputs, not execution failures.
- Optional dependency or external-binary gaps (for example Tesseract OCR or model downloads) are reported with their exact measured exception.
