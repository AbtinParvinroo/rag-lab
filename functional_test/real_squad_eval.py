"""Real-data SQuAD dev-v1.1 evaluation for RCAG.

Runs the actual RAGPipeline on a local SQuAD corpus with real embedding,
reranking, extractive-QA, and (optionally) local generative models. No metric is
synthesized: every reported score is computed from the predictions produced in
this run. The dataset file is an external input and is not bundled in the repo.

Example:
    python functional_test/real_squad_eval.py --dataset /path/to/dev-v1.1.json \
        --workdir /path/to/workdir --sample-size 200
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import platform
import random
import re
import sqlite3
import string
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rcag.cleaning import TextCleaner  # noqa: E402
from rcag.core import Document  # noqa: E402
from rcag.evaluation import run_retrieval_experiment  # noqa: E402
from rcag.pipeline import RAGConfig, RAGPipeline  # noqa: E402


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_tokens)
    recall = same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def squad_scores(prediction: str, gold_answers: list[str]) -> tuple[float, float]:
    if not gold_answers:
        return 0.0, 0.0
    return (max(exact_match(prediction, gold) for gold in gold_answers),
            max(f1_score(prediction, gold) for gold in gold_answers))


def contains_normalized(context: str, answer: str) -> bool:
    needle = normalize_answer(answer)
    return bool(needle) and needle in normalize_answer(context)


def token_support(context: str, answer: str) -> bool:
    answer_tokens = normalize_answer(answer).split()
    context_tokens = set(normalize_answer(context).split())
    return bool(answer_tokens) and all(token in context_tokens for token in answer_tokens)


def load_squad(path: Path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    paragraphs = []
    for article in payload["data"]:
        for paragraph in article["paragraphs"]:
            paragraphs.append({
                "title": article["title"],
                "context": paragraph["context"],
                "qas": paragraph["qas"],
            })
    return payload, paragraphs


def prepare_corpus(paragraphs, corpus_dir: Path):
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for index, paragraph in enumerate(paragraphs):
        target = corpus_dir / f"p{index:04d}.txt"
        if not target.exists() or target.read_text(encoding="utf-8") != paragraph["context"]:
            target.write_text(paragraph["context"], encoding="utf-8", newline="\n")


def sample_questions(paragraphs, sample_size: int, seed: int):
    rng = random.Random(seed)
    eligible = [(index, paragraph) for index, paragraph in enumerate(paragraphs)
                if any(qa.get("answers") for qa in paragraph["qas"])]
    chosen = rng.sample(eligible, min(sample_size, len(eligible)))
    chosen.sort(key=lambda item: item[0])
    sample = []
    for index, paragraph in chosen:
        candidates = [qa for qa in paragraph["qas"] if qa.get("answers")]
        qa = rng.choice(candidates)
        answer = qa["answers"][0]
        sample.append({
            "id": qa["id"],
            "paragraph_index": index,
            "title": paragraph["title"],
            "context": paragraph["context"],
            "question": qa["question"],
            "gold_answers": [item["text"] for item in qa["answers"]],
            "gold_answer": answer["text"],
            "gold_answer_start": int(answer["answer_start"]),
            "gold_stem": f"p{index:04d}",
        })
    return sample


def locate_answer_offset(cleaned_context: str, answer: str, original_start: int) -> int:
    position = cleaned_context.find(answer, max(0, original_start - 100))
    if position >= 0:
        return position
    position = cleaned_context.find(answer)
    if position >= 0:
        return position
    return max(0, min(original_start, len(cleaned_context) - 1))


class ExtractiveReader:
    """Real DistilBERT SQuAD model with sliding-window span extraction."""

    def __init__(self, model_name: str, max_length: int = 384, stride: int = 128):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()
        self.model_name = model_name
        self.max_length = max_length
        self.stride = stride

    def answer(self, question: str, context: str) -> str:
        if not context.strip():
            return ""
        encoded = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=True,
        )
        offset_mapping = encoded.pop("offset_mapping")
        encoded.pop("overflow_to_sample_mapping", None)
        inputs = {key: self.torch.tensor(value) for key, value in encoded.items()}
        with self.torch.no_grad():
            logits = self.model(**inputs)
        starts = logits.start_logits.detach().cpu().tolist()
        ends = logits.end_logits.detach().cpu().tolist()
        best_score = float("-inf")
        best_text = ""
        for row_index in range(len(starts)):
            sequence_ids = encoded.sequence_ids(row_index)
            context_positions = [i for i, kind in enumerate(sequence_ids) if kind == 1]
            if not context_positions:
                continue
            first, last = context_positions[0], context_positions[-1]
            start_row, end_row = starts[row_index], ends[row_index]
            offsets = offset_mapping[row_index]
            for start in range(first, last + 1):
                if start_row[start] == float("-inf"):
                    continue
                max_end = min(last, start + 48)
                for end in range(start, max_end + 1):
                    score = start_row[start] + end_row[end]
                    if score > best_score:
                        char_start, char_end = offsets[start][0], offsets[end][1]
                        if char_end > char_start:
                            best_score = score
                            best_text = context[char_start:char_end].strip()
        return best_text


class ExtractiveQAGenerator:
    """RAGPipeline generator adapter backed by a real extractive reader."""

    def __init__(self, reader: ExtractiveReader):
        self.reader = reader
        self.last_context = None
        self.last_query = None
        self.last_usage = None

    def generate(self, query: str, context: str) -> str:
        self.last_context = context
        self.last_query = query
        answer = self.reader.answer(query, context)
        return answer if answer.strip() else "unanswerable"


class RecordingGenerator:
    def __init__(self, inner):
        self.inner = inner
        self.last_context = None
        self.last_query = None

    def generate(self, query: str, context: str) -> str:
        self.last_context = context
        self.last_query = query
        return self.inner.generate(query, context)

    @property
    def last_usage(self):
        return getattr(self.inner, "last_usage", None)


class LocalSeq2SeqChatServer:
    """Minimal OpenAI-compatible chat-completions server for a local model."""

    def __init__(self, model_name: str, max_new_tokens: int = 32):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        self.model.eval()
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.lock = threading.Lock()
        self.server = None
        self.thread = None

    def _generate(self, payload):
        messages = payload.get("messages") or []
        if not messages:
            raise ValueError("messages are required")
        user_content = messages[-1].get("content", "")
        match = re.search(r"Context:\n(.*?)\n\nQuestion:\n(.*)", user_content, re.S)
        if match:
            context, question = match.group(1), match.group(2)
        else:
            context, question = user_content, ""
        prefix = (
            "Answer the question with a short phrase using only the context. "
            "If the answer is not in the context, say unanswerable.\nContext: "
        )
        suffix = f"\nQuestion: {question}\nAnswer:"
        # Preserve the question and answer prompt when the context is long.
        prefix_ids = self.tokenizer(prefix, add_special_tokens=False)["input_ids"]
        suffix_ids = self.tokenizer(suffix, add_special_tokens=False)["input_ids"]
        budget = max(16, 510 - len(prefix_ids) - len(suffix_ids))
        context_ids = self.tokenizer(context, add_special_tokens=False)["input_ids"][:budget]
        context_text = self.tokenizer.decode(context_ids, skip_special_tokens=True)
        prompt = prefix + context_text + suffix
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        with self.lock:
            with self.torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=min(int(payload.get("max_tokens") or self.max_new_tokens), self.max_new_tokens),
                    do_sample=False,
                    num_beams=1,
                )
        answer = self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
        return {
            "id": "chatcmpl-local",
            "object": "chat.completion",
            "model": payload.get("model") or self.model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer or "unanswerable"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": int(inputs["input_ids"].shape[1]), "completion_tokens": int(output.shape[1])},
        }

    def start(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path.rstrip("/") in ("/v1/models", "/models"):
                    body = json.dumps({"object": "list", "data": [{"id": owner.model_name, "object": "model"}]}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = json.dumps({"error": "not found"}).encode("utf-8")
                    self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if not self.path.endswith("/chat/completions"):
                    body = json.dumps({"error": "not found"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    result = owner._generate(payload)
                    body = json.dumps(result).encode("utf-8")
                    self.send_response(200)
                except Exception as exc:  # return a JSON error rather than crashing the harness
                    body = json.dumps({"error": {"type": type(exc).__name__, "message": str(exc)}}).encode("utf-8")
                    self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


def build_config(workdir: Path, *, reranker: bool = False, context_max_chars: int = 24000) -> RAGConfig:
    return RAGConfig(
        chunk_size=900,
        chunk_overlap=120,
        top_k=5,
        database_path=str(workdir / "index" / "rcag.sqlite3"),
        embedder_path=str(workdir / "index" / "embedder.json"),
        embedder_id="sentence-transformers",
        embedder_config={"model_name": "sentence-transformers/all-MiniLM-L6-v2", "device": "cpu"},
        retrieval_mode="hybrid",
        vector_store_id="sqlite",
        reranker_id="cross-encoder" if reranker else None,
        reranker_config={"model_name": "cross-encoder/ms-marco-MiniLM-L-6-v2", "device": "cpu", "batch_size": 16} if reranker else {},
        reranker_top_k=5,
        context_max_chars=context_max_chars,
        llm_timeout=120.0,
        llm_max_tokens=32,
    )


def rank_of(predicate, items):
    for rank, item in enumerate(items, 1):
        if predicate(item):
            return rank
    return None


def evaluate_retrieval_variant(name, retriever, questions, top_k, answer_chunks_by_qid):
    builtin_queries = {question["id"]: question["question"] for question in questions}
    builtin_truth = {question["id"]: answer_chunks_by_qid[question["id"]] for question in questions}
    captured = {}
    timings = {}

    def wrapped(query):
        started = time.perf_counter()
        result = list(retriever(query))
        timings[query] = time.perf_counter() - started
        captured[query] = result
        return result

    builtin = run_retrieval_experiment(
        wrapped,
        builtin_queries,
        builtin_truth,
        top_k=top_k,
        experiment_id=f"squad-{name}",
        continue_on_error=False,
    )
    rows = []
    for question in questions:
        top = captured[question["question"]][:top_k]
        paragraph_rank = rank_of(lambda item: Path(item.source).stem == question["gold_stem"], top)
        answer_rank = rank_of(lambda item: item.chunk_id in answer_chunks_by_qid[question["id"]], top)
        rows.append({
            "id": question["id"],
            "paragraph_rank": paragraph_rank,
            "answer_chunk_rank": answer_rank,
            "retrieved_chunk_ids": [item.chunk_id for item in top],
            "retrieved_paragraphs": [Path(item.source).stem for item in top],
            "seconds": timings[question["question"]],
        })
    summary = {
        "n": len(rows),
        "top_k": top_k,
        "paragraph_hit@1": sum(1 for row in rows if row["paragraph_rank"] == 1) / len(rows),
        "paragraph_hit@5": sum(1 for row in rows if row["paragraph_rank"] and row["paragraph_rank"] <= 5) / len(rows),
        "paragraph_mrr@5": sum(1.0 / row["paragraph_rank"] for row in rows if row["paragraph_rank"]) / len(rows),
        "answer_chunk_hit@1": sum(1 for row in rows if row["answer_chunk_rank"] == 1) / len(rows),
        "answer_chunk_hit@5": sum(1 for row in rows if row["answer_chunk_rank"] and row["answer_chunk_rank"] <= 5) / len(rows),
        "answer_chunk_mrr@5": sum(1.0 / row["answer_chunk_rank"] for row in rows if row["answer_chunk_rank"]) / len(rows),
        "mean_retrieval_seconds": sum(row["seconds"] for row in rows) / len(rows),
        "total_wall_seconds": sum(row["seconds"] for row in rows),
    }
    return summary, rows, {
        "experiment_id": builtin["experiment_id"],
        "status": builtin["status"],
        "summary": builtin["summary"],
        "query_count": builtin["query_count"],
        "failed_count": builtin["failed_count"],
        "dataset_sha256": builtin["dataset_sha256"],
    }


def summarize_answers(records):
    n = len(records)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "exact_match": sum(record["em"] for record in records) / n,
        "f1": sum(record["f1"] for record in records) / n,
        "gold_answer_in_context_exact": sum(1 for record in records if record["gold_answer_in_context_exact"]) / n,
        "prediction_in_context_exact": sum(1 for record in records if record["prediction_in_context_exact"]) / n,
        "prediction_token_support": sum(1 for record in records if record["prediction_token_support"]) / n,
        "nonempty_prediction_rate": sum(1 for record in records if record["answer"].strip()) / n,
        "mean_seconds": sum(record["seconds"] for record in records) / n,
        "total_wall_seconds": sum(record["seconds"] for record in records),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--workdir", required=True, type=Path)
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--extractive-model", default="distilbert-base-cased-distilled-squad")
    parser.add_argument("--llm-model", default="google/flan-t5-small")
    parser.add_argument("--generation-limit", type=int, default=None)
    parser.add_argument("--skip-extractive", action="store_true")
    parser.add_argument("--skip-oracle", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--reuse-index", action="store_true")
    parser.add_argument("--retrieval-results", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    output_path = args.output or (workdir / "squad_results.json")
    dataset_path = args.dataset.expanduser().resolve()
    dataset_bytes = dataset_path.read_bytes()
    dataset_sha256 = hashlib.sha256(dataset_bytes).hexdigest()
    payload, paragraphs = load_squad(dataset_path)
    corpus_dir = workdir / "corpus"
    prepare_corpus(paragraphs, corpus_dir)
    questions = sample_questions(paragraphs, args.sample_size, args.seed)
    cleaner = TextCleaner()
    for question in questions:
        cleaned = cleaner.clean(Document(question["id"], question["context"], "x.txt")).text
        question["cleaned_context"] = cleaned
        answer_start = locate_answer_offset(cleaned, question["gold_answer"], question["gold_answer_start"])
        question["gold_answer_cleaned_start"] = answer_start
        question["gold_answer_cleaned_end"] = answer_start + len(question["gold_answer"])

    print(f"[data] dataset_sha256={dataset_sha256} paragraphs={len(paragraphs)} sample={len(questions)}", flush=True)

    started = time.time()
    pipeline_base = RAGPipeline(build_config(workdir, reranker=False))
    manifest_path = workdir / "index" / "rcag.sqlite3.manifest.json"
    if args.reuse_index and manifest_path.exists():
        pipeline_base.load_index()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        index_result = {
            "documents": manifest.get("document_count"),
            "chunks": manifest.get("chunk_count"),
            "generation_id": manifest.get("generation_id"),
            "database_path": manifest.get("store_path"),
            "elapsed_seconds": 0.0,
        }
        print("[index] reused existing generation", flush=True)
    else:
        index_result = pipeline_base.index(corpus_dir)
        print(f"[index] documents={index_result['documents']} chunks={index_result['chunks']} "
              f"seconds={index_result['elapsed_seconds']:.2f}", flush=True)
    store_path = index_result["database_path"]
    connection = sqlite3.connect(store_path)
    chunk_rows = connection.execute("SELECT chunk_id, source, start_offset, end_offset, text FROM chunks").fetchall()
    connection.close()
    chunks_by_stem = collections.defaultdict(list)
    for chunk_id, source, start, end, text in chunk_rows:
        chunks_by_stem[Path(source).stem].append((chunk_id, int(start), int(end), text))
    answer_chunks_by_qid = {}
    paragraph_chunks_by_qid = {}
    for question in questions:
        paragraph_chunks = chunks_by_stem[question["gold_stem"]]
        paragraph_chunks_by_qid[question["id"]] = [item[0] for item in paragraph_chunks]
        start, end = question["gold_answer_cleaned_start"], question["gold_answer_cleaned_end"]
        overlapping = [chunk_id for chunk_id, chunk_start, chunk_end, _ in paragraph_chunks
                       if chunk_start < end and chunk_end > start]
        answer_chunks_by_qid[question["id"]] = overlapping or [item[0] for item in paragraph_chunks]
        question["gold_chunk_ids"] = answer_chunks_by_qid[question["id"]]

    loaded_retrieval = None
    loaded_retrieval_rows = {}
    if args.retrieval_results and args.retrieval_results.exists():
        loaded_retrieval = json.loads(args.retrieval_results.read_text(encoding="utf-8"))
        loaded_retrieval_rows = {row["id"]: row["retrieval"] for row in loaded_retrieval.get("per_query", [])}
        if len(loaded_retrieval_rows) != len(questions):
            raise SystemExit("--retrieval-results sample does not match current sample")
        print(f"[retrieval] reused results from {args.retrieval_results}", flush=True)

    pipeline_ce = RAGPipeline(build_config(workdir, reranker=True, context_max_chars=24000))
    pipeline_ce.load_index()

    def hybrid_ce_retriever(query):
        candidates = pipeline_ce.retrieve(query)
        return pipeline_ce.reranker.rerank(query, candidates, pipeline_ce.config.reranker_top_k)

    if loaded_retrieval is not None:
        retrieval_payload = loaded_retrieval["retrieval"]
    else:
        # Dense-only ranking on the same indexed generation (no sparse fusion).
        def dense_retriever(query):
            vector = pipeline_base.embedder.embed(query)
            return pipeline_base.store.search(vector, args.top_k, None, pipeline_base.config.min_score)

        dense_summary, dense_rows, dense_builtin = evaluate_retrieval_variant(
            "dense", dense_retriever, questions, args.top_k, answer_chunks_by_qid)

        def hybrid_retriever(query):
            return pipeline_base.retrieve(query)

        hybrid_summary, hybrid_rows, hybrid_builtin = evaluate_retrieval_variant(
            "hybrid", hybrid_retriever, questions, args.top_k, answer_chunks_by_qid)

        hybrid_ce_summary, hybrid_ce_rows, hybrid_ce_builtin = evaluate_retrieval_variant(
            "hybrid_ce", hybrid_ce_retriever, questions, args.top_k, answer_chunks_by_qid)
        print(f"[retrieval] dense p@1={dense_summary['paragraph_hit@1']:.3f} p@5={dense_summary['paragraph_hit@5']:.3f}; "
              f"hybrid p@1={hybrid_summary['paragraph_hit@1']:.3f} p@5={hybrid_summary['paragraph_hit@5']:.3f}; "
              f"hybrid+ce p@1={hybrid_ce_summary['paragraph_hit@1']:.3f} p@5={hybrid_ce_summary['paragraph_hit@5']:.3f}", flush=True)
        retrieval_payload = {
            "dense": {"metrics": dense_summary, "rcag_builtin": dense_builtin},
            "hybrid": {"metrics": hybrid_summary, "rcag_builtin": hybrid_builtin},
            "hybrid_ce": {"metrics": hybrid_ce_summary, "rcag_builtin": hybrid_ce_builtin},
        }

    per_query = {}
    for question in questions:
        if loaded_retrieval is not None:
            retrieval_rows = loaded_retrieval_rows[question["id"]]
        else:
            retrieval_rows = {
                "dense": next(row for row in dense_rows if row["id"] == question["id"]),
                "hybrid": next(row for row in hybrid_rows if row["id"] == question["id"]),
                "hybrid_ce": next(row for row in hybrid_ce_rows if row["id"] == question["id"]),
            }
        per_query[question["id"]] = {
            "id": question["id"],
            "paragraph_index": question["paragraph_index"],
            "title": question["title"],
            "question": question["question"],
            "gold_answers": question["gold_answers"],
            "gold_answer_start": question["gold_answer_start"],
            "gold_chunk_ids": question["gold_chunk_ids"],
            "retrieval": retrieval_rows,
        }

    results = {
        "schema_version": 1,
        "dataset": {
            "path": str(dataset_path),
            "sha256": dataset_sha256,
            "bytes": len(dataset_bytes),
            "version": payload.get("version"),
            "articles": len(payload["data"]),
            "paragraphs": len(paragraphs),
            "questions_total": sum(len(paragraph["qas"]) for paragraph in paragraphs),
        },
        "sample": {
            "seed": args.seed,
            "requested": args.sample_size,
            "size": len(questions),
            "ids": [question["id"] for question in questions],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "rcag": __import__("rcag").__version__,
            "torch_threads": __import__("torch").get_num_threads(),
        },
        "config": {
            "chunk_size": 900,
            "chunk_overlap": 120,
            "top_k": args.top_k,
            "retrieval_mode": "hybrid",
            "embedder": "sentence-transformers/all-MiniLM-L6-v2",
            "reranker": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            "index": {
                "documents": index_result.get("documents"),
                "chunks": index_result.get("chunks"),
                "generation_id": index_result.get("generation_id"),
                "store_path": store_path,
            },
        },
        "retrieval": retrieval_payload,
    }

    if not args.skip_extractive:
        print("[extractive] loading", args.extractive_model, flush=True)
        reader = ExtractiveReader(args.extractive_model)
        extractive_generator = ExtractiveQAGenerator(reader)
        pipeline_extractive = RAGPipeline(
            build_config(workdir, reranker=True, context_max_chars=24000),
            generator=extractive_generator,
        )
        pipeline_extractive.load_index()
        extractive_records = []
        oracle_records = []
        for position, question in enumerate(questions, 1):
            started_at = time.perf_counter()
            result = pipeline_extractive.invoke(question["question"])
            elapsed = time.perf_counter() - started_at
            context = extractive_generator.last_context or ""
            em, f1 = squad_scores(result.answer, question["gold_answers"])
            record = {
                "answer": result.answer,
                "em": em,
                "f1": f1,
                "gold_answer_in_context_exact": contains_normalized(context, question["gold_answer"]),
                "prediction_in_context_exact": contains_normalized(context, result.answer),
                "prediction_token_support": token_support(context, result.answer),
                "sources": result.sources,
                "seconds": elapsed,
                "diagnostics": {key: value for key, value in result.diagnostics.items() if key != "trace"},
            }
            extractive_records.append(record)
            per_query[question["id"]]["extractive_retrieved"] = record
            if not args.skip_oracle:
                oracle_started = time.perf_counter()
                oracle_answer = reader.answer(question["question"], question["cleaned_context"])
                oracle_elapsed = time.perf_counter() - oracle_started
                oracle_em, oracle_f1 = squad_scores(oracle_answer, question["gold_answers"])
                oracle_record = {
                    "answer": oracle_answer,
                    "em": oracle_em,
                    "f1": oracle_f1,
                    "gold_answer_in_context_exact": contains_normalized(question["cleaned_context"], question["gold_answer"]),
                    "prediction_in_context_exact": contains_normalized(question["cleaned_context"], oracle_answer),
                    "prediction_token_support": token_support(question["cleaned_context"], oracle_answer),
                    "seconds": oracle_elapsed,
                }
                oracle_records.append(oracle_record)
                per_query[question["id"]]["extractive_oracle"] = oracle_record
            if position % 25 == 0 or position == len(questions):
                print(f"[extractive] {position}/{len(questions)}", flush=True)
        results["extractive"] = {
            "model": args.extractive_model,
            "reader": "DistilBERT SQuAD sliding window max_length=384 stride=128",
            "retrieved_context": summarize_answers(extractive_records),
            "gold_context_oracle": summarize_answers(oracle_records) if oracle_records else {"n": 0},
        }
        print(f"[extractive] retrieved EM={results['extractive']['retrieved_context']['exact_match']:.3f} "
              f"F1={results['extractive']['retrieved_context']['f1']:.3f}; "
              f"oracle EM={results['extractive']['gold_context_oracle'].get('exact_match', 0):.3f}", flush=True)

    if not args.skip_generation:
        print("[generation] loading", args.llm_model, flush=True)
        local_server = LocalSeq2SeqChatServer(args.llm_model)
        base_url = local_server.start()
        generation_config = build_config(workdir, reranker=True, context_max_chars=1800)
        generation_config.llm_base_url = base_url
        generation_config.llm_model = args.llm_model
        generation_config.llm_max_tokens = 32
        generation_config.llm_timeout = 120.0
        generation_config.system_prompt = "Answer the question with a short phrase using only the context. If the context does not contain the answer, say unanswerable."
        pipeline_llm = RAGPipeline(generation_config)
        pipeline_llm.load_index()
        recording = RecordingGenerator(pipeline_llm.generator)
        pipeline_llm.generator = recording
        generation_questions = questions[:args.generation_limit] if args.generation_limit else questions
        generation_records = []
        try:
            for position, question in enumerate(generation_questions, 1):
                started_at = time.perf_counter()
                result = pipeline_llm.invoke(question["question"])
                elapsed = time.perf_counter() - started_at
                context = recording.last_context or ""
                em, f1 = squad_scores(result.answer, question["gold_answers"])
                record = {
                    "answer": result.answer,
                    "em": em,
                    "f1": f1,
                    "gold_answer_in_context_exact": contains_normalized(context, question["gold_answer"]),
                    "prediction_in_context_exact": contains_normalized(context, result.answer),
                    "prediction_token_support": token_support(context, result.answer),
                    "sources": result.sources,
                    "seconds": elapsed,
                    "context_chars": len(context),
                    "diagnostics": {key: value for key, value in result.diagnostics.items() if key != "trace"},
                }
                generation_records.append(record)
                per_query[question["id"]]["generation"] = record
                if position % 25 == 0 or position == len(generation_questions):
                    print(f"[generation] {position}/{len(generation_questions)}", flush=True)
        finally:
            local_server.stop()
        usage_prompt = [record["diagnostics"].get("model_usage") or {} for record in generation_records]
        results["generation"] = {
            "model": args.llm_model,
            "server": "local OpenAI-compatible chat-completions wrapper around AutoModelForSeq2SeqLM",
            "context_max_chars": 1800,
            "reranker_top_k": 5,
            "retrieved_context": summarize_answers(generation_records),
            "mean_context_chars": sum(record["context_chars"] for record in generation_records) / len(generation_records),
            "mean_prompt_tokens": sum(item.get("prompt_tokens") or 0 for item in usage_prompt) / len(usage_prompt),
            "mean_completion_tokens": sum(item.get("completion_tokens") or 0 for item in usage_prompt) / len(usage_prompt),
        }
        print(f"[generation] EM={results['generation']['retrieved_context']['exact_match']:.3f} "
              f"F1={results['generation']['retrieved_context']['f1']:.3f}", flush=True)

    results["per_query"] = [per_query[question["id"]] for question in questions]
    results["wall_seconds"] = time.time() - started
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[done] wrote {output_path} wall_seconds={results['wall_seconds']:.1f}", flush=True)
    pipeline_base.close()
    pipeline_ce.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
