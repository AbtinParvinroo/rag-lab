"""Deterministic fixtures for the practical RAG stage-line functional test.

Everything here is real local execution: a loopback OpenAI-compatible HTTP
server, a real SQLite-backed ``RAGPipeline``, a real ``IndexRegistry`` and a
real ``BoundedAgent`` with a registered trusted tool. No network services are
required; the HTTP server runs on 127.0.0.1 in this process.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from rcag.contracts.stage_io import (
    BlobBatch,
    BlobRecord,
    ChunkBatch,
    DocumentBatch,
    GenerationInput,
    GenerationOutput,
    ImageBatch,
    ImageRecord,
    QueryInput,
    RetrievalBatch,
    TableBatch,
    VectorBatch,
)
from rcag.core import Chunk, Document, RetrievedChunk
from rcag.index_handles import IndexRegistry
from rcag.pipeline import RAGConfig, RAGPipeline

FACT = "Ada Lovelace created notes about the Analytical Engine."
QUESTION = "What did Ada Lovelace create?"

TEXT_CORPUS = {
    "facts.txt": (
        f"{FACT}\n"
        "The Analytical Engine was designed by Charles Babbage.\n"
        "Ada Lovelace wrote the first published algorithm intended for a machine.\n"
        "This document records historical computing facts for retrieval tests.\n\n"
        "Charles Babbage designed the Difference Engine before the Analytical Engine.\n"
        "The notes by Ada Lovelace described how the Analytical Engine could compute Bernoulli numbers.\n"
    ),
    "notes.md": (
        "# Computing History\n\n"
        "## Analytical Engine\n"
        f"{FACT}\n"
        "The engine used punched cards inspired by the Jacquard loom.\n\n"
        "## Other machines\n"
        "The Difference Engine was a mechanical calculator.\n"
    ),
}
BLOB_CORPUS = {
    "plain.dat": (
        f"{FACT} The stored blob contains a UTF-8 document for decoding tests."
    ).encode("utf-8"),
}
TABLE_CORPUS = {
    "people.csv": (
        "name,contribution,year\n"
        "Ada Lovelace,notes about the Analytical Engine,1843\n"
        "Charles Babbage,designed the Analytical Engine,1837\n"
    )
}


def _embedding_for(text: str, dimensions: int = 32) -> list[float]:
    vector = [0.0] * dimensions
    tokens = re.findall(r"\w+", str(text).casefold(), flags=re.UNICODE)
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        vector[number % dimensions] += 1.0 if (number >> 63) == 0 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        return [1.0] + [0.0] * (dimensions - 1)
    return [value / norm for value in vector]


def _chat_answer(prompt: str) -> str:
    if "Decompose the user question" in prompt:
        return json.dumps({
            "queries": [
                "Ada Lovelace Analytical Engine notes",
                "Who designed the Analytical Engine?",
            ]
        })
    if "Extract explicit factual relations" in prompt:
        return json.dumps({
            "triples": [{
                "subject": "Ada Lovelace",
                "predicate": "created",
                "object": "notes about the Analytical Engine",
            }]
        })
    if "Write a short factual context prefix" in prompt:
        return "This chunk is from notes about Ada Lovelace and the Analytical Engine."
    if "Summarize the supplied source passages" in prompt:
        return FACT
    if "Write a hypothetical passage" in prompt:
        return FACT
    if "JSON object" in prompt:
        return json.dumps({"answer": FACT})
    if "Analytical Engine" in prompt:
        match = re.search(r"Chunk: ([^\]]+)", prompt)
        if match:
            return f"{FACT} [cite:{match.group(1)}]"
        return FACT
    return "I do not know."


class FixtureHandler(BaseHTTPRequestHandler):
    hits: list[dict] = []
    lock = threading.Lock()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path.endswith("/embeddings"):
            texts = body.get("input", [])
            data = [
                {"index": index, "embedding": _embedding_for(text)}
                for index, text in enumerate(texts)
            ]
            payload = json.dumps({
                "data": data,
                "usage": {"prompt_tokens": sum(len(str(t).split()) for t in texts)},
            }).encode("utf-8")
            with self.lock:
                self.__class__.hits.append({"path": self.path, "kind": "embeddings", "count": len(texts)})
        else:
            messages = body.get("messages", [])
            prompt = messages[-1]["content"] if messages else ""
            answer = _chat_answer(prompt)
            payload = json.dumps({
                "choices": [{"message": {"content": answer}}],
                "usage": {"total_tokens": 8},
            }).encode("utf-8")
            with self.lock:
                self.__class__.hits.append({
                    "path": self.path,
                    "kind": "chat",
                    "prompt_head": prompt[:80],
                })
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def start_fixture_server() -> tuple[ThreadingHTTPServer, str, threading.Thread]:
    FixtureHandler.hits = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FixtureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    return server, url, thread


def stop_fixture_server(server, thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def _tiny_png(path: Path) -> None:
    try:
        from PIL import Image
        image = Image.new("RGB", (64, 32), "white")
        image.save(path, format="PNG")
    except Exception:
        # Minimal valid PNG signature + IHDR is not required for image-clip
        # decoding here, but PIL is available in the verified test venv.
        path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)


def create_corpora(root: Path) -> dict[str, Path]:
    text_dir = root / "corpus_text"
    blob_dir = root / "corpus_blob"
    table_dir = root / "corpus_table"
    image_dir = root / "corpus_image"
    for directory in (text_dir, blob_dir, table_dir, image_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for name, content in TEXT_CORPUS.items():
        (text_dir / name).write_text(content, encoding="utf-8")
    for name, content in BLOB_CORPUS.items():
        (blob_dir / name).write_bytes(content)
    for name, content in TABLE_CORPUS.items():
        (table_dir / name).write_text(content, encoding="utf-8")
    _tiny_png(image_dir / "diagram.png")
    return {
        "text": text_dir,
        "blob": blob_dir,
        "table": table_dir,
        "image": image_dir,
    }


def build_rag(workdir: Path, llm_url: str, corpus_dir: Path) -> RAGPipeline:
    workdir.mkdir(parents=True, exist_ok=True)
    config = RAGConfig(
        database_path=str(workdir / "rag.sqlite3"),
        embedder_path=str(workdir / "tfidf.json"),
        llm_base_url=llm_url,
        llm_model="fixture-llm",
        llm_timeout=5.0,
        llm_max_tokens=128,
        retrieval_mode="hybrid",
        chunk_size=300,
        chunk_overlap=0,
        top_k=3,
        context_max_chars=4000,
        max_features=2000,
    )
    rag = RAGPipeline(config)
    rag.index(str(corpus_dir))
    return rag


def fixture_retrieved_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="fixture-chunk-1",
        doc_id="fixture-doc-1",
        text=FACT,
        score=0.9,
        source="fixture://facts.txt",
        metadata={"fixture": True},
    )


class FixtureAccessor:
    def retrieve(self, query: str):
        return [fixture_retrieved_chunk()]


def build_typed_inputs(corpora: dict[str, Path], image_bytes: bytes) -> dict:
    chunk = fixture_retrieved_chunk()
    document = Document("fixture-doc-1", FACT, "fixture://facts.txt", {"fixture": True})
    core_chunk = Chunk("fixture-chunk-1", "fixture-doc-1", FACT, 0, len(FACT))
    context = {
        "text": f"[Source: fixture://facts.txt | Chunk: fixture-chunk-1]\n{FACT}",
        "evidence": [chunk],
    }
    image = ImageRecord(
        image_id="fixture-image-1",
        doc_id="fixture-image-1",
        source="fixture://diagram.png",
        data=image_bytes,
        mime="image/png",
        width=64,
        height=32,
    )
    blob = BlobRecord(
        blob_id="fixture-blob-1",
        source="fixture://plain.dat",
        filename="plain.dat",
        mime="text/plain",
        data=FACT.encode("utf-8"),
    )
    table = TableBatch(
        columns=("name", "contribution"),
        rows=(("Ada Lovelace", "notes about the Analytical Engine"),),
        source="fixture://people.csv",
    )
    from rcag.agent import AgentResult

    return {
        "corpus_path": str(corpora["text"]),
        "blob_path": str(corpora["blob"]),
        "table_path": str(corpora["table"]),
        "image_path": str(corpora["image"]),
        "question": QUESTION,
        "metrics_result": {
            "retrieved_ids": ["c1", "c2", "c3"],
            "relevant_ids": ["c1"],
        },
        "json_left": {"a": 1},
        "json_right": {"b": 2},
        "text_left": "Ada",
        "text_right": "Lovelace",
        "typed_agent_result": AgentResult("succeeded", FACT, [], 0, 0.0),
        "typed_blob_batch": BlobBatch((blob,)),
        "typed_chunk_batch": ChunkBatch((core_chunk,)),
        "typed_context": context,
        "typed_document_batch": DocumentBatch((document,)),
        "typed_evidence": [chunk],
        "typed_generation_input": GenerationInput(QUESTION, context["text"]),
        "typed_generation_output": GenerationOutput(FACT, {"total_tokens": 4}),
        "typed_image_batch": ImageBatch((image,)),
        "typed_retrieval_batch": RetrievalBatch(QUESTION, (chunk,)),
        "typed_table_batch": table,
        "typed_vector_batch": VectorBatch(("fixture-chunk-1",), ((0.25, 0.5, 0.75, 1.0),)),
    }


def build_agent():
    from rcag.agent import AgentAction, BoundedAgent
    from rcag.tools import ToolExecutor, ToolSpec

    executor = ToolExecutor(max_iterations=10)

    def echo(value):
        return f"echo:{value}"

    def planner(task, observations):
        if not observations:
            return AgentAction("tool", "echo", {"value": task[:60]})
        return AgentAction("finish", answer=f"Agent completed: {observations[-1].value}")

    executor.register(ToolSpec("echo", echo, {"value": str}, "echo"))
    agent = BoundedAgent(planner, executor, permissions={"echo"}, max_steps=4, deadline_seconds=5.0)
    return executor, agent
