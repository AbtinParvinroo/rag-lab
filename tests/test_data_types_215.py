"""Data-type completeness and retrieval-quality tests for RCAG 2.15.0.

Covers the image, binary-blob and tabular contracts end to end (ingestion,
transport codec, remote endpoint, graph execution) plus the Unicode-aware
tokenizer and BM25 lexical reranker upgrades.
"""
from __future__ import annotations

import hashlib
import threading
from http.server import HTTPServer
from types import SimpleNamespace

import pytest

from rcag.compiler.dag_v2 import compile_graph_definition
from rcag.contracts.dynamic import PortContract
from rcag.contracts.stage_io import (
    BlobBatch, BlobRecord, ImageBatch, ImageRecord, TableBatch, VectorBatch,
)
from rcag.core import Chunk, ComponentError, ConfigurationError, RetrievedChunk
from rcag.runtime.graph_runtime import GraphRuntime
from rcag.stages.builtin_processors import BUILTIN_PROCESSORS
from rcag.transport import RemoteStageClient, SafeJSONCodec, make_remote_stage_handler


def _png(width: int, height: int, extra: bytes = b"") -> bytes:
    return (b"\x89PNG\r\n\x1a\n" + b"\x00\x00\x00\rIHDR"
            + width.to_bytes(4, "big") + height.to_bytes(4, "big")
            + b"\x08\x02\x00\x00\x00" + b"\x00" * 4 + extra)


def _jpeg(width: int, height: int) -> bytes:
    app0 = b"\xff\xe0" + (16).to_bytes(2, "big") + b"JFIF\x00" + b"\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof0 = (b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08" + height.to_bytes(2, "big")
            + width.to_bytes(2, "big") + b"\x03" + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01")
    return b"\xff\xd8" + app0 + sof0 + b"\xff\xd9"


def _gif(width: int, height: int) -> bytes:
    return b"GIF89a" + width.to_bytes(2, "little") + height.to_bytes(2, "little") + b"\x00" * 6


def _bmp(width: int, height: int) -> bytes:
    return (b"BM" + b"\x00" * 12 + (40).to_bytes(4, "little")
            + width.to_bytes(4, "little", signed=True) + height.to_bytes(4, "little", signed=True) + b"\x00" * 8)


def _webp_vp8x(width: int, height: int) -> bytes:
    return (b"RIFF" + (22).to_bytes(4, "little") + b"WEBP" + b"VP8X" + (10).to_bytes(4, "little")
            + b"\x00" * 4 + (width - 1).to_bytes(3, "little") + (height - 1).to_bytes(3, "little"))


def _webp_vp8l(width: int, height: int) -> bytes:
    bits = (width - 1) | ((height - 1) << 14)
    return (b"RIFF" + (26).to_bytes(4, "little") + b"WEBP" + b"VP8L" + (10).to_bytes(4, "little")
            + b"\x2f" + bits.to_bytes(4, "little") + b"\x00" * 5)


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------

def test_image_contract_validates_payload_identity_and_dimensions():
    good = ImageRecord("i1", "d1", "a.png", _png(4, 3), "image/png", 4, 3, {"k": "v"})
    batch = ImageBatch((good,))
    assert batch.images[0] is good
    with pytest.raises(ConfigurationError):
        ImageRecord("i1", "d1", "a.png", b"", "image/png", 4, 3)
    with pytest.raises(ConfigurationError):
        ImageRecord("i1", "d1", "a.png", _png(4, 3), "image/svg+xml", 4, 3)
    with pytest.raises(ConfigurationError):
        ImageRecord("i1", "d1", "a.png", _png(4, 3), "image/png", 0, 3)
    with pytest.raises(ConfigurationError):
        ImageBatch((good, good))
    with pytest.raises(ConfigurationError):
        ImageBatch(("not-an-image",))
    with pytest.raises(ComponentError):
        PortContract("ImageBatch").validate(b"raw", stage="s", port="p")
    PortContract("ImageBatch").validate(batch, stage="s", port="p")


def test_blob_and_table_contracts_validate_cells_and_rows():
    blob = BlobRecord("b1", "s.bin", "s.bin", "application/octet-stream", b"\x00\x01", {"size": 2})
    assert BlobBatch((blob,)).blobs == (blob,)
    with pytest.raises(ConfigurationError):
        BlobRecord("b1", "s.bin", "s.bin", "NOT A MIME", b"x")
    with pytest.raises(ConfigurationError):
        BlobRecord("b1", "s.bin", "s.bin", "application/octet-stream", b"")
    with pytest.raises(ConfigurationError):
        BlobBatch((blob, blob))

    table = TableBatch(("name", "score"), (("ada", 1.5), ("grace", None)), "t.csv", {"rows": 2})
    assert table.rows == (("ada", 1.5), ("grace", None))
    assert table.columns == ("name", "score")
    with pytest.raises(ConfigurationError):
        TableBatch(("a", "b"), (("only-one",),))
    with pytest.raises(ConfigurationError):
        TableBatch(("a",), ((float("nan"),),))
    with pytest.raises(ConfigurationError):
        TableBatch(("a",), ((object(),),))
    with pytest.raises(ConfigurationError):
        TableBatch(("a", "a"), (("x", "y"),))
    with pytest.raises(ConfigurationError):
        TableBatch((), ())
    with pytest.raises(ComponentError):
        PortContract("TableBatch").validate([], stage="s", port="p")


# ---------------------------------------------------------------------------
# Ingestion: images, blobs, tables
# ---------------------------------------------------------------------------

def test_image_sniffing_parses_headers_for_all_supported_formats():
    from rcag.stages.ingestion.media import sniff_image
    assert sniff_image(_png(320, 240)) == ("image/png", 320, 240)
    assert sniff_image(_jpeg(640, 480)) == ("image/jpeg", 640, 480)
    assert sniff_image(_gif(16, 9)) == ("image/gif", 16, 9)
    assert sniff_image(_bmp(100, 50)) == ("image/bmp", 100, 50)
    assert sniff_image(_webp_vp8x(800, 600)) == ("image/webp", 800, 600)
    assert sniff_image(_webp_vp8l(33, 44)) == ("image/webp", 33, 44)
    assert sniff_image(b"not an image") is None
    assert sniff_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * 30) is None


def test_image_files_ingests_directory_with_deterministic_metadata(tmp_path):
    from rcag.stages.ingestion.media import image_files
    (tmp_path / "a.png").write_bytes(_png(12, 8))
    (tmp_path / "b.jpg").write_bytes(_jpeg(40, 30))
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "broken.png").write_bytes(b"not really a png")
    with pytest.raises(ComponentError, match="Unrecognized or malformed image"):
        image_files(tmp_path)
    (tmp_path / "broken.png").unlink()
    first = image_files(tmp_path)
    second = image_files(tmp_path)
    assert first == second
    assert [item.mime for item in first.images] == ["image/png", "image/jpeg"]
    assert [(item.width, item.height) for item in first.images] == [(12, 8), (40, 30)]
    png = first.images[0]
    assert png.metadata["sha256"] == hashlib.sha256(_png(12, 8)).hexdigest()
    assert png.metadata["filename"] == "a.png"
    assert png.doc_id == png.image_id and len(png.image_id) == 64
    with pytest.raises(ComponentError, match="size limit"):
        image_files(tmp_path, max_file_bytes=20)
    with pytest.raises(ConfigurationError):
        image_files(tmp_path, max_file_bytes=0)


def test_blob_files_captures_binary_payloads_with_mime_sniffing(tmp_path):
    from rcag.stages.ingestion.media import blob_files
    (tmp_path / "doc.pdf").write_bytes(b"%PDF-1.7\nbinary\x00payload")
    (tmp_path / "notes.txt").write_text("plain text", encoding="utf-8")
    (tmp_path / "data.unknown").write_bytes(b"\x00\xff\x01\x02")
    batch = blob_files(tmp_path)
    by_name = {blob.filename: blob for blob in batch.blobs}
    assert by_name["doc.pdf"].mime == "application/pdf"
    assert by_name["notes.txt"].mime == "text/plain"
    assert by_name["data.unknown"].mime == "application/octet-stream"
    assert by_name["doc.pdf"].data.startswith(b"%PDF-1.7")
    assert len({blob.blob_id for blob in batch.blobs}) == 3
    assert blob_files(tmp_path) == batch


def test_table_files_infers_types_without_mangling_identifiers(tmp_path):
    from rcag.stages.ingestion.media import table_files
    (tmp_path / "people.csv").write_text(
        "name,zip,age,score,active,note\n"
        "Ada,01234,36,9.5,true,first\n"
        "Grace,02139,45,,false,\n", encoding="utf-8")
    table = table_files(tmp_path)
    assert table.columns == ("name", "zip", "age", "score", "active", "note")
    assert table.metadata["column_types"] == {
        "name": "str", "zip": "str", "age": "int", "score": "float", "active": "bool", "note": "str"}
    assert table.rows == (
        ("Ada", "01234", 36, 9.5, True, "first"),
        ("Grace", "02139", 45, None, False, ""),
    )
    assert table.metadata["row_count"] == 2


def test_table_files_supports_tsv_autodetect_headerless_and_validation(tmp_path):
    from rcag.stages.ingestion.media import table_files
    (tmp_path / "values.tsv").write_text("x\ty\n1\t2.5\n3\t4.5\n", encoding="utf-8")
    tsv = table_files(tmp_path)
    assert tsv.columns == ("x", "y") and tsv.rows == ((1, 2.5), (3, 4.5))
    (tmp_path / "values.tsv").unlink()
    (tmp_path / "headerless.csv").write_text("1,alpha\n2,beta\n", encoding="utf-8")
    headerless = table_files(tmp_path, has_header=False)
    assert headerless.columns == ("column_1", "column_2")
    assert headerless.rows == ((1, "alpha"), (2, "beta"))
    assert headerless.metadata["column_types"] == {"column_1": "int", "column_2": "str"}
    with pytest.raises(ComponentError, match="max_rows"):
        table_files(tmp_path, has_header=False, max_rows=1)
    (tmp_path / "headerless.csv").write_text("1,alpha\n2,beta,extra\n", encoding="utf-8")
    with pytest.raises(ComponentError, match="Ragged"):
        table_files(tmp_path, has_header=False)
    (tmp_path / "headerless.csv").write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ComponentError, match="UTF-8"):
        table_files(tmp_path, has_header=False)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ComponentError, match="No supported table files"):
        table_files(empty)


def test_table_files_merges_directories_only_with_matching_headers(tmp_path):
    from rcag.stages.ingestion.media import table_files
    (tmp_path / "a.csv").write_text("id,value\n1,10\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("id,value\n2,20\n", encoding="utf-8")
    merged = table_files(tmp_path)
    assert merged.rows == ((1, 10), (2, 20)) and merged.metadata["files"] == ["a.csv", "b.csv"]
    (tmp_path / "c.csv").write_text("id,other\n3,30\n", encoding="utf-8")
    with pytest.raises(ComponentError, match="header mismatch"):
        table_files(tmp_path)


# ---------------------------------------------------------------------------
# Downstream bridges: table -> documents, blob -> documents, image -> OCR / CLIP
# ---------------------------------------------------------------------------

def test_table_to_documents_renders_self_describing_rows():
    run = BUILTIN_PROCESSORS[("transform", "table-to-documents")]
    table = TableBatch(("name", "score", "active"), (("Ada", 9.5, True), ("Grace", None, False)), "scores.csv", {"row_count": 2})
    documents = run({"tables": table}, {}, SimpleNamespace(stage_id="t2d"))["documents"].documents
    assert [doc.text for doc in documents] == [
        "name: Ada | score: 9.5 | active: true",
        "name: Grace | score:  | active: false",
    ]
    assert documents[0].metadata["row_index"] == 0 and documents[1].metadata["row_index"] == 1
    assert documents[0].doc_id == documents[0].metadata["row_id"]
    again = run({"tables": table}, {}, SimpleNamespace(stage_id="t2d"))["documents"].documents
    assert [doc.doc_id for doc in documents] == [doc.doc_id for doc in again]
    assert run({"tables": TableBatch(("a",), ()), }, {}, SimpleNamespace(stage_id="t2d"))["documents"].documents == ()


def test_blob_text_decodes_strict_text_and_rejects_binary():
    run = BUILTIN_PROCESSORS[("parsing", "blob-text")]
    text_blob = BlobRecord("b1", "note.txt", "note.txt", "text/plain", "héllo wörld".encode("utf-8"), {"suffix": ".txt"})
    docs = run({"blobs": BlobBatch((text_blob,))}, {}, SimpleNamespace(stage_id="b2t"))["documents"].documents
    assert len(docs) == 1 and docs[0].text == "héllo wörld"
    assert docs[0].doc_id == "b1" and docs[0].metadata["filename"] == "note.txt"
    binary = BlobRecord("b2", "x.bin", "x.bin", "application/octet-stream", b"\xff\xfe\x00\x80", {})
    with pytest.raises(ComponentError, match="cannot be decoded"):
        run({"blobs": BlobBatch((binary,))}, {}, SimpleNamespace(stage_id="b2t"))


def test_image_ocr_uses_injected_optional_dependencies(monkeypatch):
    import sys
    import types
    run = BUILTIN_PROCESSORS[("parsing", "image-ocr")]
    seen = {}

    class Handle:
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    class FakeImage:
        @staticmethod
        def open(stream):
            seen["bytes"] = stream.read()
            return Handle()

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = FakeImage
    fake_tesseract = types.ModuleType("pytesseract")
    fake_tesseract.image_to_string = lambda handle, lang="eng": f"Invoice total 42 [{lang}]"
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tesseract)

    image = ImageRecord("i1", "d1", "scan.png", _png(10, 20), "image/png", 10, 20, {"filename": "scan.png"})
    documents = run({"images": ImageBatch((image,))}, {"lang": "eng"}, SimpleNamespace(stage_id="ocr"))["documents"].documents
    assert len(documents) == 1
    assert "Invoice total 42 [eng]" in documents[0].text
    assert documents[0].metadata["ocr"] is True and documents[0].metadata["image_id"] == "i1"
    assert seen["bytes"] == _png(10, 20)


def test_empty_image_ocr_and_clip_return_empty_batches(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "pytesseract", None)
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    empty = ImageBatch(())
    ocr = BUILTIN_PROCESSORS[("parsing", "image-ocr")]({"images": empty}, {}, SimpleNamespace(stage_id="ocr"))
    assert ocr["documents"].documents == ()
    clip = BUILTIN_PROCESSORS[("embedding", "image-clip")]({"images": empty}, {}, SimpleNamespace(stage_id="clip"))
    assert clip["vectors"] == VectorBatch((), (), ())


def test_image_clip_uses_injected_optional_dependencies(monkeypatch):
    import sys
    import types
    run = BUILTIN_PROCESSORS[("embedding", "image-clip")]

    class Converted:
        def copy(self): return "rgb-image"

    class Handle:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def convert(self, mode): return Converted()

    class FakeImage:
        @staticmethod
        def open(stream):
            return Handle()

    class FakeRows:
        def __iter__(self):
            return iter([types.SimpleNamespace(tolist=lambda: [0.6, 0.8])])

    class FakeModel:
        def __init__(self, name): self.name = name
        def encode(self, images, **kwargs):
            assert kwargs["normalize_embeddings"] is True and images == ["rgb-image"]
            return FakeRows()

    fake_pil = types.ModuleType("PIL")
    fake_pil.Image = FakeImage
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "PIL", fake_pil)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    image = ImageRecord("i1", "d1", "a.png", _png(4, 4), "image/png", 4, 4, {"filename": "a.png"})
    vectors = run({"images": ImageBatch((image,))}, {"model_name": "clip-ViT-B-32", "batch_size": 4}, SimpleNamespace(stage_id="clip"))["vectors"]
    assert vectors.ids == ("i1",) and vectors.vectors == ((0.6, 0.8),)
    assert vectors.metadata[0]["embedding_method"] == "clip" and vectors.metadata[0]["semantic_embedding"] is True


# ---------------------------------------------------------------------------
# Transport: codec, graph execution, remote endpoint
# ---------------------------------------------------------------------------

def test_codec_round_trips_media_and_table_batches_with_tagged_bytes():
    codec = SafeJSONCodec()
    image = ImageBatch((ImageRecord("i1", "d1", "a.png", _png(5, 6), "image/png", 5, 6, {"filename": "a.png"}),))
    blob = BlobBatch((BlobRecord("b1", "s.bin", "s.bin", "application/octet-stream", b"\x00\x01\xff\x10", {"size": 4}),))
    table = TableBatch(("n", "v", "ok"), ((1, 2.5, True), (2, None, False)), "t.csv", {"row_count": 2})
    for value in (image, blob, table):
        restored = codec.loads(codec.dumps(value))
        assert type(restored) is type(value) and restored == value
    raw = codec.dumps(blob)
    assert b"b64" in raw and b"\x00\x01\xff\x10" not in raw
    with pytest.raises(ComponentError):
        codec.loads(b'{"schema_version":1,"value":{"__rcag_wire_type__":"bytes","b64":"!!!"}}')


def test_python_bytes_round_trip_and_cyclic_or_unknown_values_stay_rejected():
    codec = SafeJSONCodec()
    payload = bytes(range(256))
    assert codec.loads(codec.dumps(payload)) == payload
    with pytest.raises(ComponentError):
        codec.dumps(bytearray(b"abc"))


def test_schema_v2_graph_moves_images_and_tables_across_json_boundary(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "a.png").write_bytes(_png(7, 5))
    plan = {
        "schema_version": "2",
        "pipeline": {"id": "image_pipeline", "config": {"max_workers": 1, "transport": {
            "mode": "json", "inline_threshold_bytes": 64, "max_payload_bytes": 2_000_000}}},
        "stages": [
            {"id": "path", "type": "literal", "method": "value", "config": {"value": str(images)}},
            {"id": "ingest", "type": "ingestion", "method": "image-files", "config": {"max_file_bytes": 100_000}},
        ],
        "connections": [{"from": "path.value", "to": "ingest.path"}],
        "outputs": [{"from": "ingest.images", "name": "images"}],
    }
    result = GraphRuntime(compile_graph_definition(plan)).run({})
    assert result.status == "succeeded", result.diagnostics
    batch = result.outputs["images"]
    assert isinstance(batch, ImageBatch) and batch.images[0].width == 7 and batch.images[0].height == 5
    assert batch.images[0].data == _png(7, 5)

    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "people.csv").write_text("name,age\nAda,36\nGrace,45\n", encoding="utf-8")
    table_plan = {
        "schema_version": "2",
        "pipeline": {"id": "table_pipeline", "config": {"max_workers": 1, "transport": {
            "mode": "artifact", "inline_threshold_bytes": 64, "max_payload_bytes": 2_000_000}}},
        "stages": [
            {"id": "path", "type": "literal", "method": "value", "config": {"value": str(tables)}},
            {"id": "ingest", "type": "ingestion", "method": "table-files", "config": {}},
            {"id": "render", "type": "transform", "method": "table-to-documents", "config": {}},
        ],
        "connections": [
            {"from": "path.value", "to": "ingest.path"},
            {"from": "ingest.tables", "to": "render.tables"},
        ],
        "outputs": [{"from": "render.documents", "name": "documents"}],
    }
    outcome = GraphRuntime(compile_graph_definition(table_plan), transfer_root=str(tmp_path / "transfer")).run({})
    assert outcome.status == "succeeded", outcome.diagnostics
    documents = outcome.outputs["documents"].documents
    assert [doc.text for doc in documents] == ["name: Ada | age: 36", "name: Grace | age: 45"]
    assert not list((tmp_path / "transfer").glob("*/"))


def test_remote_stage_endpoint_invokes_image_ingestion_with_typed_contracts(tmp_path, monkeypatch):
    from rcag.stages.catalog import standard_catalog

    monkeypatch.setenv("RCAG_TEST_STAGE_TOKEN", "data-type-secret")
    directory = tmp_path / "images"
    directory.mkdir()
    (directory / "tiny.png").write_bytes(_png(3, 2))
    handler = make_remote_stage_handler(
        standard_catalog(), stage_method_ids=["ingestion/image-files"],
        token_env="RCAG_TEST_STAGE_TOKEN")
    server = HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = RemoteStageClient(
            f"http://127.0.0.1:{server.server_port}/v1/stages/invoke",
            expected_outputs={"images": PortContract("ImageBatch")},
            token_env="RCAG_TEST_STAGE_TOKEN", allow_insecure_local=True)
        result = client.invoke("ingestion/image-files", inputs={"path": str(directory)},
                               config={"max_file_bytes": 100_000}, trace_id="image-endpoint-test")
        batch = result["images"]
        assert isinstance(batch, ImageBatch) and batch.images[0].mime == "image/png"
        assert batch.images[0].data == _png(3, 2)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


# ---------------------------------------------------------------------------
# Retrieval quality: Unicode normalization, BM25 reranker
# ---------------------------------------------------------------------------

def test_unicode_normalization_unifies_persian_and_arabic_orthographic_variants():
    from rcag.stages.retrieval.textnorm import normalize_text, tokenize
    assert normalize_text("كِتاب") == normalize_text("کتاب")
    assert normalize_text("میرود") == normalize_text("میرود")
    assert normalize_text("سالم ۱۲۳") == "سالم 123"
    assert tokenize("Hello, WORLD! café") == ["hello", "world", "café"]
    with pytest.raises(ConfigurationError):
        tokenize(123)


def test_bm25_and_tfidf_share_normalized_tokens_for_persian_text(tmp_path):
    from rcag.sparse import BM25Index
    from rcag.stages.embedding.models import TfidfEmbedder
    index = BM25Index(str(tmp_path / "bm25.sqlite"))
    try:
        chunk = Chunk("c1", "d1", "کتابخانه دیجیتال دانشگاه آزاد", 0, 31, {"source": "fa.txt"})
        index.replace_all([chunk])
        assert index.search("كتابخانه") and index.search("كتابخانه")[0].chunk_id == "c1"
    finally:
        index.close()
    embedder = TfidfEmbedder().fit(["كتابخانه دانشگاه"])
    first = embedder.embed("کتابخانه")
    second = embedder.embed("كتابخانه")
    assert first == second and any(value > 0 for value in first)


def test_bm25_lexical_reranker_penalizes_length_and_rewards_term_rarity():
    from rcag.retrieval import LexicalReranker
    query = "alpha"
    short = RetrievedChunk("short", "d", "alpha", 0.1, "s")
    padded = RetrievedChunk("padded", "d", "alpha " + " ".join(["filler"] * 60), 0.9, "s")
    ranked = LexicalReranker().rerank(query, [padded, short])
    assert [item.chunk_id for item in ranked] == ["short", "padded"]
    assert ranked[0].score > ranked[1].score > 0
    # Equal-length candidates that both contain the query term score identically.
    left = RetrievedChunk("left", "d", "alpha beta", 0.9, "s")
    right = RetrievedChunk("right", "d", "alpha gamma", 0.5, "s")
    common = LexicalReranker().rerank("alpha", [left, right])
    assert common[0].score == pytest.approx(common[1].score) and common[0].score > 0
    with pytest.raises(ValueError):
        LexicalReranker(k1=0)
    with pytest.raises(ValueError):
        LexicalReranker(b=1.5)


def test_reranking_lexical_stage_accepts_bm25_parameters():
    run = BUILTIN_PROCESSORS[("reranking", "lexical")]
    evidence = [RetrievedChunk("b", "d", "beta gamma", 0.9, "s"), RetrievedChunk("a", "d", "alpha beta alpha", 0.1, "s")]
    ranked = run({"query": "alpha", "evidence": evidence}, {"query_weight": 1.0, "k1": 1.2, "b": 0.75},
                 SimpleNamespace(stage_id="rerank"))["evidence"]
    assert ranked[0].chunk_id == "a" and ranked[0].score > ranked[1].score
