"""Optional CLIP image embeddings through sentence-transformers and Pillow."""
from __future__ import annotations

from rcag.contracts.stage_io import ImageBatch, VectorBatch
from rcag.core import ComponentError, ConfigurationError


def embed_images_clip(images: ImageBatch, *, model_name: str = "clip-ViT-B-32",
                      batch_size: int = 16) -> VectorBatch:
    if not isinstance(images, ImageBatch):
        raise ComponentError("image-clip requires an ImageBatch input")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ConfigurationError("image-clip model_name must be a non-empty string")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ConfigurationError("image-clip batch_size must be an integer in 1..1024")
    records = images.images
    if not records:
        return VectorBatch((), (), ())
    try:
        import io
        from PIL import Image
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ComponentError("image-clip requires the optional 'sentence-transformers' and Pillow dependencies.") from exc
    opened = []
    for record in records:
        try:
            with Image.open(io.BytesIO(record.data)) as handle:
                opened.append(handle.convert("RGB").copy())
        except Exception as exc:
            raise ComponentError(f"Unable to decode image '{record.source}': {type(exc).__name__}.") from exc
    try:
        model = SentenceTransformer(model_name)
        encoded = model.encode(opened, batch_size=batch_size, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
    except Exception as exc:
        raise ComponentError(f"CLIP image embedding failed: {type(exc).__name__}.") from exc
    rows = [[float(value) for value in row.tolist()] for row in encoded]
    if len(rows) != len(records):
        raise ComponentError("CLIP embedder output count mismatch")
    metadata = tuple(
        {**record.metadata, "doc_id": record.doc_id, "source": record.source,
         "image_id": record.image_id, "mime": record.mime, "width": record.width,
         "height": record.height, "embedding_method": "clip",
         "model_name": model_name, "semantic_embedding": True}
        for record in records
    )
    return VectorBatch(tuple(record.image_id for record in records),
                       tuple(tuple(row) for row in rows), metadata)
