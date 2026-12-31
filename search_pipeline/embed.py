"""Give every chunk a vector. Title and section path go on top of the body, and figures add their picture."""

import sqlite3
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

import numpy as np

MODEL_DIR = Path("data/models/Qwen3-VL-Embedding-2B")
RECIPE = "Qwen3-VL-Embedding-2B+title"  # change it when the model or embedding_input changes
BATCH = 4

Item = tuple[str, str | None]  # text, and image path relative to the store folder
Encode = Callable[[list[Item]], np.ndarray]


def embedding_input(title: str, section_path: str, body: str) -> str:
    heading = title if section_path in ("", title) else f"{title}\n{section_path}"
    return f"{heading}\n\n{body}"


def embed_missing(db: sqlite3.Connection, recipe: str, encode: Encode) -> int:
    """Fill in missing vectors and return how many. Each batch is saved, so a stopped run can go on.

    Different settings often make the same chunk. It is embedded once, and the vector is copied.
    """
    query = (
        "SELECT chunks.chunk_id, title, section_path, body, image_path, vector FROM chunks "
        "LEFT JOIN embeddings ON embeddings.chunk_id = chunks.chunk_id AND recipe = ?"
    )
    missing: dict[Item, list[str]] = defaultdict(list)
    known: dict[Item, bytes] = {}
    for chunk_id, title, section_path, body, image_path, vector in db.execute(query, (recipe,)):
        item = embedding_input(title, section_path, body), image_path
        if vector is None:
            missing[item].append(chunk_id)
        else:
            known[item] = vector

    def save(vectors: dict[Item, bytes]) -> None:
        rows = [(chunk_id, recipe, vector) for item, vector in vectors.items() for chunk_id in missing[item]]
        with db:
            db.executemany("INSERT INTO embeddings VALUES (?, ?, ?)", rows)

    save({item: known[item] for item in missing if item in known})
    new = sorted(missing.keys() - known.keys(), key=lambda item: (item[1] is not None, len(item[0]), item))
    for start in range(0, len(new), BATCH):  # sorted, because similar sizes need less padding
        batch = new[start : start + BATCH]
        save({item: v.astype(np.float32).tobytes() for item, v in zip(batch, encode(batch), strict=True)})
    return sum(map(len, missing.values()))


def load_encoder(model_dir: Path, store_dir: Path) -> Encode:
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if not model_dir.is_dir():  # the library would take the path for a name to download
        raise FileNotFoundError(f"no embedding model in {model_dir}")
    model = SentenceTransformer(str(model_dir), device=device, model_kwargs={"dtype": torch.float16})

    def encode(items: list[Item]) -> np.ndarray:
        inputs = [{"text": text, "image": str(store_dir / image)} if image else text for text, image in items]
        vectors = model.encode(inputs, batch_size=BATCH, normalize_embeddings=True, show_progress_bar=False)
        if not np.isfinite(vectors).all():
            raise RuntimeError("the model returned a broken vector")
        return vectors

    return encode
