"""Second step of search: a model reads the question together with each candidate and sorts them again."""

import gc
from collections.abc import Callable
from pathlib import Path

from search_pipeline.embed import Item

RERANKER_DIR = Path("data/models/Qwen3-VL-Reranker-2B")
CANDIDATES = 15
BATCH = 2
PROMPT = "Retrieve images or text relevant to the user's query."  # from the model card

Score = Callable[[str, list[Item]], list[float]]


def rerank(ranking: list[int], scores: dict[int, float], top: int) -> list[int]:
    """Sort the first `top` chunks by score. The rest keep their order below them."""
    return sorted(ranking[:top], key=lambda index: -scores[index]) + ranking[top:]


def load_reranker(model_dir: Path, store_dir: Path) -> Score:
    import torch
    from PIL import Image
    from sentence_transformers import CrossEncoder

    if not model_dir.is_dir():  # the library would take the path for a name to download
        raise FileNotFoundError(f"no reranker in {model_dir}")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        gc.collect()
        torch.mps.empty_cache()  # gives back the memory of the embedding model
    model = CrossEncoder(str(model_dir), device=device, model_kwargs={"dtype": torch.float16})

    def score(question: str, items: list[Item]) -> list[float]:
        # Opened here, because the library reports a missing file as an unsupported image format.
        documents = [
            {"text": text, "image": Image.open(store_dir / image).convert("RGB")} if image else text
            for text, image in items
        ]
        pairs = [(question, document) for document in documents]
        scores = model.predict(pairs, prompt=PROMPT, batch_size=BATCH, show_progress_bar=False)
        if not all(value == value for value in scores):
            raise RuntimeError("the reranker returned a broken score")
        return [float(value) for value in scores]

    return score
