"""Remember reranker scores between test runs, because reading every chunk takes minutes."""

import hashlib
import json
import time
from pathlib import Path

from search_pipeline.embed import Item
from search_pipeline.rerank import PROMPT, Score


class SavedScores:
    """Keeps scores in a file after every question, so a stopped run can go on. Also times the model."""

    def __init__(self, score: Score, path: Path, model: str):
        self.score = score
        self.path = path
        self.model = model
        self.known: dict[str, float] = json.loads(path.read_text()) if path.exists() else {}
        self.seconds = 0.0
        self.chunks_read = 0

    def __call__(self, question: str, items: list[Item]) -> list[float]:
        keys = [hashlib.sha256(json.dumps([self.model, PROMPT, question, *item]).encode()).hexdigest() for item in items]
        new = {key: item for key, item in zip(keys, items, strict=True) if key not in self.known}
        if new:
            started = time.monotonic()
            scores = self.score(question, list(new.values()))
            self.seconds += time.monotonic() - started
            self.chunks_read += len(new)
            self.known |= dict(zip(new, scores, strict=True))
            partial = self.path.with_suffix(".partial")
            partial.write_text(json.dumps(self.known))
            partial.replace(self.path)
        return [self.known[key] for key in keys]
