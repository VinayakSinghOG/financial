"""Phase 3: cross-encoder re-ranking of stage-1 candidates."""
import numpy as np
from sentence_transformers import CrossEncoder
from dense import chunk_text


class Reranker:
    def __init__(self, pid2text, name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.ce = CrossEncoder(name, max_length=512)
        self.text, self.cache = pid2text, {}

    def score(self, query, pids):
        todo = [p for p in pids if (query, p) not in self.cache]
        pairs, owner = [], []
        for p in todo:
            for c in chunk_text(self.text[p]):
                pairs.append((query, c))
                owner.append(p)
        if pairs:
            sc = self.ce.predict(pairs, batch_size=64, show_progress_bar=False)
            best = {}
            for p, s in zip(owner, sc):
                best[p] = max(best.get(p, -1e9), float(s))
            for p in todo:
                self.cache[(query, p)] = best[p]
        return [self.cache[(query, p)] for p in pids]

    def rerank(self, query, pids):
        sc = self.score(query, pids)
        return [pids[i] for i in np.argsort(sc)[::-1]]
