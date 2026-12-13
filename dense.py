"""Phase 2: dense retrieval (Sentence-BERT style bi-encoder) + ColBERT-style late interaction."""
import os
import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-small-en-v1.5"
QPREF = "Represent this sentence for searching relevant passages: "


def chunk_text(text, size=150, overlap=30):
    """Pages are longer than the encoder window, so split into overlapping word chunks."""
    w = text.split()
    if not w:
        return [""]
    out, i = [], 0
    while True:
        out.append(" ".join(w[i:i + size]))
        if i + size >= len(w):
            break
        i += size - overlap
    return out


def _norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


class DenseIndex:
    def __init__(self, corpus):
        # Split pages once, record chunk ownership, and cache embeddings for repeat runs.
        self.model = SentenceTransformer(MODEL)
        self.model.max_seq_length = 256
        chunks, owner = [], []
        for i, d in enumerate(corpus):
            for c in chunk_text(d["text"]):
                chunks.append(c)
                owner.append(i)
        self.chunks, self.owner = chunks, np.array(owner)
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.owner)) + 1]
        os.makedirs("data/cache", exist_ok=True)
        key = f"data/cache/dense_{len(chunks)}_{sum(map(len, chunks))}.npy"
        if os.path.exists(key):
            self.E = np.load(key)
        else:
            self.E = self.model.encode(chunks, batch_size=64, show_progress_bar=True, normalize_embeddings=False)
            np.save(key, self.E)
        self.En = _norm(self.E)
        self.page_vecs = _norm(np.add.reduceat(self.En, self.starts, axis=0))   # mean-pooled page vector

    def encode_queries(self, qs):
        """Encode queries with a retrieval instruction prefix required by the BGE model."""
        return self.model.encode([QPREF + q for q in qs], batch_size=64, normalize_embeddings=False)

    def score_matrix(self, qs, sim="cosine"):
        """(n_queries, n_pages). cosine = normalised dot; dot = raw inner product. Page score = best chunk (MaxP)."""
        q = self.encode_queries(qs)
        S = _norm(q) @ self.En.T if sim == "cosine" else q @ self.E.T
        return np.maximum.reduceat(S, self.starts, axis=1)


class ColbertStyle:
    """Late interaction: score = sum over query tokens of max over doc tokens of dot(q_tok, d_tok).
    NOTE: uses frozen bge token embeddings (not a trained ColBERT checkpoint) -> 'ColBERT-style'."""

    def __init__(self, dense, pid2text):
        # Cache document token embeddings because the same candidates are reused across queries.
        self.m, self.text, self.cache = dense.model, pid2text, {}

    @torch.no_grad()
    def _doc(self, pid):
        if pid not in self.cache:
            embs = self.m.encode(chunk_text(self.text[pid]), output_value="token_embeddings",
                                 batch_size=16, show_progress_bar=False)
            self.cache[pid] = [F.normalize(e.float(), dim=-1).half().cpu() for e in embs]
        return self.cache[pid]

    @torch.no_grad()
    def rerank(self, query, pids):
        q = F.normalize(self.m.encode(query, output_value="token_embeddings").float(), dim=-1).cpu()
        scores = []
        for p in pids:
            scores.append(max((q @ d.float().T).max(dim=1).values.sum().item() for d in self._doc(p)))
        order = np.argsort(scores)[::-1]
        return [pids[i] for i in order]
