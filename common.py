"""Shared helpers used across all retrieval phases.

This module normalizes text, loads the prepared corpus and queries, and computes
the ranking metrics used by the experiments.
"""
import json, math, re
from functools import lru_cache
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

for _r in ("stopwords",):
    try:
        nltk.data.find(f"corpora/{_r}")
    except LookupError:
        nltk.download(_r, quiet=True)

STOP = set(stopwords.words("english"))
_stemmer = PorterStemmer()
_TOKEN = re.compile(r"[a-z0-9]+")


@lru_cache(maxsize=None)
def stem(w):
    """Stem a word and cache the result because stemming is repeated for many terms."""
    return _stemmer.stem(w)


def tokenize(text):
    """lowercase, drop thousands separators (2,345 -> 2345), split on non-alphanumerics."""
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return _TOKEN.findall(text)


def preprocess(text, keep_positions=False):
    """tokenize -> normalize -> stopword removal -> Porter stemming.
    With keep_positions=True returns [(original_token_position, stem)], so that
    removed stopwords still leave gaps (needed for exact phrase matching)."""
    toks = tokenize(text)
    if keep_positions:
        return [(i, stem(t)) for i, t in enumerate(toks) if t not in STOP]
    return [stem(t) for t in toks if t not in STOP]


def load_all(data="data"):
    """Load the document corpus and query relevance labels from prepared JSON files."""
    corpus = [json.loads(l) for l in open(f"{data}/corpus.jsonl")]
    corpus.sort(key=lambda d: d["pid"])          # deterministic order
    queries = json.load(open(f"{data}/queries.json"))
    return corpus, queries


def evaluate(run, qrels, ks=(1, 5, 10), rks=(10, 50, 100)):
    """run: {qid: [pid ranked]}, qrels: {qid: set(pid)}. Binary relevance."""
    rows = []
    for qid, ranked in run.items():
        rel = qrels[qid]
        hits = [1 if p in rel else 0 for p in ranked]
        r = {}
        for k in ks:
            r[f"P@{k}"] = sum(hits[:k]) / k
        for k in rks:
            r[f"R@{k}"] = sum(hits[:k]) / len(rel)
        ap, c = 0.0, 0
        for i, h in enumerate(hits, 1):
            if h:
                c += 1
                ap += c / i
        r["MAP"] = ap / len(rel)
        r["MRR"] = next((1 / i for i, h in enumerate(hits, 1) if h), 0.0)
        dcg = sum(h / math.log2(i + 1) for i, h in enumerate(hits[:10], 1))
        idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(rel), 10) + 1))
        r["nDCG@10"] = dcg / idcg
        rows.append(r)
    return pd.DataFrame(rows).mean()
