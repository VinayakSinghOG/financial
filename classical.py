"""Phase 1: inverted + positional index, Boolean, TF-IDF, BM25, phrase queries."""
import math, re
from collections import defaultdict
import numpy as np
from common import preprocess, stem, STOP


class Index:
    def __init__(self, texts, k1=1.5, b=0.75):
        # Build both a positional index and a simpler term-frequency index.
        self.N, self.k1, self.b = len(texts), k1, b
        pos = defaultdict(dict)                      # term -> {doc: [positions]}  (positional index)
        self.dl = np.zeros(self.N)
        for d, t in enumerate(texts):
            toks = preprocess(t, keep_positions=True)
            self.dl[d] = len(toks)
            for p, term in toks:
                pos[term].setdefault(d, []).append(p)
        self.pos = dict(pos)
        self.inv = {t: {d: len(p) for d, p in pl.items()} for t, pl in self.pos.items()}  # term -> {doc: tf}
        self.avgdl = self.dl.mean() or 1.0
        self.df = {t: len(pl) for t, pl in self.inv.items()}
        self.idf_bm25 = {t: math.log(1 + (self.N - df + 0.5) / (df + 0.5)) for t, df in self.df.items()}
        self.idf_tfidf = {t: math.log(self.N / df) for t, df in self.df.items()}
        norms = np.zeros(self.N)
        for t, pl in self.inv.items():
            for d, tf in pl.items():
                norms[d] += ((1 + math.log(tf)) * self.idf_tfidf[t]) ** 2
        self.norms = np.sqrt(norms)
        self.norms[self.norms == 0] = 1.0

    # ---------- ranked retrieval: return score vector over all docs ----------
    def bm25(self, query):
        s = np.zeros(self.N)
        for t in set(preprocess(query)):
            if t not in self.inv:
                continue
            idf = self.idf_bm25[t]
            for d, tf in self.inv[t].items():
                s[d] += idf * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.dl[d] / self.avgdl))
        return s

    def tfidf(self, query):
        q = defaultdict(int)
        for t in preprocess(query):
            q[t] += 1
        s, qn = np.zeros(self.N), 0.0
        for t, c in q.items():
            if t not in self.inv:
                continue
            idf = self.idf_tfidf[t]
            w = (1 + math.log(c)) * idf
            qn += w * w
            for d, tf in self.inv[t].items():
                s[d] += w * (1 + math.log(tf)) * idf
        return s / (self.norms * (math.sqrt(qn) or 1.0))

    # ---------- Boolean retrieval: AND / OR / NOT (uppercase) and parentheses ----------
    def boolean(self, query):
        toks = re.findall(r"\(|\)|[A-Za-z0-9]+", query)
        everything, i = set(range(self.N)), [0]

        def peek():
            return toks[i[0]] if i[0] < len(toks) else None

        def nxt():
            i[0] += 1
            return toks[i[0] - 1]

        def AND(a, b):
            return b if a is None else a if b is None else a & b

        def OR(a, b):
            return b if a is None else a if b is None else a | b

        def p_or():
            left = p_and()
            while peek() == "OR":
                nxt()
                left = OR(left, p_and())
            return left

        def p_and():
            left = p_not()
            while peek() is not None and peek() not in (")", "OR"):
                if peek() == "AND":
                    nxt()
                left = AND(left, p_not())
            return left

        def p_not():
            if peek() == "NOT":
                nxt()
                x = p_not()
                return None if x is None else everything - x
            return atom()

        def atom():
            t = nxt()
            if t == "(":
                v = p_or()
                if peek() == ")":
                    nxt()
                return v
            w = t.lower()
            if w in STOP:
                return None
            return set(self.inv.get(stem(w), {}))

        res = p_or()
        return sorted(res) if res is not None else []

    # ---------- phrase query via positional index ----------
    def phrase(self, phrase):
        qt = preprocess(phrase, keep_positions=True)
        if not qt:
            return []
        base = qt[0][0]
        offs = [(p - base, t) for p, t in qt]          # stopword gaps are preserved
        if any(t not in self.pos for _, t in offs):
            return []
        cands = set.intersection(*[set(self.pos[t]) for _, t in offs])
        hits = []
        for d in cands:
            starts = set(self.pos[offs[0][1]][d])
            for o, t in offs[1:]:
                ps = set(self.pos[t][d])
                starts = {s for s in starts if s + o in ps}
                if not starts:
                    break
            if starts:
                hits.append((d, len(starts)))
        return sorted(hits, key=lambda x: -x[1])
