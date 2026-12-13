"""Phases 2-4: sparse vs dense vs hybrid, ColBERT-style, cross-encoder rerank, metrics, vocabulary-mismatch analysis.
Usage: python run_all.py [--n_rerank 200] [--n_colbert 100] [--skip_rerank]"""
import argparse, os, random
import numpy as np, pandas as pd
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_all, evaluate, preprocess
from classical import Index
from dense import DenseIndex, ColbertStyle

ap = argparse.ArgumentParser()
# Limit reranking for faster local experiments; ColBERT can use a smaller query subset too.
ap.add_argument("--n_rerank", type=int, default=200)
ap.add_argument("--n_colbert", type=int, default=100)
ap.add_argument("--skip_rerank", action="store_true")
args = ap.parse_args()
os.makedirs("results", exist_ok=True)

corpus, queries = load_all()
pids = [d["pid"] for d in corpus]
pid2text = {d["pid"]: d["text"] for d in corpus}
qids = [q["qid"] for q in queries]
qtexts = [q["query"] for q in queries]
qrels = {q["qid"]: set(q["relevant"]) for q in queries}
print(f"{len(pids)} pages, {len(queries)} queries")

idx = Index([d["text"] for d in corpus])
dense = DenseIndex(corpus)
topk = lambda s, k: np.argsort(-s)[:k]
to_pids = lambda ids: [pids[i] for i in ids]

# ---------------- stage-1 runs (top 100) ----------------
S = {"TF-IDF": np.array([idx.tfidf(q) for q in qtexts]),
     "BM25": np.array([idx.bm25(q) for q in qtexts]),
     "Dense (cosine)": dense.score_matrix(qtexts, "cosine"),
     "Dense (dot)": dense.score_matrix(qtexts, "dot")}
# Convert each score matrix into a pid-ranked list for metric evaluation.
runs = {name: {qid: to_pids(topk(S[name][i], 100)) for i, qid in enumerate(qids)} for name in S}


def rrf(*rank_lists, k=60):
    """Combine rankings using reciprocal-rank fusion: higher ranks receive larger scores."""
    sc = {}
    for rl in rank_lists:
        for r, p in enumerate(rl):
            sc[p] = sc.get(p, 0) + 1 / (k + r + 1)
    return [p for p, _ in sorted(sc.items(), key=lambda x: -x[1])][:100]


runs["Hybrid RRF (BM25+Dense)"] = {qid: rrf(runs["BM25"][qid], runs["Dense (cosine)"][qid]) for qid in qids}

main = pd.DataFrame({n: evaluate(r, qrels) for n, r in runs.items()}).T
main.round(4).to_csv("results/metrics_all_queries.csv")
print("\n=== Phase 2/4: all queries (ranked lists cut at 100) ===")
print(main.round(3).to_string())

# ---------------- ColBERT-style + cross-encoder on a query subset ----------------
rng = random.Random(0)
sub_ids = rng.sample(range(len(qids)), min(args.n_rerank, len(qids)))
sub_q = [qids[i] for i in sub_ids]
sub_qrels = {q: qrels[q] for q in sub_q}
rows = {}
trim = lambda run, k: {q: run[q][:k] for q in sub_q}

if not args.skip_rerank:
    from rerank import Reranker
    rr = Reranker(pid2text)
    qtext_of = dict(zip(qids, qtexts))
    for stage in ("BM25", "Dense (cosine)"):
        before = trim(runs[stage], 50)
        after = {q: rr.rerank(qtext_of[q], before[q]) for q in tqdm(sub_q, desc=f"cross-encode {stage}")}
        rows[f"{stage} top-50 (before)"] = evaluate(before, sub_qrels, rks=(10, 50))
        rows[f"{stage} -> cross-encoder (after)"] = evaluate(after, sub_qrels, rks=(10, 50))
    cmp_ = pd.DataFrame(rows).T
    cmp_.round(4).to_csv("results/rerank_before_after.csv")
    print(f"\n=== Phase 3: before vs after re-ranking ({len(sub_q)} queries, depth 50) ===")
    print(cmp_.round(3).to_string())

    # ColBERT-style late interaction re-ranks dense top-20
    cb = ColbertStyle(dense, pid2text)
    cq = sub_q[:args.n_colbert]
    cq_rels = {q: qrels[q] for q in cq}
    base = {q: runs["Dense (cosine)"][q][:20] for q in cq}
    late = {q: cb.rerank(qtext_of[q], base[q]) for q in tqdm(cq, desc="colbert-style")}
    cdf = pd.DataFrame({"Dense cosine top-20": evaluate(base, cq_rels, rks=(10, 20)),
                        "ColBERT-style MaxSim (rerank dense top-20)": evaluate(late, cq_rels, rks=(10, 20))}).T
    cdf.round(4).to_csv("results/colbert_style.csv")
    print(f"\n=== ColBERT-style late interaction ({len(cq)} queries) ===")
    print(cdf.round(3).to_string())

# ---------------- plot ----------------
ax = main[["MAP", "MRR", "nDCG@10", "R@10"]].plot.bar(figsize=(9, 4.5), rot=20)
ax.set_title("Retrieval models (all queries)")
plt.tight_layout()
plt.savefig("results/model_comparison.png", dpi=150)

# ---------------- vocabulary-mismatch analysis ----------------
rank_of = lambda run, q, rel: next((i + 1 for i, p in enumerate(run[q]) if p in rel), 999)
cats = {"dense_wins": [], "bm25_wins": [], "both_hit": [], "both_miss": []}
for q in queries:
    rel = set(q["relevant"])
    rb, rd = rank_of(runs["BM25"], q["qid"], rel), rank_of(runs["Dense (cosine)"], q["qid"], rel)
    qs = set(preprocess(q["query"]))
    doc_terms = set(preprocess(pid2text[q["relevant"][0]]))
    missing = sorted(qs - doc_terms)
    overlap = 1 - len(missing) / max(len(qs), 1)
    rec = dict(query=q["query"], rank_bm25=rb, rank_dense=rd, overlap=overlap, missing=missing)
    key = ("dense_wins" if rb > 10 and rd <= 10 else "bm25_wins" if rd > 10 and rb <= 10
           else "both_hit" if rb <= 10 else "both_miss")
    cats[key].append(rec)
with open("results/vocab_mismatch.md", "w") as f:
    f.write("# Vocabulary-mismatch analysis\n\n| group | #queries | mean fraction of query stems present in relevant page |\n|---|---|---|\n")
    for k, v in cats.items():
        f.write(f"| {k} | {len(v)} | {np.mean([r['overlap'] for r in v]) if v else float('nan'):.2f} |\n")
    f.write("\n## Examples where dense retrieval succeeds but BM25 fails (top-10)\n\n")
    for r in sorted(cats["dense_wins"], key=lambda r: r["overlap"])[:12]:
        f.write(f"- **{r['query']}**  \n  BM25 rank {r['rank_bm25']}, dense rank {r['rank_dense']}; "
                f"query stems absent from the relevant page: `{r['missing']}`\n")
print("\nVocabulary-mismatch groups:", {k: len(v) for k, v in cats.items()})
print("Saved to ./results (csv, png, vocab_mismatch.md)")
