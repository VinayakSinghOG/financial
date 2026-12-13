"""Phase 5: multimodal retrieval. Text embeddings (bge) + image embeddings (CLIP on page renders),
early fusion (concatenated vectors) and late fusion (score fusion) + layout-derived 'has figure' signal."""
import os, re
from collections import Counter
import numpy as np, pandas as pd, pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_all, evaluate
from classical import Index
from dense import DenseIndex, _norm

ROOT = os.path.expanduser("~/Downloads/MMDocIR_Train_Dataset")
PARQUET = f"{ROOT}/parquet/TAT-DQA_filter.parquet"
DEMO_Q = "Find documents showing year-over-year net income trends with supporting financial chart evidence."
os.makedirs("results", exist_ok=True)

corpus, queries = load_all()
# Keep page and query identifiers aligned with the embedding matrix row/column order.
pids = [d["pid"] for d in corpus]
qids = [q["qid"] for q in queries]
qtexts = [q["query"] for q in queries]
qrels = {q["qid"]: set(q["relevant"]) for q in queries}
dense = DenseIndex(corpus)

# ---- image modality: CLIP embeddings of page renders (padded to square so nothing is cropped) ----
clip = SentenceTransformer("clip-ViT-B-32")
cache = f"data/cache/clip_img_{len(pids)}.npy"
if os.path.exists(cache):
    IMG = np.load(cache)
else:
    out = []
    for i in tqdm(range(0, len(pids), 32), desc="CLIP image embeddings"):
        ims = []
        for p in pids[i:i + 32]:
            im = Image.open(f"data/pages/{p}.jpg").convert("RGB")
            side = max(im.size)
            canvas = Image.new("RGB", (side, side), "white")
            canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
            ims.append(canvas.resize((336, 336)))
        out.append(clip.encode(ims, normalize_embeddings=True))
    IMG = np.vstack(out)
    np.save(cache, IMG)

# ---- layout modality: does the page contain a figure/chart region? ----
lay = pq.read_table(PARQUET, columns=["file_name", "page", "layouts"]).to_pylist()
types, has_chart = Counter(), np.zeros(len(pids))
pid_i = {p: i for i, p in enumerate(pids)}
for r in lay:
    p = f"{r['file_name']}__{r['page']}"
    for l in r["layouts"]:
        types[l["type"]] += 1
        if p in pid_i and re.search(r"fig|chart|image|pic", l["type"], re.I):
            has_chart[pid_i[p]] = 1
print("layout types in dataset:", dict(types), "| pages with a figure-like region:", int(has_chart.sum()), "/", len(pids))

mm = lambda S: (S - S.min(1, keepdims=True)) / np.maximum(S.max(1, keepdims=True) - S.min(1, keepdims=True), 1e-9)
topk = lambda s, k=100: np.argsort(-s)[:k]


def run_of(S, ids):
    """Convert a query-by-page score matrix into the pid-ranked format used by evaluate."""
    return {qid: [pids[j] for j in topk(S[i])] for i, qid in enumerate(ids)}


# score matrices
S_text = dense.score_matrix(qtexts, "cosine")
Q_clip = clip.encode(qtexts, normalize_embeddings=True, batch_size=64)
S_img = Q_clip @ IMG.T
Q_txt = _norm(dense.encode_queries(qtexts))
res = {"Text only (bge, MaxP)": evaluate(run_of(S_text, qids), qrels),
       "Image only (CLIP)": evaluate(run_of(S_img, qids), qrels)}
res["Early fusion baseline: text only, page-mean vector (w_text=1.0)"] = evaluate(run_of(Q_txt @ dense.page_vecs.T, qids), qrels)
# Late fusion combines normalized modality rankings; early fusion combines weighted vectors.
for w in (0.5, 0.7, 0.8, 0.9):
    res[f"Late fusion minmax (w_text={w})"] = evaluate(run_of(w * mm(S_text) + (1 - w) * mm(S_img), qids), qrels)
    # early fusion: one concatenated vector per page = [sqrt(w)*text_vec ; sqrt(1-w)*image_vec]
    P = np.hstack([np.sqrt(w) * dense.page_vecs, np.sqrt(1 - w) * IMG])
    Q = np.hstack([np.sqrt(w) * Q_txt, np.sqrt(1 - w) * Q_clip])
    res[f"Early fusion concat (w_text={w})"] = evaluate(run_of(Q @ P.T, qids), qrels)
df = pd.DataFrame(res).T
df.round(4).to_csv("results/multimodal_metrics.csv")
print("\n=== Phase 5: modality comparison on dataset queries ===")
print(df[["P@1", "P@10", "R@10", "MAP", "MRR", "nDCG@10"]].round(3).to_string())

# ---- the required demo query ----
idx = Index([d["text"] for d in corpus])
dq_text = dense.score_matrix([DEMO_Q], "cosine")
dq_img = clip.encode([DEMO_Q], normalize_embeddings=True) @ IMG.T
fused = 0.8 * mm(dq_text) + 0.2 * mm(dq_img)


def boost_topk(s, k=20, gamma=0.05):
    """Layout signal used as a tie-break: only pages already in the fused top-k get re-ordered."""
    out = s.copy()
    top = topk(s, k)
    out[top] += gamma * has_chart[top]
    out[top] += 10                       # keep the boosted top-k above all other pages
    return out


BOOST = "Late fusion + chart boost (top-20 only)"
variants = {"BM25 (text)": idx.bm25(DEMO_Q), "Dense text": dq_text[0], "CLIP image": dq_img[0],
            "Late fusion": fused[0], BOOST: boost_topk(fused[0])}
print(f"\nDEMO QUERY: {DEMO_Q}")
for name, s in variants.items():
    print(f"\n-- {name}")
    for j in topk(s, 5):
        txt = re.sub(r"\s+", " ", corpus[j]["text"])[:110]
        print(f"   {pids[j]}  chart_region={int(has_chart[j])}  | {txt}")
best = topk(variants[BOOST], 3)
fig, axs = plt.subplots(1, 3, figsize=(15, 7))
for a, j in zip(axs, best):
    a.imshow(Image.open(f"data/pages/{pids[j]}.jpg"))
    a.set_title(pids[j], fontsize=8)
    a.axis("off")
plt.tight_layout()
plt.savefig("results/multimodal_demo.png", dpi=130)
print("\nSaved results/multimodal_demo.png and results/multimodal_metrics.csv")

# Report multimodal.log, demo.log, the demo image, and the metrics CSV after running the pipeline.