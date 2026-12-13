"""Phase 1 demo: the example queries for Boolean, TF-IDF, BM25, and phrase search."""
import re
from common import load_all
from classical import Index

corpus, _ = load_all()
idx = Index([d["text"] for d in corpus])
print(f"Indexed {idx.N} pages, vocabulary {len(idx.inv)} terms, avg length {idx.avgdl:.0f} tokens\n")


def show(d, n=160):
    """Format one page result with its identifier and a short text preview."""
    return f"{corpus[d]['pid']}  |  " + re.sub(r"\s+", " ", corpus[d]["text"])[:n]


NL = ["quarterly revenue growth and operating margin guidance",
      "indemnification obligations and breach of contract remedies",
      "net income decreased compared to prior year due to higher operating expenses"]
for q in NL:
    print("=" * 100, "\nQUERY:", q)
    for name, fn in (("TF-IDF", idx.tfidf), ("BM25", idx.bm25)):
        s = fn(q)
        print(f"-- {name} top 5")
        for d in s.argsort()[::-1][:5]:
            print(f"   {s[d]:.3f}  {show(d)}")

print("=" * 100)
for bq in ["revenue AND growth AND (margin OR guidance)",
           "indemnification AND (breach OR remedies)",
           "revenue AND margin AND NOT guidance"]:
    r = idx.boolean(bq)
    print(f"BOOLEAN  {bq!r}: {len(r)} matching pages", [corpus[d]["pid"] for d in r[:3]])

print("=" * 100)
pq_ = "consolidated statements of cash flows"
hits = idx.phrase(pq_)
print(f"PHRASE {pq_!r}: {len(hits)} pages")
for d, c in hits[:5]:
    print(f"   x{c}  {show(d, 100)}")
