"""
prep_data.py  --  Build a laptop-sized corpus from MMDocIR TAT-DQA.

Outputs (in ./data):
  pages/<doc>__<page>.jpg   page renders (used for the multimodal phase)
  corpus.jsonl              {"pid","doc","page","text"} one line per page (OCR text)
  queries.json              [{"qid","query","relevant":[pid,...]}]

Resumable: re-running skips pages already saved / OCR'd.
"""
import os, json, random, sys, io
os.environ["OMP_THREAD_LIMIT"] = "1"          # one tesseract thread per worker
from multiprocessing import Pool, cpu_count

import pyarrow.parquet as pq
from PIL import Image
import pytesseract
from tqdm import tqdm

ROOT = os.path.expanduser("~/Downloads/MMDocIR_Train_Dataset")
PARQUET = f"{ROOT}/parquet/TAT-DQA_filter.parquet"
QFILE = f"{ROOT}/annotations_top1_negative/TAT-DQA_train.jsonl"
OUT = "data"
PAGES_DIR = f"{OUT}/pages"
MAX_PAGES = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
SEED = 42


def make_pid(doc, page):
    """Create the stable page identifier used throughout the corpus and queries."""
    return f"{doc}__{page}"


def choose_docs():
    """Read only file_name/page columns (cheap) and pick whole docs up to MAX_PAGES."""
    meta = pq.read_table(PARQUET, columns=["file_name", "page"]).to_pandas()
    counts = meta.groupby("file_name").size().to_dict()
    docs = sorted(counts)
    random.Random(SEED).shuffle(docs)
    chosen, total = set(), 0
    for d in docs:
        if total + counts[d] > MAX_PAGES:
            continue
        chosen.add(d)
        total += counts[d]
    print(f"Docs in parquet: {len(docs)} | chosen: {len(chosen)} | pages: {total}")
    return chosen


def save_images(chosen):
    """Extract selected pages from Parquet as JPEG images for OCR and later image search."""
    os.makedirs(PAGES_DIR, exist_ok=True)
    pf = pq.ParquetFile(PARQUET)
    saved = 0
    for batch in tqdm(pf.iter_batches(batch_size=16, columns=["file_name", "page", "image"]),
                      total=(pf.metadata.num_rows + 15) // 16, desc="scan parquet"):
        for r in batch.to_pylist():
            if r["file_name"] not in chosen:
                continue
            path = f"{PAGES_DIR}/{make_pid(r['file_name'], r['page'])}.jpg"
            if os.path.exists(path):
                continue
            Image.open(io.BytesIO(r["image"])).convert("RGB").save(path, quality=85)
            saved += 1
    print("new images saved:", saved)


def _ocr(path):
    pid = os.path.basename(path)[:-4]
    try:
        text = pytesseract.image_to_string(Image.open(path), config="--psm 6")
    except Exception as e:
        text = ""
        print("OCR failed", pid, e)
    return pid, text


def run_ocr():
    """OCR unsaved pages in parallel, appending one corpus record per page."""
    corpus_path = f"{OUT}/corpus.jsonl"
    done = set()
    if os.path.exists(corpus_path):
        with open(corpus_path) as f:
            done = {json.loads(l)["pid"] for l in f}
    todo = [f"{PAGES_DIR}/{x}" for x in sorted(os.listdir(PAGES_DIR))
            if x.endswith(".jpg") and x[:-4] not in done]
    print(f"OCR: {len(done)} done, {len(todo)} to do, workers={cpu_count()}")
    with Pool(cpu_count()) as pool, open(corpus_path, "a") as out:
        for pid, text in tqdm(pool.imap_unordered(_ocr, todo, chunksize=4), total=len(todo)):
            doc, page = pid.rsplit("__", 1)
            out.write(json.dumps({"pid": pid, "doc": doc, "page": int(page), "text": text}) + "\n")
            out.flush()


def build_queries():
    with open(f"{OUT}/corpus.jsonl") as f:
        have = {json.loads(l)["pid"] for l in f}
    seen, queries = set(), []
    with open(QFILE) as f:
        for line in f:
            q = json.loads(line)
            rel = [make_pid(p["doc_name"], p["page_id"]) for p in q["positive_passages"]]
            rel = [r for r in rel if r in have]
            if not rel:
                continue
            key = (q["query"].strip().lower(), tuple(sorted(rel)))
            if key in seen:                      # dataset contains duplicate queries
                continue
            seen.add(key)
            queries.append({"qid": str(q["query_id"]), "query": q["query"], "relevant": rel})
    json.dump(queries, open(f"{OUT}/queries.json", "w"), indent=1)
    print(f"queries kept: {len(queries)} (corpus pages: {len(have)})")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    chosen = choose_docs()
    save_images(chosen)
    run_ocr()
    build_queries()
    print("Done. Inspect data/corpus.jsonl and data/queries.json")