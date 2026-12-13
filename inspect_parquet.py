"""Inspect Parquet file schemas, row counts, and one sample record."""

import pyarrow.parquet as pq, glob, os

# Directory containing the MMDocIR training data.
ROOT = "/Users/xtractcode/Downloads/MMDocIR_Train_Dataset"

for f in sorted(glob.glob(ROOT + "/parquet/*.parquet")):
    pf = pq.ParquetFile(f)
    print("\n==", os.path.basename(f), f"{os.path.getsize(f)/1e6:.0f} MB", "| rows:", pf.metadata.num_rows)
    print(pf.schema_arrow)

# sample one TAT-DQA row, truncating long values
pf = pq.ParquetFile(ROOT + "/parquet/TAT-DQA_filter.parquet")
row = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
for k, v in row.items():
    s = repr(v)
    print(f"\n[{k}] type={type(v).__name__} len={len(v) if hasattr(v,'__len__') else ''}\n  {s[:300]}")