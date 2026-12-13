"""Print a quick overview of the downloaded dataset and sample JSONL records."""

import os, json, glob, collections

# Dataset root is kept outside the repository so large training files are not committed.
ROOT = os.path.expanduser("~/Downloads/MMDocIR_Train_Dataset")

# Report only the first few directory levels to keep the overview readable.
for dp, dn, fn in os.walk(ROOT):
    depth = dp[len(ROOT):].count(os.sep)
    if depth <= 2:
        print(dp, "| files:", len(fn), "| e.g.", fn[:4])

# Display the first record from a few JSON/JSONL files.
for f in glob.glob(ROOT + "/**/*.json*", recursive=True)[:3]:
    print("\n==", f, os.path.getsize(f)//1e6, "MB")
    with open(f) as fh:
        line = fh.readline()
        print(line[:600])