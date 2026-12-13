import os, json, glob, collections
ROOT = os.path.expanduser("~/Downloads/MMDocIR_Train_Dataset")

for dp, dn, fn in os.walk(ROOT):
    depth = dp[len(ROOT):].count(os.sep)
    if depth <= 2:
        print(dp, "| files:", len(fn), "| e.g.", fn[:4])

for f in glob.glob(ROOT + "/**/*.json*", recursive=True)[:3]:
    print("\n==", f, os.path.getsize(f)//1e6, "MB")
    with open(f) as fh:
        line = fh.readline()
        print(line[:600])