"""Writes the benchmark data and times pandas on it: pandas_bench.py DIR

Then `bench frames DIR` times `df` on the same files. Each line is: case, median ms, and a
number from the result, which must be the same for both.
"""
import os
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import io, sys, time
import numpy as np
import pandas as pd

where = sys.argv[1]
rng = np.random.default_rng(7)
N = 1_000_000
v = np.round(rng.normal(size=N) * 100, 3)
v[rng.random(N) < 0.05] = np.nan
words = np.array(["north", "south", "east", "west", "Oslo", "Rome", "Lima", "Cairo"])
t0 = np.datetime64("2020-01-01", "s")
d = pd.DataFrame({"k": rng.integers(0, 1000, N), "j": rng.integers(0, 20, N), "big": rng.integers(0, 10**12, N), "v": v, "w": np.round(rng.random(N), 6),
                  "s": words[rng.integers(0, 8, N)], "t": (t0 + np.sort(rng.integers(0, 86400 * 365, N))).astype(str)})
d["t"] = d.t.str.replace("T", " ")
path = f"{where}/rows.csv"
d.to_csv(path, index=False)
raw = open(path, "rb").read()
small = b"\n".join(raw.split(b"\n", 200_001)[:200_001]) + b"\n"
f = pd.read_csv(path)
stamps = f.t.copy()
f["t"] = pd.to_datetime(f.t)
look = pd.DataFrame({"k": np.arange(1000), "name": [f"key {i}" for i in range(1000)], "x": np.arange(1000) * 0.5})
head = f.head(200_000)
mask = f.v > 50

CASES = {
    "read_csv 200k x 7": lambda: pd.read_csv(io.BytesIO(small)).w.sum(),
    "to_csv 200k x 7": lambda: len(head.to_csv(index=False)),
    "filter rows": lambda: len(f[mask]),
    "sort by float": lambda: f.sort_values("v", kind="stable").w.iloc[1000],
    "sort by text": lambda: f.sort_values("s", kind="stable").w.iloc[1000],
    "sort by two columns": lambda: f.sort_values(["k", "w"]).w.iloc[1000],
    "group mean, 1000 int keys": lambda: f.groupby("k").v.mean().iloc[12],
    "group sum, text key": lambda: f.groupby("s").v.sum().iloc[3],
    "group sum, two keys": lambda: f.groupby(["k", "j"]).v.sum().iloc[1234],
    "group median": lambda: f.groupby("k").v.median().iloc[12],
    "group std": lambda: f.groupby("k").v.std().iloc[12],
    "merge 1M x 1000": lambda: f.merge(look, on="k").x.iloc[12],
    "pivot_table": lambda: f.pivot_table(index="k", columns="s", values="v", aggfunc="mean").iloc[12, 0],
    "value_counts, text": lambda: f.s.value_counts().iloc[0],
    "drop_duplicates, large ints": lambda: len(f.drop_duplicates("big")),
    "describe": lambda: f[["v", "w"]].describe().iloc[5, 1],
    "median": lambda: f.v.median(),
    "rank": lambda: f.v.rank().iloc[5],
    "fillna": lambda: f.v.fillna(0.0).iloc[7],
    "cumsum": lambda: f.v.cumsum().iloc[N - 10],
    "rolling mean 100": lambda: f.w.rolling(100).mean().iloc[N - 1],
    "rolling max 100": lambda: f.w.rolling(100).max().iloc[N - 1],
    "rolling std 100": lambda: f.w.rolling(100).std().iloc[N - 1],
    "rolling median 100": lambda: f.w.rolling(100).median().iloc[N - 1],
    "ewm mean": lambda: f.v.ewm(span=20).mean().iloc[N - 1],
    "text upper": lambda: len(f.s.str.upper().iloc[5]),
    "text contains": lambda: f.s.str.contains("o", regex=False).sum(),
    "to_datetime": lambda: pd.to_datetime(stamps, format="%Y-%m-%d %H:%M:%S").dt.second.iloc[9],
    "dt month": lambda: f.t.dt.month.iloc[N // 2],
    "resample to days": lambda: f.resample("D", on="t").v.sum().iloc[100],
    "corr": lambda: f.v.corr(f.w),
    "text matches a pattern": lambda: f.s.str.contains(r"[aeiou]\w\w$").sum(),
    "extract by pattern": lambda: f.s.str.extract(r"(\w)(\w*)")[1].str.len().iloc[5],
    "replace by pattern": lambda: f.s.str.replace(r"[aeiou]+", "_", regex=True).str.len().iloc[5],
}
for name, go in CASES.items():
    times = []
    for _ in range(7):
        a = time.perf_counter()
        r = go()
        times.append(time.perf_counter() - a)
        if sum(times) > 3 and len(times) >= 3:
            break
    print(f"{name}\t{sorted(times)[len(times) // 2] * 1000:.2f}\t{float(r):.6g}")
