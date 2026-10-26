"""Compare pitstore's asof_join with pandas on identical data.

Problem 1, single-time as-of join: one value per (series, valid_time); for a
query (series, q) return the row with the greatest valid_time <= q.
    pandas: pandas.merge_asof(..., by="series", direction="backward")
    pitstore: a store holding the same rows with knowledge_time = valid_time,
              queried with asof_join(series, q, knowledge_lag=0)

Problem 2, bitemporal as-of join: every valid time has 1 to 4 releases. For
(series, q) return the row with the greatest valid_time <= q among rows with
knowledge_time <= q - lag and, for that valid time, the latest such release.
    pitstore: asof_join(series, q, lag)
    pandas, vectorized: a row becomes usable at activation = max(valid_time,
              knowledge_time + lag); sort by activation, take a per-series
              running maximum of the (valid_time, knowledge_time) rank, then
              merge_asof on activation. Correct only because lag is the same
              for every query; it has to be rebuilt for each lag.
    pandas, naive: for each query, filter the series' rows by
              valid_time <= q and knowledge_time <= q - lag and take the last
              row. Rows are pre-split by series (which favours pandas). Timed
              on a sample of queries because it is slow.

Every method's output is checked for equality with pitstore's before any
timing is reported. Each timed method runs once untimed (warm-up) and then
--repeat times; the median and minimum are reported. Single threaded.

Usage: python bench/compare_pandas.py [--series N] [--days N] [--queries-per-series N]
                                      [--dir PATH] [--json PATH] [--repeat N]
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import sys
import time

import numpy as np
import pandas as pd

import pitstore

DAY = 86_400 * 10**9
HOUR = 3_600 * 10**9
BASE = 1_600_000_000 * 10**9


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def make_data(n_series, n_days, seed):
    """Same generator as bench/pitstore_bench.cpp (not bit-identical)."""
    rng = np.random.default_rng(seed)
    series = np.repeat(np.arange(n_series, dtype=np.uint32), n_days)
    vt = BASE + np.tile(np.arange(n_days, dtype=np.int64), n_series) * DAY
    level = 100.0 + np.cumsum(rng.normal(size=(n_series, n_days)), axis=1).ravel()
    releases = rng.integers(1, 5, size=vt.size)
    first_kt = vt + DAY + rng.integers(0, 6 * HOUR, size=vt.size)

    rep = np.repeat(np.arange(vt.size), releases)
    # release number within each observation: 0, 1, ...
    starts = np.repeat(np.cumsum(releases) - releases, releases)
    r = np.arange(rep.size) - starts
    gaps = rng.integers(1, 31, size=rep.size) * DAY
    gaps[r == 0] = 0
    # cumulative gap within each observation
    cum = np.cumsum(gaps)
    cum -= np.repeat(cum[np.cumsum(releases) - releases], releases)
    bt = pd.DataFrame({
        "series": series[rep],
        "vt": vt[rep],
        "kt": first_kt[rep] + cum,
        "value": level[rep] + 0.01 * r,
    })
    single = pd.DataFrame({"series": series, "vt": vt, "value": level})
    return single, bt


def make_queries(n_series, n_days, per_series, seed):
    rng = np.random.default_rng(seed)
    series = np.repeat(np.arange(n_series, dtype=np.uint32), per_series)
    q = BASE + rng.integers(0, n_days * DAY, size=series.size)
    order = np.lexsort((q, series))
    return series[order], q[order]


def timed(fn, repeat):
    fn()  # warm-up
    samples = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        samples.append(time.perf_counter() - t0)
    return out, statistics.median(samples), min(samples)


def build_store(path, df, kt):
    shutil.rmtree(path, ignore_errors=True)
    t0 = time.perf_counter()
    store = pitstore.Store(path, wal=False, memtable_max_records=1 << 22)
    store.append(df["series"].to_numpy(np.uint32), df["vt"].to_numpy(np.int64), kt, df["value"].to_numpy(np.float64))
    store.flush()
    store.compact()
    return store, time.perf_counter() - t0


def pitstore_join(store, q_series, q_time, lag):
    bounds = np.flatnonzero(np.diff(q_series)) + 1
    starts = np.concatenate(([0], bounds))
    ends = np.concatenate((bounds, [q_series.size]))
    out = np.empty(q_series.size)

    def run():
        for a, b in zip(starts, ends):
            out[a:b] = store.asof_join(int(q_series[a]), q_time[a:b], lag)["value"]
        return out

    return run


def pandas_single_join(single_sorted, left):
    def run():
        return pd.merge_asof(left, single_sorted, left_on="q", right_on="vt", by="series", direction="backward")

    return run


def in_query_order(merged, column):
    """merge_asof returns rows in left (time) order; restore query order outside the timed region."""
    return merged.sort_values("qid")[column].to_numpy()


def pandas_bitemporal_prepare(bt_sorted, lag):
    """Per-lag preprocessing for the vectorized pandas formulation."""
    act = np.maximum(bt_sorted["vt"].to_numpy(), bt_sorted["kt"].to_numpy() + lag)
    right = pd.DataFrame({"series": bt_sorted["series"].to_numpy(), "act": act,
                          "rank": np.arange(len(bt_sorted), dtype=np.int64)})
    right = right.sort_values("act", kind="stable")
    right["best"] = right.groupby("series", sort=False)["rank"].cummax()
    right = right.drop_duplicates(["series", "act"], keep="last")
    return right[["series", "act", "best"]]


def pandas_bitemporal_join(right, left, values):
    def run():
        m = pd.merge_asof(left, right, left_on="q", right_on="act", by="series", direction="backward")
        best = m["best"].to_numpy()
        ok = ~np.isnan(best)
        out = np.full(best.size, np.nan)
        out[ok] = values[best[ok].astype(np.int64)]
        m["value"] = out
        return m

    return run


def pandas_naive(groups, q_series, q_time, lag):
    def run():
        out = np.full(q_series.size, np.nan)
        for i in range(q_series.size):
            g = groups[int(q_series[i])]
            m = g[(g["vt"] <= q_time[i]) & (g["kt"] <= q_time[i] - lag)]
            if len(m):
                out[i] = m["value"].iloc[-1]  # rows sorted by (vt, kt)
        return out

    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=int, default=1000)
    ap.add_argument("--days", type=int, default=2000)
    ap.add_argument("--queries-per-series", type=int, default=2000)
    ap.add_argument("--naive-sample", type=int, default=2000)
    ap.add_argument("--lag-days", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--dir", default=os.path.join("build", "bench-data-py"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    lag = args.lag_days * DAY

    info = {
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "platform": platform.platform(),
    }
    print("== machine ==")
    for k, v in info.items():
        print(f"{k}: {v}")

    single, bt = make_data(args.series, args.days, seed=7)
    q_series, q_time = make_queries(args.series, args.days, args.queries_per_series, seed=8)
    nq = q_series.size
    print(f"\n== data ==\nsingle-time rows: {len(single):,}  bitemporal rows: {len(bt):,}  "
          f"queries: {nq:,} ({args.series} series x {args.queries_per_series}), lag = {args.lag_days} days")

    os.makedirs(args.dir, exist_ok=True)
    results = {"machine": info, "rows_single": len(single), "rows_bitemporal": len(bt), "queries": int(nq),
               "lag_days": args.lag_days, "repeat": args.repeat}

    left = pd.DataFrame({"series": q_series, "q": q_time, "qid": np.arange(nq)}).sort_values("q", kind="stable")

    # ---- problem 1: single-time ------------------------------------------------
    t0 = time.perf_counter()
    single_sorted = single.sort_values("vt", kind="stable")
    pandas_prep = time.perf_counter() - t0
    store1, build1 = build_store(os.path.join(args.dir, "single"), single, single["vt"].to_numpy(np.int64))
    ps1, ps1_med, ps1_min = timed(pitstore_join(store1, q_series, q_time, 0), args.repeat)
    pd1, pd1_med, pd1_min = timed(pandas_single_join(single_sorted, left), args.repeat)
    assert np.array_equal(ps1, in_query_order(pd1, "value"), equal_nan=True), "single-time results differ"
    store1.close()
    print("\n== problem 1: single-time as-of join (results identical) ==")
    print(f"pitstore asof_join      median {ps1_med:.3f} s  min {ps1_min:.3f} s  {nq / ps1_med / 1e6:.2f}M queries/s"
          f"   (one-time load+flush+compact {build1:.2f} s)")
    print(f"pandas.merge_asof       median {pd1_med:.3f} s  min {pd1_min:.3f} s  {nq / pd1_med / 1e6:.2f}M queries/s"
          f"   (one-time sort of right table {pandas_prep:.2f} s)")
    results["single_time"] = {
        "pitstore_median_s": ps1_med, "pitstore_min_s": ps1_min, "pitstore_qps": nq / ps1_med,
        "pitstore_build_s": build1,
        "pandas_merge_asof_median_s": pd1_med, "pandas_merge_asof_min_s": pd1_min, "pandas_qps": nq / pd1_med,
        "pandas_prep_s": pandas_prep,
    }

    # ---- problem 2: bitemporal -------------------------------------------------
    t0 = time.perf_counter()
    bt_sorted = bt.sort_values(["series", "vt", "kt"], kind="stable").reset_index(drop=True)
    sort_s = time.perf_counter() - t0
    store2, build2 = build_store(os.path.join(args.dir, "bitemporal"), bt, bt["kt"].to_numpy(np.int64))
    ps2, ps2_med, ps2_min = timed(pitstore_join(store2, q_series, q_time, lag), args.repeat)

    t0 = time.perf_counter()
    right = pandas_bitemporal_prepare(bt_sorted, lag)
    prep_s = time.perf_counter() - t0
    values = bt_sorted["value"].to_numpy()
    pv, pv_med, pv_min = timed(pandas_bitemporal_join(right, left, values), args.repeat)
    assert np.array_equal(ps2, in_query_order(pv, "value"), equal_nan=True), \
        "bitemporal results differ (vectorized pandas)"

    rng = np.random.default_rng(9)
    sample = np.sort(rng.choice(nq, size=min(args.naive_sample, nq), replace=False))
    groups = {s: g.reset_index(drop=True) for s, g in bt_sorted.groupby("series", sort=True)}
    naive_runs = max(1, min(args.repeat, 3))
    pn, pn_med, pn_min = timed(pandas_naive(groups, q_series[sample], q_time[sample], lag), naive_runs)
    assert np.array_equal(ps2[sample], pn, equal_nan=True), "bitemporal results differ (naive pandas)"
    store2.close()
    ns = sample.size
    print("\n== problem 2: bitemporal as-of join (results identical) ==")
    print(f"pitstore asof_join      median {ps2_med:.3f} s  min {ps2_min:.3f} s  {nq / ps2_med / 1e6:.2f}M queries/s"
          f"   (one-time load+flush+compact {build2:.2f} s)")
    print(f"pandas vectorized       median {pv_med:.3f} s  min {pv_min:.3f} s  {nq / pv_med / 1e6:.2f}M queries/s"
          f"   (+ {prep_s:.2f} s per-lag preprocessing, + {sort_s:.2f} s one-time sort)")
    print(f"  including per-lag preprocessing: {nq / (pv_med + prep_s) / 1e6:.2f}M queries/s")
    print(f"pandas naive per query  median {pn_med:.3f} s for {ns:,} queries  {ns / pn_med:,.0f} queries/s")
    results["bitemporal"] = {
        "pitstore_median_s": ps2_med, "pitstore_min_s": ps2_min, "pitstore_qps": nq / ps2_med,
        "pitstore_build_s": build2,
        "pandas_vectorized_median_s": pv_med, "pandas_vectorized_min_s": pv_min,
        "pandas_vectorized_qps": nq / pv_med, "pandas_vectorized_prep_s": prep_s,
        "pandas_vectorized_qps_including_prep": nq / (pv_med + prep_s), "pandas_sort_s": sort_s,
        "pandas_naive_queries": int(ns), "pandas_naive_median_s": pn_med, "pandas_naive_qps": ns / pn_med,
    }
    shutil.rmtree(args.dir, ignore_errors=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
