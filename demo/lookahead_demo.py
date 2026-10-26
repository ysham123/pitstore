"""Look-ahead bias demo on SYNTHETIC data.

A monthly economic indicator x_t (an AR(1) process) is published three times:
    first release   15 days after the period ends: x_t + e_t        (noisy)
    revision        45 days after the period ends: x_t + 0.4 * e_t
    final           90 days after the period ends: x_t              (true value)
with e_t ~ N(0, noise^2). An asset's return over the month after each decision
is beta * x_t / sd(x) + eps_t, so the TRUE indicator has real predictive
power. The strategy decides 20 days after each period ends (after the first
release, before the revision) and holds sign(signal) for one month.

Two backtests of the same strategy on the same data:
    naive (look-ahead): signal = store.as_of_batch(series, decision_time, MAX_TIME),
        i.e. the latest revised value, which in this simulation was not
        published until 70 days after the decision
    point-in-time:      signal = store.asof_join(series, decision_time, 0),
        i.e. the value as it was known at the decision time

Both read from the same pitstore store. Sharpe ratios are annualized
(sqrt(12)), computed per seed, and summarized over seeds with normal 95%
confidence intervals of the mean.

Usage: python demo/lookahead_demo.py [--seeds N] [--months N] [--json PATH]
"""

import argparse
import json
import math
import os
import shutil
import tempfile

import numpy as np

import pitstore

DAY = 86_400 * 10**9
PERIOD = 30 * DAY
BASE = 946_684_800 * 10**9  # 2000-01-01, arbitrary

PHI = 0.5            # AR(1) coefficient of the indicator
BETA = 0.01          # expected monthly return per standard deviation of x
RET_VOL = 0.04       # monthly volatility of the unpredictable return
REVISION_SHRINK = 0.4  # fraction of the first-release error left after the revision
DECISION_LAG = 20 * DAY
RELEASES = [(15 * DAY, 1.0), (45 * DAY, REVISION_SHRINK), (90 * DAY, 0.0)]


def simulate(seed, months, noise):
    rng = np.random.default_rng(seed)
    x = np.empty(months)
    x[0] = rng.normal() / math.sqrt(1 - PHI**2)
    for t in range(1, months):
        x[t] = PHI * x[t - 1] + rng.normal()
    sd_x = 1 / math.sqrt(1 - PHI**2)
    err = rng.normal(0.0, noise, months)
    ret = BETA * x / sd_x + rng.normal(0.0, RET_VOL, months)
    return x, err, ret


def sharpe(r):
    s = r.std(ddof=1)
    return float("nan") if s == 0 else r.mean() / s * math.sqrt(12)


def mean_ci(v):
    v = np.asarray(v)
    m = v.mean()
    half = 1.96 * v.std(ddof=1) / math.sqrt(v.size)
    return m, m - half, m + half


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=500)
    ap.add_argument("--months", type=int, default=240)
    ap.add_argument("--noise", type=float, nargs="*", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    vt = BASE + np.arange(1, args.months + 1, dtype=np.int64) * PERIOD  # end of each period
    decisions = vt + DECISION_LAG

    workdir = tempfile.mkdtemp(prefix="pitstore-demo-")
    results = {"synthetic": True, "seeds": args.seeds, "months": args.months, "phi": PHI, "beta": BETA,
               "return_vol": RET_VOL, "revision_shrink": REVISION_SHRINK, "rows": []}
    try:
        store = pitstore.Store(os.path.join(workdir, "db"), wal=False, memtable_max_records=1 << 22)
        sims = {}
        for li, noise in enumerate(args.noise):
            for seed in range(args.seeds):
                x, err, ret = simulate(seed, args.months, noise)
                sid = li * 100_000 + seed
                sims[sid] = (x, err, ret)
                for delay, shrink in RELEASES:
                    store.append(sid, vt, vt + delay, x + shrink * err)
        store.flush()

        print("SYNTHETIC DATA. Not a claim about any real indicator or strategy.")
        print(f"{args.seeds} seeds x {args.months} months; decision {DECISION_LAG // DAY} days after period end, "
              "first release at 15 days, revision at 45, final at 90.\n")
        header = (f"{'release noise':>13} | {'naive Sharpe (95% CI)':>24} | {'point-in-time Sharpe (95% CI)':>30} | "
                  f"{'gap (95% CI)':>22} | naive > PIT")
        print(header)
        print("-" * len(header))
        for li, noise in enumerate(args.noise):
            naive_s, pit_s = [], []
            for seed in range(args.seeds):
                sid = li * 100_000 + seed
                x, err, ret = sims[sid]
                naive = store.as_of_batch(sid, decisions, np.full(decisions.size, pitstore.MAX_TIME))
                pit = store.asof_join(sid, decisions, 0)
                assert naive["found"].all() and pit["found"].all()
                # The store must hand back exactly the final and the first release.
                assert np.array_equal(naive["value"], x)
                assert np.array_equal(pit["value"], x + err)
                naive_s.append(sharpe(np.sign(naive["value"]) * ret))
                pit_s.append(sharpe(np.sign(pit["value"]) * ret))
            naive_s, pit_s = np.array(naive_s), np.array(pit_s)
            n_m, n_lo, n_hi = mean_ci(naive_s)
            p_m, p_lo, p_hi = mean_ci(pit_s)
            g_m, g_lo, g_hi = mean_ci(naive_s - pit_s)
            frac = float(np.mean(naive_s > pit_s))
            print(f"{noise:>13.1f} | {n_m:6.3f} [{n_lo:6.3f}, {n_hi:6.3f}]   | {p_m:6.3f} [{p_lo:6.3f}, {p_hi:6.3f}]"
                  f"         | {g_m:6.3f} [{g_lo:6.3f}, {g_hi:6.3f}] | {frac:6.1%}")
            results["rows"].append({
                "release_noise_sd": noise, "naive_sharpe_mean": n_m, "naive_ci": [n_lo, n_hi],
                "pit_sharpe_mean": p_m, "pit_ci": [p_lo, p_hi], "gap_mean": g_m, "gap_ci": [g_lo, g_hi],
                "fraction_naive_above_pit": frac,
            })
        print("\nnoise is the standard deviation of the first-release error relative to the innovation of x "
              f"(sd(x) = {1 / math.sqrt(1 - PHI**2):.3f}). With noise 0 both backtests see identical values.")
        store.close()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
