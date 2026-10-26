"""Tests for the Python bindings, including a randomized comparison against a
brute-force pandas implementation of the bitemporal query."""

import math

import numpy as np
import pandas as pd
import pytest

import pitstore


@pytest.fixture
def store(tmp_path):
    with pitstore.Store(str(tmp_path / "db"), fsync=False) as s:
        yield s


def test_basic_as_of_and_latest(store):
    # vt=10 published at kt=100, revised at kt=200
    store.append(1, np.array([10, 10]), np.array([100, 200]), np.array([1.0, 2.0]))
    assert store.as_of(1, 10, 99) is None
    assert store.as_of(1, 10, 150) == (10, 100, 1.0)
    assert store.as_of(1, 10, 200) == (10, 200, 2.0)
    assert store.latest(1, 10) == (10, 200, 2.0)
    assert store.as_of(2, 10, 200) is None


def test_append_with_series_array_and_numpy_scalars(store):
    store.append(np.array([1, 2, 3], dtype=np.int64), [5, 5, 5], [6, 6, 6], [1.5, 2.5, 3.5])
    store.append(np.uint32(4), [5], [6], [4.5])
    for s, v in [(1, 1.5), (2, 2.5), (3, 3.5), (4, 4.5)]:
        assert store.as_of(s, 5, 6) == (5, 6, v)
    with pytest.raises(ValueError):
        store.append(np.array([1, 2]), [5, 5, 5], [6, 6, 6], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        store.append(1, [5, 5], [6], [1.0, 2.0])


def test_asof_join_returns_numpy_arrays(store):
    vt = np.arange(0, 100, 10, dtype=np.int64)
    store.append(7, vt, vt + 5, vt.astype(np.float64))
    q = np.array([-1, 0, 4, 5, 14, 15, 1000], dtype=np.int64)
    r = store.asof_join(7, q, 0)
    assert set(r) == {"value", "valid_time", "knowledge_time", "found"}
    assert r["value"].dtype == np.float64 and r["found"].dtype == np.bool_
    assert r["found"].tolist() == [False, False, False, True, True, True, True]
    assert math.isnan(r["value"][0])
    assert r["valid_time"].tolist()[3:] == [0, 0, 10, 90]
    lagged = store.asof_join(7, q, 10)  # K = q - 10
    assert lagged["valid_time"].tolist()[3:] == [pitstore.MIN_TIME, pitstore.MIN_TIME, 0, 90]


def test_range_history_and_snapshot(store):
    store.append(3, [1, 1, 2], [10, 20, 30], [1.0, 1.1, 2.0])
    snap = store.snapshot()
    store.append(3, [1], [40], [1.2])
    r = store.range(3, 0, 10, pitstore.MAX_TIME)
    assert r["valid_time"].tolist() == [1, 2] and r["value"].tolist() == [1.2, 2.0]
    h = store.history(3, 0, 10)
    assert h["knowledge_time"].tolist() == [10, 20, 40, 30]
    assert snap.range(3, 0, 10, pitstore.MAX_TIME)["value"].tolist() == [1.1, 2.0]
    assert snap.sequence < store.snapshot().sequence


def test_flush_compact_reopen(tmp_path):
    path = str(tmp_path / "db")
    rng = np.random.default_rng(1)
    vt = rng.integers(0, 1000, 5000)
    kt = vt + rng.integers(0, 50, 5000)
    val = rng.normal(size=5000)
    with pitstore.Store(path, memtable_max_records=700, fsync=False) as s:
        s.append(rng.integers(0, 5, 5000).astype(np.uint32), vt, kt, val)
        before = {sid: s.history(sid, pitstore.MIN_TIME, pitstore.MAX_TIME) for sid in range(5)}
        s.flush()
        s.compact()
        assert len(s.stats()["segments"]) == 1
    with pitstore.Store(path, fsync=False) as s:
        for sid in range(5):
            after = s.history(sid, pitstore.MIN_TIME, pitstore.MAX_TIME)
            for key in ("valid_time", "knowledge_time", "value"):
                np.testing.assert_array_equal(after[key], before[sid][key])


def test_errors_and_closed_store(tmp_path):
    path = str(tmp_path / "db")
    s = pitstore.Store(path, fsync=False)
    with pytest.raises(pitstore.PitstoreError):
        pitstore.Store(path, fsync=False)  # locked
    s.close()
    with pytest.raises(pitstore.PitstoreError):
        s.append(1, [1], [1], [1.0])
    with pytest.raises(ValueError):
        pitstore.Store(str(tmp_path / "other"), sync="sometimes")


def brute_force_bitemporal(df, series, t, k):
    sub = df[(df.series == series) & (df.vt <= t) & (df.kt <= k)]
    if sub.empty:
        return None
    best = sub.sort_values(["vt", "kt", "seq"]).iloc[-1]
    return (int(best.vt), int(best.kt), float(best.value))


@pytest.mark.parametrize("seed", range(5))
def test_randomized_against_pandas(tmp_path, seed):
    rng = np.random.default_rng(seed)
    path = str(tmp_path / "db")
    frames = []
    seq = 0
    with pitstore.Store(path, memtable_max_records=int(rng.integers(20, 400)), fsync=False) as s:
        for step in range(60):
            n = int(rng.integers(1, 30))
            series = rng.integers(0, 4, n).astype(np.uint32)
            vt = rng.integers(0, 200, n)
            kt = vt + rng.integers(-5, 40, n)
            val = rng.normal(size=n)
            s.append(series, vt, kt, val)
            frames.append(pd.DataFrame({"series": series, "vt": vt, "kt": kt, "value": val,
                                        "seq": np.arange(seq, seq + n)}))
            seq += n
            if step % 17 == 0:
                s.flush()
            if step % 29 == 0:
                s.compact()
        df = pd.concat(frames, ignore_index=True)
        for _ in range(300):
            sid = int(rng.integers(0, 5))
            t = int(rng.integers(-10, 230))
            k = int(rng.integers(-10, 260))
            assert s.as_of(sid, t, k) == brute_force_bitemporal(df, sid, t, k)
        q = np.sort(rng.integers(-10, 260, 200))
        for sid in range(4):
            r = s.asof_join(sid, q, 3)
            for i, qi in enumerate(q):
                want = brute_force_bitemporal(df, sid, int(qi), int(qi) - 3)
                got = (int(r["valid_time"][i]), int(r["knowledge_time"][i]), float(r["value"][i])) if r["found"][i] else None
                assert got == want
