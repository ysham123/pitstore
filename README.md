<p align="center">
  <img src=".github/assets/banner.svg" alt="pitstore — Bitemporal point-in-time time-series storage engine in C++20" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ysham123/pitstore/actions/workflows/ci.yml"><img src="https://github.com/ysham123/pitstore/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-0F172A?style=flat-square&logo=cplusplus&logoColor=38BDF8" alt="C++20" />
  <img src="https://img.shields.io/badge/Python-pybind11-0F172A?style=flat-square&logo=python&logoColor=818CF8" alt="Python Bindings" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0F172A?style=flat-square" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#what-and-why">What &amp; why</a> ·
  <a href="#api">API</a> ·
  <a href="#design">Storage design</a> ·
  <a href="#results">Benchmarks</a> ·
  <a href="#look-ahead-bias-demo">Look-ahead demo</a> ·
  <a href="#build-test-benchmark">Build &amp; test</a>
</p>

---

A bitemporal, point-in-time time-series store in **C++20** with Python bindings. Every number in this file was produced by the code in this repository on the machine described under [Results](#results). Raw outputs live in [`bench/results/`](bench/results/) and [`demo/results/`](demo/results/).

```mermaid
flowchart LR
    W["append(series, valid_t, knowledge_t, val)"] --> WAL["Write-Ahead Log<br/>crash recovery"]
    W --> MEM["In-Memory Memtable"]
    MEM -->|flush| SEG["Immutable Sorted Segments<br/>on disk"]
    MEM --> Q["Point-in-Time Query<br/>as_of · range · asof_join"]
    SEG --> Q
```

## What and why

Each record is `(series_id: uint32, valid_time: int64 ns, knowledge_time: int64 ns, value: double)`.

- `valid_time` is when the observation applies (the quarter an earnings figure
  describes, the month a payrolls number measures).
- `knowledge_time` is when that value became known: the first release, or a
  later revision.

Revised data is everywhere in finance: macro releases are revised for months,
companies restate earnings, vendors backfill corrections. A backtest that reads
today's fully revised history uses numbers that did not exist at the time the
simulated decision was made. That is look-ahead bias, and it makes strategies
look better than they are.

The core query answers "what did we know at time K about series S as of valid
time T":

> among records of S with `knowledge_time <= K`, take the greatest
> `valid_time <= T`; for that valid time, return the revision with the greatest
> `knowledge_time <= K`.

pitstore keeps every revision forever and answers that query directly, for one
point or for a whole vector of backtest decision times.

## API

C++ (`include/pitstore/store.hpp`):

```cpp
pitstore::Store store = pitstore::Store::open("/data/macro");
store.append(std::vector<pitstore::Record>{{7, t_q3, t_release, 2.1}, {7, t_q3, t_revision, 2.4}});

auto p   = store.as_of(7, T, K);          // optional<Point{valid_time, knowledge_time, value}>
auto l   = store.latest(7, T);            // as_of(7, T, +inf): the naive, look-ahead view
auto r   = store.range(7, T0, T1, K);     // point-in-time view of [T0, T1] as known at K
auto h   = store.history(7, T0, T1);      // every revision in [T0, T1]
auto j   = store.asof_join(7, decision_times, lag);   // vectorized, see below

pitstore::Snapshot snap = store.snapshot();   // consistent view for a whole backtest
```

Definitions, with `visible(K)` = records whose `knowledge_time <= K`:

| Query | Result |
|---|---|
| `as_of(s, T, K)` | the record defined above, or none |
| `latest(s, T)` | `as_of(s, T, MAX_TIME)`; ignores when values were published |
| `range(s, T0, T1, K)` | for every valid time in `[T0, T1]` with a record in `visible(K)`, its newest revision in `visible(K)`, sorted by valid time |
| `history(s, T0, T1, K)` | every record with valid time in `[T0, T1]` in `visible(K)`, sorted by (valid time, knowledge time) |
| `as_of_batch(s, T[], K[])` | entry `i` is `as_of(s, T[i], K[i])` |
| `asof_join(s, q[], lag)` | entry `i` is `as_of(s, q[i], q[i] - lag)`, the subtraction saturating at the int64 limits |

`asof_join` is the backtest primitive. For a strategy that decides at time
`q[i]`, it returns the latest observation with `valid_time <= q[i]` whose value
had been published at least `lag` before `q[i]`. `lag = 0` means "anything
known at the decision time"; a positive lag models publication or processing
delay. Results come back column-wise with a `found` mask (value NaN and
timestamps `MIN_TIME` where nothing is visible). Sorted query times use a
galloping search; any order is accepted.

Identity and ties: a fact is identified by `(series_id, valid_time,
knowledge_time)`. Different knowledge times are revisions and are all kept.
Appending a record whose triple already exists replaces the earlier value
(last write wins, including within one batch); that is a correction of the same
fact, not a revision. Bounds are inclusive: a record with `knowledge_time == K`
is visible at `K`, and `valid_time == T` counts as `<= T`.

Python (`pip install -e .`):

```python
import numpy as np, pitstore
with pitstore.Store("/data/macro") as db:
    db.append(7, valid_time_ns, knowledge_time_ns, values)   # numpy arrays; series may be an array too
    r = db.asof_join(7, decision_times_ns, knowledge_lag=0)  # dict of numpy arrays
    signal = r["value"]                                      # NaN where r["found"] is False
```

## Design

```
            append(batch)
                 |
                 v
  +-------------------------+     write() + optional fdatasync, before the call returns
  | write-ahead log (WAL)   |<---------------------------------------------------------
  +-------------------------+
                 |
                 v
  +-------------------------+   memtable_max_records reached
  | memtable (skiplist)     |------------------------------+
  +-------------------------+                              v
                                          +--------------------------------+
   readers: memtable, then                | immutable columnar segments    |
   segments newest to oldest              | (mmap), merged by compaction   |
                                          +--------------------------------+
                         MANIFEST (atomic rename) lists the live files
```

### Memtable

A skiplist with one writer and lock-free readers. Every record gets a unique
64-bit sequence number and the skiplist key is `(series, valid_time,
knowledge_time, sequence)`, so an insert never modifies an existing node and
duplicate facts are distinct entries resolved at read time (highest visible
sequence wins). Nodes are fully initialized before they are linked; links are
published with release stores and read with acquire loads. Memory comes from a
per-memtable bump arena and is freed when the memtable is dropped.

A batch is sorted and inserted in key order, each search starting from the
previous insertion point instead of the list head. On the 10.5 million row
benchmark this roughly doubled ingest throughput and cut WAL recovery time by
about 3x compared with inserting record by record (measured before and after
the change on this machine).

### Segments

Immutable files, sorted by `(series_id, valid_time, knowledge_time)` with unique
keys, stored column by column and memory mapped read-only; queries read the
mapping directly.

```
header (256 B): magic "PITSEG01", version, row count, series count, fence
                stride, tree fanout, file size, 7 section descriptors
                {offset, length, CRC32C}, header CRC32C
series_id       u32[n]
valid_time      i64[n]
knowledge_time  i64[n]
value           f64[n]
directory       40 B per series: id, begin row, end row, min and max valid_time
fence           i64[ceil(n/64)]: every 64th valid_time
min tree        upper levels of a fanout-16 tree of knowledge_time minima
```

Every section is 64-byte aligned and checksummed. Header, directory and index
checksums are always verified on open, and the directory is checked
structurally so a damaged file can never send a query outside the mapping.
Column checksums are verified on open by default (`verify_checksums_on_open`).
The `series_id` column is redundant with the directory and kept so the four
columns can be read without the index.

Point lookup in one segment:

1. Binary search the directory for the series (its per-series sparse index).
2. `p` = first row of the series with `valid_time > T`: binary search the
   fence array, which fits in cache, then one 64-entry block of the column.
3. The answer is the largest row `i < p` in the series with
   `knowledge_time[i] <= K`. Every row in `(i, p)` has `knowledge_time > K`, so
   no later valid time is visible; within row `i`'s valid time, knowledge times
   ascend, so `i` is the newest visible revision. This "rightmost element
   `<= K`" search uses the min tree and costs `O(16 log_16 n)` regardless of how
   many recent revisions are invisible at `K`. Without the tree it is a
   backward scan whose length grows with how far `K` lags `T`.

A query consults the memtable, the memtable being flushed (if any) and each
segment, newest first, and keeps the candidate with the greatest
`(valid_time, knowledge_time)`; on an exact tie the newer source wins.

### Write-ahead log

Every append batch becomes one log record, written with a single `write()`
before `append()` returns. All integers are little endian.

```
file header (16 bytes)
 0       8          12         16
 +-------+----------+----------+
 | magic | version  | CRC32C   |    magic = "PITWAL01", CRC over bytes 0..11 (masked)
 +-------+----------+----------+

record (one per batch)
 0        4         8                16         20         24
 +--------+---------+----------------+----------+----------+------------------------------+
 | len L  | CRC32C  | first sequence | count n  | reserved | n x 28-byte entries          |
 | u32    | u32     | u64            | u32      | u32 = 0  |                              |
 +--------+---------+----------------+----------+----------+------------------------------+
          |<------------------------ payload, L = 16 + 28 n bytes ----------------------->|
 CRC32C covers the 4 length bytes followed by the payload, stored masked.

entry (28 bytes)
 0          4                  12                 20          28
 +----------+------------------+------------------+-----------+
 | series   | valid_time       | knowledge_time   | value     |
 | u32      | i64              | i64              | f64       |
 +----------+------------------+------------------+-----------+
```

CRC32C (Castagnoli) is implemented in `src/crc32c.cpp` twice: a portable
slicing-by-8 table version and an SSE4.2 `crc32` instruction version chosen at
runtime. Both are tested against the RFC 3720 vectors and against each other.
Stored CRCs are masked (rotated plus a constant, as in LevelDB) so that
checksumming data that contains checksums does not degenerate.

`Options::wal.sync` sets durability:

| Mode | fdatasync | Survives process crash | Survives power loss |
|---|---|---|---|
| `kEveryBatch` | after every batch, before `append()` returns | all acknowledged batches | all acknowledged batches, if the device honours flushes |
| `kBatched` (default) | once per `sync_bytes` (4 MiB) of log | all acknowledged batches | all but up to `sync_bytes` of the most recent |
| `kNever` | at log rotation and close only | all acknowledged batches | unbounded loss since the last sync |

Process crashes lose nothing that was acknowledged in any mode because every
batch reaches the kernel before the call returns. The power-loss column follows
from the code, not from a power-cut test; this environment cannot cut power.

### Recovery

`Store::open`:

1. Read `MANIFEST` (written atomically by rename): the live segments, the
   oldest live log number, the last sequence number contained in segments.
2. Open and validate every listed segment; a missing or corrupt one is a hard
   error, never silently skipped.
3. Delete debris from interrupted work: `*.tmp` files, segments the manifest
   does not list, logs older than the live log number.
4. Replay live logs in order. Each record must have a valid length, matching
   CRC, well-formed payload and the next expected sequence number. Replay stops
   at the first record that fails any check. The valid prefix is kept, the log
   is truncated to it, and any later log files are renamed `*.corrupt` (they
   cannot be applied without leaving a gap). `recovery_report()` says what was
   discarded and why. Recovery never crashes on bad input; the tests feed it
   every truncation offset, every single-bit flip of a record, zero tails and
   random garbage.

### Flush and compaction

Flush: sync and rotate the log, freeze the memtable (readers still see it),
write the segment to a temporary file, fsync, rename, fsync the directory,
then rewrite the manifest. Only after the manifest rename are the old logs
deleted. A crash at any point leaves either the old state plus logs that
replay, or the new state plus debris that the next open removes. Tests capture
the directory at each of these points and recover from it.

Compaction is a merge of sorted segments (two-way, or a heap-based k-way merge
for more inputs) that keeps every distinct `(series, valid_time,
knowledge_time)`; for exact duplicates the newer segment wins. Revisions are
never merged away. Automatic compaction after each flush merges the two newest
segments while the older has fewer than `compaction_growth_factor` (default 4)
times the rows of the newer, so segment sizes grow geometrically and the
segment count stays logarithmic. Only contiguous runs of segments are merged,
which preserves the age order that duplicate resolution depends on.
`compact()` merges everything on disk.

### Concurrency model

- Any number of reader threads, one writer at a time. Writer calls (`append`,
  `flush`, `compact`, `sync`, `close`) are serialized by a mutex, so calling
  them from several threads is safe but not parallel. Flush and compaction run
  synchronously on the writer's thread.
- The set of sources (memtable, frozen memtable, segments) is an immutable
  `Version` object that the writer replaces, never mutates.
- Point queries (`Store::as_of`, `latest`) lock one of 32 per-thread reader
  slots (a "big reader" lock: each thread gets its own padded mutex, the writer
  locks all of them only to swap the version), so readers on different threads
  do not share a cache line. They see the current version plus every batch
  committed so far.
- `Store::snapshot()` copies the version pointer and the committed sequence
  number. A snapshot is immutable: it shows every batch committed before it
  was taken and nothing after, across later appends, flushes and compactions.
  Use one per backtest for repeatable results; batch queries on the `Store`
  take one internally.
- Batches are atomic for readers: the writer inserts the whole batch, then
  publishes its last sequence number with a release store.

### Invariants (each is tested)

1. Every query returns exactly what the brute-force reference model returns,
   bit for bit (differential test).
2. Revisions are never lost: flush and compaction preserve every distinct
   `(series, valid_time, knowledge_time)`.
3. After a crash, the store contains exactly a prefix of the acknowledged
   batches; after a process crash, all of them.
4. A snapshot is a gap-free prefix of the commit order, identical across
   series (batch atomicity), and never older than an earlier snapshot taken by
   the same thread.
5. Segments are sorted with unique keys and their fence and min tree match
   their columns (`Segment::validate`).

## Results

Machine (from `bench/results/cpp_bench.txt`): Intel Xeon Processor @ 2.10GHz
(KVM guest, model 207), 4 logical CPUs, 16 GB RAM, Linux 6.18, ext4 on a
virtual disk. GCC 13.3.0, `-O3 -DNDEBUG -std=c++20`, CRC32C via SSE4.2.
Python 3.13, numpy 2.5.3, pandas 3.0.5.

Benchmark data set: 2,000 series x 2,100 daily valid times, each with 1 to 4
releases (first release 1 day after the valid time, revisions 1 to 30 days
apart), 10,499,502 records, appended in knowledge-time order so first releases
interleave with revisions of older dates. Latency rows time each call with
`steady_clock` (median timer overhead 29 ns, included) after a warm-up pass of
1M different queries; data is in the page cache.

| Metric | Number | Conditions |
|---|---|---|
| Ingest, WAL off | 925.7k rows/s | 10.5M rows, batches of 10,000, includes 10 flushes and 8 automatic compactions |
| Ingest, WAL on, no fsync | 815.3k rows/s | same |
| Ingest, WAL on, fsync every 4 MiB (default) | 819.4k rows/s | same, 70 fdatasyncs |
| Ingest, WAL on, fsync every batch | 701.8k rows/s | same, batches of 10,000, 1,050 fdatasyncs |
| Ingest, WAL on, fsync every batch | 282.4k rows/s | 200,000 rows in batches of 100, 2,000 fdatasyncs |
| Point `as_of`, K = T | p50 667 ns, p99 1,138 ns, p99.9 7,574 ns | 1 segment, 10.5M rows, 1M random queries, 1 thread |
| Point `as_of`, K = T + U(-10d, 90d) | p50 636 ns, p99 1,145 ns, p99.9 8,691 ns | same |
| Point `as_of`, K = T - 365d | p50 901 ns, p99 1,435 ns, p99.9 20,121 ns | same; 82.5% of queries find a record |
| Point `as_of`, K = T - 365d, min tree off | p50 1,225 ns, p99 2,528 ns, p99.9 27,788 ns | ablation, same queries |
| Point `as_of`, K = T, 2 segments | p50 768 ns, p99 1,315 ns, p99.9 16,782 ns | store as left by ingest, before full compaction |
| Point `as_of`, 4 threads | 7.06M queries/s (1 thread: 1.60M) | 1 segment, 1M queries per thread |
| `asof_join`, sorted query times | 20.92M queries/s | C++, 1 segment, 1,000 calls of 10,000 times, lag 0 |
| `asof_join`, unsorted query times | 6.42M queries/s | same queries shuffled |
| Same queries as single `as_of` calls | 10.31M queries/s | one Snapshot, C++ loop |
| Python `asof_join` vs `pandas.merge_asof`, single-time problem | 33.55M vs 4.82M queries/s | 2M rows, 2M queries, 1,000 series, identical results, median of 5 |
| Python `asof_join` vs vectorized pandas, bitemporal | 13.95M vs 3.67M queries/s | 5.0M rows, 2M queries, lag 0, identical results; pandas needs 3.05 s of per-lag preprocessing on top (0.56M queries/s including it) |
| Python `asof_join` vs naive pandas, bitemporal | 13.95M vs 2,619 queries/s | naive timed on a 2,000-query sample, rows pre-split by series |
| Full compaction | 5.32M rows/s | 2 segments, 10.5M rows, 1.97 s |
| Recovery (WAL replay on open) | 7.31 s for 10M records (1.37M records/s) | 280 MB log, 1,000 batches, files in page cache |
| Recovery | 0.58 s for 1M records | 28 MB log |
| Store open with full checksum verification | 0.058 s | 2 segments, 10.5M rows (0.003 s without column checksums) |
| Segment bytes written / raw bytes ingested | 4.00 | default growth factor 4, 1M-record memtable, 10.5M rows |

How to read these:

- Tails. The machine itself adds latency spikes: a fixed in-cache loop of
  similar length measured 1M times had p50 578 ns but p99.9 6,383 ns and a max
  of 0.77 ms (`machine noise floor` in the benchmark output). Point query p99.9
  sits above that floor, and maxima of a few milliseconds are scheduling
  events. Mapping segments with `MAP_POPULATE` was tried and did not change
  p99.9, so the tail is not page faults.
- Variance. Numbers that touch the disk or several cores moved between runs on
  this VM. Over the three full runs with the current read path, 4-thread point
  query throughput ranged from 3.2M to 7.1M queries/s. Over four full runs,
  ingest with an fsync every 100 rows ranged from 17k to 282k rows/s (2,000
  write plus fdatasync pairs took between 0.7 s and 11.5 s on the virtual
  disk). The table shows the last run, whose full output is committed.
- The min tree is not free. When `K` is close to `T` (the usual backtest case)
  the visible revision is usually one or two rows back and a plain backward
  scan is slightly faster (p50 607 ns vs 667 ns at K = T). The tree pays off
  when `K` lags `T`: at one year it cut p99 from 2,528 ns to 1,435 ns, and its
  worst case stays logarithmic where the scan's grows with the lag.
- The fence array cut p50 from 747 ns to 667 ns at K = T.
- Python vs C++ join throughput differ because the data sets differ: the
  pandas comparison uses 2M to 5M rows, which mostly fit in cache; the C++
  benchmark uses 10.5M rows.
- pandas comparison fairness: same data, same queries, results checked equal
  before timing, every method warmed up once, median of 5 runs, single thread.
  pitstore pays one Python call per series (1,000 calls); pandas does one
  vectorized call. One-time costs are reported separately: building the
  pitstore store took 0.47 s (single-time) and 2.28 s (bitemporal, load, flush
  and compact); pandas needs a 0.11 s or 2.31 s sort. The vectorized pandas
  bitemporal method (activation time = max(valid_time, knowledge_time + lag),
  running max of rank, `merge_asof`) only works because the lag is the same for
  every query; pitstore's `as_of_batch` does not need that.
- Write amplification of about 4 means each ingested byte was written to
  segments about four times by flushes and automatic compactions (the segment
  format itself adds about 2.5% over 28 bytes per row for the fence array, min
  tree, directory and header).

## Look-ahead bias demo

`demo/lookahead_demo.py`, SYNTHETIC data only. A monthly indicator `x_t`
(AR(1), coefficient 0.5) is published three times: a noisy first release 15
days after the period (`x_t + e_t`), a revision at 45 days (`x_t + 0.4 e_t`)
and the true value at 90 days. An asset's return over the month after each
decision is `0.01 x_t / sd(x) + N(0, 0.04^2)`. The strategy decides 20 days
after each period ends and holds `sign(signal)` for a month. Both backtests read
the same pitstore store: the naive one uses the latest revised value
(`as_of_batch` with `K = MAX_TIME`), the point-in-time one uses
`asof_join(series, decision_times, 0)`. The script asserts that the store
returns exactly the final value and exactly the first release respectively.

500 seeds x 240 months, annualized Sharpe ratio, mean over seeds with a normal
95% confidence interval (`demo/results/lookahead.txt`):

| First-release noise sd | Naive (look-ahead) Sharpe | Point-in-time Sharpe | Gap | Seeds where naive > PIT |
|---|---|---|---|---|
| 0.0 | 0.677 [0.657, 0.696] | 0.677 [0.657, 0.696] | 0.000 [0.000, 0.000] | 0.0% |
| 0.5 | 0.677 [0.657, 0.696] | 0.620 [0.600, 0.640] | 0.057 [0.042, 0.072] | 62.6% |
| 1.0 | 0.677 [0.657, 0.696] | 0.504 [0.484, 0.524] | 0.172 [0.153, 0.192] | 77.6% |
| 2.0 | 0.677 [0.657, 0.696] | 0.316 [0.295, 0.336] | 0.361 [0.338, 0.384] | 92.0% |

Noise is in units of the indicator's innovation (sd of `x` is 1.155). With
noise 0 the two backtests see identical values and the gap is exactly zero,
which checks the harness. The size of the gap is a property of these chosen
parameters, not an estimate for any real indicator: the point is that the
naive backtest overstates the strategy whenever revisions carry information
the decision could not have had.

## Build, test, benchmark

Requirements: a C++20 compiler (tested with GCC 13.3), CMake 3.25+, Ninja or
Make; for Python, `pip` and a compiler. No third-party C++ dependencies; the
test harness is in `tests/harness.hpp`.

```sh
# Release build and tests
cmake --preset release
cmake --build --preset release
ctest --preset release

# Sanitizers
cmake --preset asan-ubsan && cmake --build --preset asan-ubsan && ctest --preset asan-ubsan
cmake --preset tsan       && cmake --build --preset tsan       && ctest --preset tsan

# Python bindings (inside a virtual environment)
pip install pybind11 pytest pandas
pip install -e .           # or: cmake -DPITSTORE_BUILD_PYTHON=ON ...
python -m pytest -q python/tests

# Benchmarks and demo (writes bench/results and demo/results)
./bench/run_all.sh
```

Test status in this environment (GCC 13.3, Linux 6.18):

| Build | C++ result | Notes |
|---|---|---|
| Release | 48 of 48 cases passed, 2,128,720 checks | 9 CTest groups |
| ASan + UBSan (`-D_GLIBCXX_ASSERTIONS`) | 48 of 48 passed, no sanitizer reports | |
| TSan | 48 of 48 passed, no sanitizer reports | |
| Python (pytest) | 11 of 11 passed | includes randomized comparison with pandas brute force |

What the C++ tests cover:

- CRC32C: RFC 3720 vectors, hardware vs portable on random unaligned buffers,
  incremental extension, every single-bit flip detected.
- WAL: round trip; truncation at every byte offset of a log; every bit flip in
  a record; zero and garbage tails; bad file header; sequence gaps; impossible
  lengths.
- Segments: encode/decode round trip, rejection of unsorted or duplicate input,
  flipped bytes in the header and every section reported as corruption,
  truncated files, queries against brute force with every index combination.
- Store: truncating the WAL at every byte offset of its last record yields
  exactly the committed prefix and the store keeps working; corruption in the
  middle of a log quarantines later logs; crashes captured at every point of
  flush and compaction recover to the full acknowledged state with no debris;
  compaction preserves every revision; locking, missing and corrupt files,
  WAL disabled, lifecycle errors, segment count under automatic compaction.
- Query edge cases in five physical layouts (memtable, one segment, segment per
  batch, compacted, mixed) and after reopen: empty store, unknown series, all
  revisions after K, inclusive bounds, out-of-order revisions, exact duplicates,
  ties on valid time, int64 extremes and lag saturation, range semantics,
  `asof_join` vs point queries, snapshot repeatability.
- Differential: 30 seeds x 4,000 = 120,000 random operations (71,846 appends of
  459,377 records with out-of-order revisions, exact duplicates, extreme
  timestamps, NaN and infinities; 9,677 explicit flushes plus automatic ones;
  2,969 compactions; 3,714 reopens; 3,248 simulated process crashes; 1,513
  torn-tail crashes where the crashed copy's last log record is cut, bit
  flipped or followed by garbage; 4,135 crashes captured inside flush or
  compaction), with 360,000 random query calls (`as_of`, `latest`, `range`,
  `history`, `asof_join`, `as_of_batch`) each compared bit for bit against a
  brute-force reference model. Store options (memtable size, sync mode,
  compaction policy, index switches, checksum verification) are re-randomized
  on reopen.
- Concurrency: three reader threads verify snapshot invariants and query
  results while a writer appends, flushes and compacts (about 190 flushes and
  170 compactions per run).

The full test run takes about 2.5 minutes in Release here, almost all of it
filesystem metadata work in the differential test (on tmpfs it takes about 12
seconds; set `TMPDIR` to move it). Crash tests set `Options::fsync = false`
because they simulate process crashes by copying files, which fsync does not
affect.

CI: `.github/workflows/ci.yml` runs Release, ASan/UBSan and TSan builds and
tests, a benchmark smoke run, and the Python tests on `ubuntu-latest`. It has
not been run from this environment.

## Limitations

- Single node, single writer. Flush and compaction run on the writer's thread,
  so an append that triggers them waits (about 0.2 s per 1M-record flush; the
  8 automatic compactions during the 10.5M-row ingest took 3.9 to 4.9 s in
  total).
- No compression. 28 bytes per record plus about 0.7 bytes per record of
  index (fence array and min tree).
- Compaction materializes its output in memory (28 bytes per row) before
  writing it.
- The memtable lookup for one point walks backwards over invisible entries one
  skiplist search at a time; it is bounded by the memtable size but not
  logarithmic like the segment path.
- Holding a `Snapshot` keeps its memtables and segment files (mapped, even if
  unlinked) alive until it is released.
- Power-loss durability follows from fsync placement and is not tested; crash
  tests cover process crashes and torn final writes.
- The on-disk formats are little endian only and have no versioned migration
  path beyond a format number.
- Benchmarks ran in a 4-vCPU VM with a virtual disk and warm page cache; cold
  reads, other filesystems and other hardware will differ. Latencies include
  timer overhead. Synthetic data with uniform random queries; real query
  patterns with locality will be faster, adversarial ones (K far behind T,
  many segments) slower. The pandas comparison measures what pandas offers, not
  the best possible pandas or numpy code.

## Layout

```
include/pitstore/   public API: store.hpp, types.hpp, options.hpp, error.hpp, crc32c.hpp
src/                memtable, segment, WAL, manifest, query path, recovery
tests/              harness, unit, differential and concurrency tests
python/             pybind11 module and pytest suite
bench/              C++ benchmark, pandas comparison, results
demo/               look-ahead bias demo and results
```

## References

- R. T. Snodgrass. *Developing Time-Oriented Database Applications in SQL.*
  Morgan Kaufmann, 1999. (Valid time and transaction time.)
- C. S. Jensen et al. "A consensus glossary of temporal database concepts."
  *SIGMOD Record* 23(1), 1994.
- M. Fowler. "Bitemporal History." martinfowler.com, 2021.
- P. O'Neil, E. Cheng, D. Gawlick, E. O'Neil. "The Log-Structured Merge-Tree
  (LSM-Tree)." *Acta Informatica* 33(4), 1996.
- N. Dayan, M. Athanassoulis, S. Idreos. "Monkey: Optimal Navigable Key-Value
  Store." SIGMOD 2017. (Fence pointers and per-level tuning.)
- LevelDB log format and skiplist design, github.com/google/leveldb (`doc/log_format.md`, `db/skiplist.h`).
- W. Pugh. "Skip Lists: A Probabilistic Alternative to Balanced Trees."
  *Communications of the ACM* 33(6), 1990.
- G. Castagnoli, S. Braeuer, M. Herrmann. "Optimization of Cyclic Redundancy-Check
  Codes with 24 and 32 Parity Bits." *IEEE Transactions on Communications*
  41(6), 1993. (The CRC32C polynomial.)
- J. Satran et al. RFC 3720, "Internet Small Computer Systems Interface
  (iSCSI)", 2004, appendix B.4. (CRC32C test vectors.)
- M. Lopez de Prado. *Advances in Financial Machine Learning.* Wiley, 2018.
  (Backtest overfitting and look-ahead bias.)
