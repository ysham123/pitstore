#include "pitstore/store.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <map>
#include <mutex>
#include <optional>
#include <queue>
#include <tuple>

#include "file_util.hpp"
#include "manifest.hpp"
#include "memtable.hpp"
#include "reader_slots.hpp"
#include "segment.hpp"
#include "version.hpp"
#include "wal.hpp"

namespace pitstore {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct DirListing {
  std::map<std::uint64_t, fs::path> segments;
  std::map<std::uint64_t, fs::path> wals;
  std::vector<fs::path> temporaries;
  std::uint64_t max_number = 0;
};

DirListing list_directory(const fs::path& dir) {
  DirListing out;
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (!entry.is_regular_file()) continue;
    const std::string name = entry.path().filename().string();
    if (const auto n = parse_segment_file_name(name)) {
      out.segments[*n] = entry.path();
      out.max_number = std::max(out.max_number, *n);
    } else if (const auto w = parse_wal_file_name(name)) {
      out.wals[*w] = entry.path();
      out.max_number = std::max(out.max_number, *w);
    } else if (name.ends_with(".tmp")) {
      out.temporaries.push_back(entry.path());
    }
  }
  return out;
}

// Two-way merge, the common case for automatic compaction.
Columns merge_two(const Segment& older, const Segment& newer) {
  const auto as = older.series_column(), bs = newer.series_column();
  const auto av = older.valid_time_column(), bv = newer.valid_time_column();
  const auto ak = older.knowledge_time_column(), bk = newer.knowledge_time_column();
  const auto ax = older.value_column(), bx = newer.value_column();
  const std::size_t na = as.size(), nb = bs.size();
  Columns out;
  out.reserve(na + nb);
  std::size_t i = 0, j = 0;
  while (i < na && j < nb) {
    const auto ka = std::tie(as[i], av[i], ak[i]);
    const auto kb = std::tie(bs[j], bv[j], bk[j]);
    if (ka < kb) {
      out.push_back(as[i], av[i], ak[i], ax[i]);
      ++i;
    } else if (kb < ka) {
      out.push_back(bs[j], bv[j], bk[j], bx[j]);
      ++j;
    } else {  // same fact in both: the newer segment wins
      out.push_back(bs[j], bv[j], bk[j], bx[j]);
      ++i;
      ++j;
    }
  }
  for (; i < na; ++i) out.push_back(as[i], av[i], ak[i], ax[i]);
  for (; j < nb; ++j) out.push_back(bs[j], bv[j], bk[j], bx[j]);
  return out;
}

// k-way merge of segments given oldest first. Every distinct
// (series, valid_time, knowledge_time) key survives; when several inputs hold
// the same key, the newest input's value is kept.
Columns merge_segments(const std::vector<std::shared_ptr<const Segment>>& inputs) {
  if (inputs.size() == 2) return merge_two(*inputs[0], *inputs[1]);
  struct Cursor {
    const Segment* seg;
    std::size_t pos;
    std::size_t age;  // larger is newer
  };
  const auto key = [](const Cursor& c) {
    return std::tuple(c.seg->series_column()[c.pos], c.seg->valid_time_column()[c.pos],
                      c.seg->knowledge_time_column()[c.pos]);
  };
  // priority_queue keeps the "largest" element on top; define the order so the
  // top is the smallest key and, among equal keys, the newest input.
  const auto lower_priority = [&key](const Cursor& a, const Cursor& b) {
    const auto ka = key(a);
    const auto kb = key(b);
    if (ka != kb) return ka > kb;
    return a.age < b.age;
  };
  std::priority_queue<Cursor, std::vector<Cursor>, decltype(lower_priority)> heap(lower_priority);
  std::size_t total = 0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    total += inputs[i]->row_count();
    heap.push(Cursor{inputs[i].get(), 0, i});
  }
  Columns out;
  out.reserve(total);
  while (!heap.empty()) {
    Cursor c = heap.top();
    heap.pop();
    const SeriesId s = c.seg->series_column()[c.pos];
    const Timestamp vt = c.seg->valid_time_column()[c.pos];
    const Timestamp kt = c.seg->knowledge_time_column()[c.pos];
    const std::size_t n = out.size();
    if (n == 0 || out.series[n - 1] != s || out.vt[n - 1] != vt || out.kt[n - 1] != kt) {
      out.push_back(s, vt, kt, c.seg->value_column()[c.pos]);
    }
    if (++c.pos < c.seg->row_count()) heap.push(c);
  }
  return out;
}

}  // namespace

struct Store::Impl {
  Impl(fs::path directory, Options options) : dir(std::move(directory)), opts(std::move(options)) {}
  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  ~Impl() {
    try {
      close();
    } catch (...) {
      // Destructors must not throw; call Store::close() to observe errors.
    }
  }

  const fs::path dir;
  const Options opts;
  detail::DirLock lock;

  mutable std::mutex write_mu;  // serializes writer operations
  // `version` is replaced only by the writer (holding write_mu) with every
  // reader slot locked. Readers read it holding their own slot; the writer and
  // anything else holding write_mu may read it without a slot.
  mutable detail::ReaderSlots slots;
  std::shared_ptr<const detail::Version> version;
  std::atomic<std::uint64_t> committed_seq{0};
  std::atomic<bool> closed{false};

  // Writer state, guarded by write_mu.
  std::optional<WalWriter> wal;
  std::vector<std::uint64_t> wal_files;  // log files on disk that are still live
  Manifest manifest;
  std::uint64_t next_file = 1;
  std::uint64_t last_seq = 0;
  bool failed = false;
  std::string failure;  // what made the store fail
  Stats counters;
  std::uint64_t wal_bytes_retired = 0;
  std::uint64_t wal_syncs_retired = 0;
  RecoveryReport recovery;

  void hook(std::string_view point) const {
    if (opts.test_hook) opts.test_hook(point);
  }

  // Requires write_mu (or the single-threaded open path).
  std::shared_ptr<const detail::Version> current() const { return version; }

  void install(std::shared_ptr<const detail::Version> v) {
    std::shared_ptr<const detail::Version> old;
    slots.lock_all();
    old = std::move(version);
    version = std::move(v);
    slots.unlock_all();
    // `old` is released here, outside the locks; destroying a memtable or
    // unmapping segments can take a while.
  }

  void check_open() const {
    if (closed.load(std::memory_order_acquire)) throw Error(ErrorCode::kClosed, "store is closed");
  }

  void check_writable() const {
    check_open();
    if (failed) {
      throw Error(ErrorCode::kFailedState, "an earlier write failed (" + failure + "); reopen the store to recover");
    }
  }

  // Records the first failure; every later write throws kFailedState. Must be
  // called from inside a catch block.
  void mark_failed() {
    if (failed) return;
    failed = true;
    try {
      throw;
    } catch (const std::exception& e) {
      failure = e.what();
    } catch (...) {
      failure = "unknown error";
    }
  }

  void open_new_wal() {
    const std::uint64_t num = next_file++;
    wal = WalWriter::create(dir / wal_file_name(num), opts.wal.sync, opts.wal.sync_bytes, opts.fsync);
    wal_files.push_back(num);
  }

  void retire_wal() {
    if (!wal) return;
    wal_bytes_retired += wal->bytes_appended();
    wal->close();
    wal_syncs_retired += wal->syncs();
    wal.reset();
  }

  void remove_obsolete_wals() {
    std::vector<std::uint64_t> keep;
    for (std::uint64_t num : wal_files) {
      if (num < manifest.log_number) {
        std::error_code ec;
        fs::remove(dir / wal_file_name(num), ec);  // leftovers are removed on the next open
      } else {
        keep.push_back(num);
      }
    }
    wal_files.swap(keep);
  }

  void recover();
  void append(std::span<const Record> batch);
  void flush_locked();
  void compact_range_locked(std::size_t first, std::size_t last);
  void maybe_compact_locked();
  void close();
};

void Store::Impl::recover() {
  const auto t0 = Clock::now();
  std::error_code ec;
  if (!fs::exists(dir, ec)) {
    if (!opts.create_if_missing) {
      throw Error(ErrorCode::kInvalidArgument, "store directory does not exist: " + dir.string());
    }
    fs::create_directories(dir);
  } else if (!fs::is_directory(dir)) {
    throw Error(ErrorCode::kInvalidArgument, "not a directory: " + dir.string());
  }
  lock = detail::DirLock::acquire(dir / kLockName);

  const DirListing listing = list_directory(dir);
  std::optional<Manifest> m = read_manifest(dir);
  if (m.has_value()) {
    if (opts.error_if_exists) throw Error(ErrorCode::kInvalidArgument, "store already exists: " + dir.string());
  } else {
    if (!listing.segments.empty() || !listing.wals.empty()) {
      throw Error(ErrorCode::kCorruption, "MANIFEST is missing but data files exist in " + dir.string());
    }
    m = Manifest{};
    write_manifest(dir, *m, opts.fsync);
  }
  manifest = *m;
  next_file = std::max(manifest.next_file_number, listing.max_number + 1);

  // Segments named by the manifest must all be present and valid.
  std::vector<std::shared_ptr<const Segment>> segments;
  for (std::uint64_t num : manifest.segments) {
    const fs::path p = dir / segment_file_name(num);
    if (!fs::exists(p)) throw Error(ErrorCode::kCorruption, "segment listed in MANIFEST is missing: " + p.string());
    segments.push_back(Segment::open(p, num, opts.verify_checksums_on_open));
  }
  recovery.segments_opened = segments.size();

  // Remove debris from interrupted flushes and compactions: temporary files,
  // segments the manifest does not reference, logs already covered by
  // segments.
  for (const fs::path& p : listing.temporaries) {
    if (fs::remove(p, ec)) ++recovery.debris_files_removed;
  }
  for (const auto& [num, p] : listing.segments) {
    if (std::find(manifest.segments.begin(), manifest.segments.end(), num) == manifest.segments.end()) {
      if (fs::remove(p, ec)) ++recovery.debris_files_removed;
    }
  }
  std::vector<std::pair<std::uint64_t, fs::path>> live;
  for (const auto& [num, p] : listing.wals) {
    if (num < manifest.log_number) {
      if (fs::remove(p, ec)) ++recovery.debris_files_removed;
    } else {
      live.emplace_back(num, p);
    }
  }

  // Replay live logs in order into a fresh memtable.
  auto mem = std::make_shared<MemTable>();
  std::uint64_t expected = manifest.last_sequence + 1;
  for (std::size_t i = 0; i < live.size(); ++i) {
    const auto& [num, path] = live[i];
    const WalReplayResult res = replay_wal(path, expected, [&mem](std::uint64_t first, std::span<const Record> recs) {
      mem->insert_batch(recs, first);
    });
    ++recovery.wal_files_replayed;
    recovery.batches_replayed += res.batches;
    recovery.records_replayed += res.records;
    expected = res.next_seq;
    if (res.clean()) {
      wal_files.push_back(num);
      continue;
    }
    // Stop at the first bad record: keep the valid prefix, drop the rest.
    recovery.wal_tail_discarded = true;
    recovery.stop_reason = to_string(res.stop);
    recovery.stop_file = path.filename().string();
    recovery.discarded_bytes += res.file_bytes - res.valid_bytes;
    if (res.valid_bytes < kWalFileHeaderSize) {
      fs::remove(path);
    } else {
      detail::truncate_file(path, res.valid_bytes, opts.fsync);
      wal_files.push_back(num);
    }
    // Logs after a bad record cannot be applied without leaving a gap. Keep
    // them for inspection under a name recovery ignores.
    for (std::size_t j = i + 1; j < live.size(); ++j) {
      recovery.discarded_bytes += fs::file_size(live[j].second);
      fs::path quarantined = live[j].second;
      quarantined += ".corrupt";
      fs::rename(live[j].second, quarantined);
      ++recovery.quarantined_wal_files;
    }
    break;
  }
  last_seq = expected - 1;
  committed_seq.store(last_seq, std::memory_order_release);

  auto v = std::make_shared<detail::Version>();
  v->mem = std::move(mem);
  v->segments = std::move(segments);
  install(std::move(v));

  if (opts.wal.enabled) open_new_wal();
  if (opts.fsync) detail::fsync_directory(dir);
  recovery.seconds = seconds_since(t0);
}

void Store::Impl::append(std::span<const Record> batch) {
  std::lock_guard<std::mutex> g(write_mu);
  check_writable();
  if (batch.empty()) return;
  if (batch.size() > kMaxBatchRecords) {
    throw Error(ErrorCode::kInvalidArgument, "batch exceeds kMaxBatchRecords");
  }
  const std::uint64_t first = last_seq + 1;
  try {
    if (wal) wal->append(first, batch);
    // The writer is the only thread that replaces `version`, so reading it
    // here without a reader slot cannot race with a write.
    version->mem->insert_batch(batch, first);
  } catch (...) {
    mark_failed();
    throw;
  }
  last_seq = first + batch.size() - 1;
  committed_seq.store(last_seq, std::memory_order_release);
  counters.rows_appended += batch.size();
  if (version->mem->entry_count() >= opts.memtable_max_records) {
    // The batch is already committed. A failure of the flush it triggers is
    // recorded (the store enters the failed state and the next write reports
    // it) rather than thrown, so an exception from append() always means the
    // batch was not acknowledged.
    try {
      flush_locked();
    } catch (...) {
      // flush_locked has already called mark_failed().
    }
  }
}

void Store::Impl::flush_locked() {
  const std::shared_ptr<const detail::Version> v = current();
  if (v->mem->empty()) return;
  const auto t0 = Clock::now();
  try {
    // 1. Rotate the log. Records already in the old log will be covered by
    //    the new segment; the old log is synced first so a later log can never
    //    be durable while an earlier one has a hole.
    std::optional<WalWriter> next_wal;
    std::uint64_t new_log_number = next_file;  // with the log disabled, all logs are obsolete
    if (opts.wal.enabled) {
      if (wal) wal->sync();
      new_log_number = next_file++;
      next_wal = WalWriter::create(dir / wal_file_name(new_log_number), opts.wal.sync,
                                   opts.wal.sync_bytes, opts.fsync);
    }
    hook("flush:after_wal_rotate");

    // 2. Freeze the memtable; readers keep seeing it as `imm`.
    auto frozen = std::make_shared<detail::Version>(*v);
    frozen->imm = v->mem;
    frozen->mem = std::make_shared<MemTable>();
    install(frozen);
    retire_wal();
    if (next_wal) {
      wal = std::move(next_wal);
      wal_files.push_back(new_log_number);
    }
    const std::uint64_t flushed_seq = last_seq;

    // 3. Write the segment.
    const Columns cols = frozen->imm->materialize();
    const std::uint64_t seg_no = next_file++;
    const fs::path seg_path = dir / segment_file_name(seg_no);
    const std::uint64_t bytes = Segment::write(seg_path, cols, opts.fsync);
    std::shared_ptr<const Segment> seg = Segment::open(seg_path, seg_no, false);
    hook("flush:after_segment_write");

    // 4. Commit: the manifest rename is the atomic switch.
    Manifest m = manifest;
    m.segments.push_back(seg_no);
    m.log_number = new_log_number;
    m.last_sequence = flushed_seq;
    m.next_file_number = next_file;
    write_manifest(dir, m, opts.fsync);
    manifest = std::move(m);
    hook("flush:after_manifest");

    // 5. Publish and clean up.
    auto done = std::make_shared<detail::Version>(*frozen);
    done->imm.reset();
    done->segments.push_back(std::move(seg));
    install(std::move(done));
    remove_obsolete_wals();

    ++counters.flushes;
    counters.flush_bytes_written += bytes;
    counters.flush_seconds += seconds_since(t0);
  } catch (...) {
    mark_failed();
    throw;
  }
  maybe_compact_locked();
}

void Store::Impl::compact_range_locked(std::size_t first, std::size_t last) {
  const std::shared_ptr<const detail::Version> v = current();
  if (last > v->segments.size() || first + 2 > last) return;
  const auto t0 = Clock::now();
  try {
    const std::vector<std::shared_ptr<const Segment>> inputs(
        v->segments.begin() + static_cast<std::ptrdiff_t>(first),
        v->segments.begin() + static_cast<std::ptrdiff_t>(last));
    const Columns merged = merge_segments(inputs);
    const std::uint64_t seg_no = next_file++;
    const fs::path seg_path = dir / segment_file_name(seg_no);
    const std::uint64_t bytes = Segment::write(seg_path, merged, opts.fsync);
    std::shared_ptr<const Segment> seg = Segment::open(seg_path, seg_no, false);
    hook("compact:after_segment_write");

    Manifest m = manifest;
    m.segments.erase(m.segments.begin() + static_cast<std::ptrdiff_t>(first),
                     m.segments.begin() + static_cast<std::ptrdiff_t>(last));
    m.segments.insert(m.segments.begin() + static_cast<std::ptrdiff_t>(first), seg_no);
    m.next_file_number = next_file;
    write_manifest(dir, m, opts.fsync);
    manifest = std::move(m);
    hook("compact:after_manifest");

    auto nv = std::make_shared<detail::Version>(*v);
    nv->segments.erase(nv->segments.begin() + static_cast<std::ptrdiff_t>(first),
                       nv->segments.begin() + static_cast<std::ptrdiff_t>(last));
    nv->segments.insert(nv->segments.begin() + static_cast<std::ptrdiff_t>(first), std::move(seg));
    install(std::move(nv));
    // Readers that still map the inputs keep valid mappings after unlink.
    for (const auto& in : inputs) {
      std::error_code ec;
      fs::remove(dir / segment_file_name(in->number()), ec);
    }
    ++counters.compactions;
    counters.compaction_bytes_written += bytes;
    counters.compaction_seconds += seconds_since(t0);
  } catch (...) {
    mark_failed();
    throw;
  }
}

void Store::Impl::maybe_compact_locked() {
  const unsigned g = opts.compaction_growth_factor;
  if (g == 0) return;
  while (true) {
    const std::shared_ptr<const detail::Version> v = current();
    const std::size_t n = v->segments.size();
    if (n < 2) return;
    if (v->segments[n - 2]->row_count() >= std::uint64_t{g} * v->segments[n - 1]->row_count()) return;
    compact_range_locked(n - 2, n);
  }
}

void Store::Impl::close() {
  std::lock_guard<std::mutex> g(write_mu);
  if (closed.load(std::memory_order_relaxed)) return;
  closed.store(true, std::memory_order_release);
  std::exception_ptr err;
  try {
    retire_wal();
  } catch (...) {
    err = std::current_exception();
  }
  lock = detail::DirLock{};
  if (err) std::rethrow_exception(err);
}

// ---- Store ----------------------------------------------------------------

Store::Store(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Store::Store(Store&&) noexcept = default;
Store& Store::operator=(Store&&) noexcept = default;
Store::~Store() = default;

Store Store::open(const fs::path& directory, Options options) {
  auto impl = std::make_unique<Impl>(directory, std::move(options));
  impl->recover();
  return Store(std::move(impl));
}

void Store::append(std::span<const Record> batch) {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  impl_->append(batch);
}

void Store::sync() {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  impl_->check_writable();
  try {
    if (impl_->wal) impl_->wal->sync();
  } catch (...) {
    impl_->mark_failed();
    throw;
  }
}

void Store::flush() {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  impl_->check_writable();
  impl_->flush_locked();
}

void Store::compact() {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  impl_->check_writable();
  impl_->compact_range_locked(0, impl_->current()->segments.size());
}

void Store::close() {
  if (impl_) impl_->close();
}

Snapshot Store::snapshot() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  impl_->check_open();
  std::lock_guard<std::mutex> g(impl_->slots.mine());
  return Snapshot(impl_->version, impl_->committed_seq.load(std::memory_order_acquire), impl_->opts.tuning);
}

// Point queries skip the snapshot copy: they run while holding this thread's
// reader slot, which keeps the current version alive and unchanged for the
// microsecond the lookup takes, without touching any shared cache line.
std::optional<Point> Store::as_of(SeriesId s, Timestamp t, Timestamp k) const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  impl_->check_open();
  std::lock_guard<std::mutex> g(impl_->slots.mine());
  return detail::point_as_of(*impl_->version, impl_->committed_seq.load(std::memory_order_acquire),
                             impl_->opts.tuning, s, t, k);
}

std::optional<Point> Store::latest(SeriesId s, Timestamp t) const { return as_of(s, t, kMaxTime); }
RangeResult Store::range(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
  return snapshot().range(s, t0, t1, k);
}
RangeResult Store::history(SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) const {
  return snapshot().history(s, t0, t1, k);
}
JoinResult Store::as_of_batch(SeriesId s, std::span<const Timestamp> ts,
                              std::span<const Timestamp> ks) const {
  return snapshot().as_of_batch(s, ts, ks);
}
JoinResult Store::asof_join(SeriesId s, std::span<const Timestamp> q, Timestamp lag) const {
  return snapshot().asof_join(s, q, lag);
}

Stats Store::stats() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  Stats s = impl_->counters;
  const auto v = impl_->current();
  s.last_sequence = impl_->last_seq;
  s.memtable_entries = v->mem->entry_count();
  s.memtable_bytes = v->mem->memory_usage();
  for (const auto& seg : v->segments) s.segments.push_back({seg->number(), seg->row_count(), seg->file_size()});
  s.wal_bytes_written = impl_->wal_bytes_retired + (impl_->wal ? impl_->wal->bytes_appended() : 0);
  s.wal_syncs = impl_->wal_syncs_retired + (impl_->wal ? impl_->wal->syncs() : 0);
  return s;
}

RecoveryReport Store::recovery_report() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  return impl_->recovery;
}

const fs::path& Store::directory() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  return impl_->dir;
}

fs::path Store::current_wal_path() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  return impl_->wal ? impl_->wal->path() : fs::path{};
}

std::uint64_t Store::current_wal_size() const {
  if (!impl_) throw Error(ErrorCode::kClosed, "moved-from store");
  std::lock_guard<std::mutex> g(impl_->write_mu);
  return impl_->wal ? impl_->wal->size() : 0;
}

}  // namespace pitstore
