// pitstore benchmark: ingest throughput, point query latency, batch join
// throughput, compaction and recovery. Every number it prints is measured in
// this process; machine and build information is printed first.
//
// Usage: pitstore_bench [--dir PATH] [--json PATH] [--quick]
//   --dir   where benchmark stores are created (default: ./bench-data next to
//           the binary). Use a real disk, not tmpfs, for meaningful fsync numbers.
//   --json  also write the results as JSON
//   --quick smaller data set for a smoke run (numbers not comparable)

#include <sys/statfs.h>
#include <sys/utsname.h>

#include <algorithm>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "build_info.hpp"
#include "pitstore/pitstore.hpp"

namespace {

using namespace pitstore;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr Timestamp kSecond = 1'000'000'000;
constexpr Timestamp kHour = 3600 * kSecond;
constexpr Timestamp kDay = 24 * kHour;
constexpr Timestamp kBase = 1'600'000'000 * kSecond;
constexpr std::uint64_t kSeed = 42;

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

// ---- tiny ordered JSON writer ----------------------------------------------
class Json {
 public:
  void open(const std::string& key) {
    comma();
    if (!key.empty()) out_ << '"' << key << "\":";
    out_ << '{';
    first_ = true;
  }
  void close() {
    out_ << '}';
    first_ = false;
  }
  void num(const std::string& key, double v) {
    comma();
    out_ << '"' << key << "\":";
    if (std::isfinite(v)) {
      out_ << std::setprecision(12) << v;
    } else {
      out_ << "null";
    }
  }
  void str(const std::string& key, const std::string& v) {
    comma();
    out_ << '"' << key << "\":\"";
    for (char c : v) {
      if (c == '"' || c == '\\') out_ << '\\';
      out_ << c;
    }
    out_ << '"';
  }
  std::string text() const { return out_.str(); }

 private:
  void comma() {
    if (!first_) out_ << ',';
    first_ = false;
  }
  std::ostringstream out_;
  bool first_ = true;
};

Json g_json;

// ---- machine information ----------------------------------------------------
std::string read_first(const std::string& path, const std::string& key) {
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind(key, 0) == 0) {
      const auto colon = line.find(':');
      if (colon != std::string::npos) {
        std::string v = line.substr(colon + 1);
        v.erase(0, v.find_first_not_of(" \t"));
        return v;
      }
    }
  }
  return "unknown";
}

int count_processors() {
  std::ifstream f("/proc/cpuinfo");
  std::string line;
  int n = 0;
  while (std::getline(f, line)) {
    if (line.rfind("processor", 0) == 0) ++n;
  }
  return n;
}

std::string filesystem_type(const fs::path& p) {
  struct statfs s {};
  if (::statfs(p.c_str(), &s) != 0) return "unknown";
  switch (static_cast<unsigned long>(s.f_type)) {
    case 0xEF53: return "ext4";
    case 0x01021994: return "tmpfs";
    case 0x58465342: return "xfs";
    case 0x9123683E: return "btrfs";
    case 0x794C7630: return "overlayfs";
    default: {
      std::ostringstream os;
      os << "0x" << std::hex << s.f_type;
      return os.str();
    }
  }
}

void print_machine(const fs::path& dir) {
  utsname u{};
  ::uname(&u);
  const std::string cpu = read_first("/proc/cpuinfo", "model name");
  const int cores = count_processors();
  const std::string mem = read_first("/proc/meminfo", "MemTotal");
  std::cout << "== machine ==\n"
            << "cpu:        " << cpu << "\n"
            << "logical cpus (/proc/cpuinfo): " << cores << "\n"
            << "memory:     " << mem << "\n"
            << "kernel:     " << u.sysname << " " << u.release << "\n"
            << "compiler:   " << PITSTORE_COMPILER << "\n"
            << "build type: " << PITSTORE_BUILD_TYPE << "\n"
            << "cxx flags:  " << PITSTORE_CXX_FLAGS << "\n"
            << "crc32c:     " << (crc32c::hardware_available() ? "sse4.2 instruction" : "portable tables") << "\n"
            << "data dir:   " << dir.string() << " (" << filesystem_type(dir) << ")\n\n";
  g_json.open("machine");
  g_json.str("cpu", cpu);
  g_json.num("logical_cpus", cores);
  g_json.str("memory", mem);
  g_json.str("kernel", std::string(u.sysname) + " " + u.release);
  g_json.str("compiler", PITSTORE_COMPILER);
  g_json.str("build_type", PITSTORE_BUILD_TYPE);
  g_json.str("cxx_flags", PITSTORE_CXX_FLAGS);
  g_json.str("crc32c", crc32c::hardware_available() ? "sse4.2" : "portable");
  g_json.str("filesystem", filesystem_type(dir));
  g_json.close();
}

// ---- data set ----------------------------------------------------------------
struct DataSet {
  std::uint32_t series = 0;
  std::uint32_t valid_times = 0;
  std::vector<Record> records;  // in knowledge-time (arrival) order
  Timestamp vt_min = 0;
  Timestamp vt_max = 0;
};

// series x valid_times daily observations. Each has 1 to 4 releases: the first
// one day (plus up to 6 hours) after the valid time, each revision 1 to 30
// days after the previous release. Records are appended in arrival order,
// which interleaves first releases with revisions of older valid times.
DataSet make_dataset(std::uint32_t series, std::uint32_t valid_times) {
  DataSet d;
  d.series = series;
  d.valid_times = valid_times;
  std::mt19937_64 rng(kSeed);
  d.records.reserve(static_cast<std::size_t>(series) * valid_times * 5 / 2 + 1024);
  for (std::uint32_t s = 0; s < series; ++s) {
    double level = 100.0;
    for (std::uint32_t day = 0; day < valid_times; ++day) {
      const Timestamp vt = kBase + static_cast<Timestamp>(day) * kDay;
      level += std::normal_distribution<double>(0.0, 1.0)(rng);
      Timestamp kt = vt + kDay + static_cast<Timestamp>(rng() % static_cast<std::uint64_t>(6 * kHour));
      const int releases = 1 + static_cast<int>(rng() % 4);
      for (int r = 0; r < releases; ++r) {
        if (r > 0) kt += (1 + static_cast<Timestamp>(rng() % 30)) * kDay;
        d.records.push_back(Record{s, vt, kt, level + 0.01 * r});
      }
    }
  }
  std::stable_sort(d.records.begin(), d.records.end(),
                   [](const Record& a, const Record& b) { return a.knowledge_time < b.knowledge_time; });
  d.vt_min = kBase;
  d.vt_max = kBase + static_cast<Timestamp>(valid_times - 1) * kDay;
  return d;
}

// ---- helpers -----------------------------------------------------------------
struct Percentiles {
  double p50, p99, p999, mean, max;
};

Percentiles percentiles(std::vector<std::uint32_t>& ns) {
  std::sort(ns.begin(), ns.end());
  const auto at = [&](double q) {
    const auto i = static_cast<std::size_t>(q * static_cast<double>(ns.size() - 1));
    return static_cast<double>(ns[i]);
  };
  const double sum = std::accumulate(ns.begin(), ns.end(), 0.0);
  return {at(0.50), at(0.99), at(0.999), sum / static_cast<double>(ns.size()), static_cast<double>(ns.back())};
}

double timer_overhead_ns() {
  std::vector<std::uint32_t> v(200000);
  for (auto& x : v) {
    const auto t0 = Clock::now();
    const auto t1 = Clock::now();
    x = static_cast<std::uint32_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  }
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// Times a fixed, cache-resident computation of roughly point-query length
// 1M times. Its tail shows how much latency the machine itself adds
// (interrupts, preemption, hypervisor) independent of pitstore.
Percentiles noise_floor() {
  std::vector<std::uint32_t> v(1000000);
  std::uint64_t x = 1;
  for (auto& ns : v) {
    const auto t0 = Clock::now();
    for (int i = 0; i < 400; ++i) x = x * 6364136223846793005ull + 1442695040888963407ull;
    const auto t1 = Clock::now();
    ns = static_cast<std::uint32_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
  }
  if (x == 42) std::puts("");
  return percentiles(v);
}

void reset_dir(const fs::path& p) {
  fs::remove_all(p);
  fs::create_directories(p.parent_path());
}

std::string human(double v) {
  char buf[64];
  if (v >= 1e9) {
    std::snprintf(buf, sizeof buf, "%.2fG", v / 1e9);
  } else if (v >= 1e6) {
    std::snprintf(buf, sizeof buf, "%.2fM", v / 1e6);
  } else if (v >= 1e3) {
    std::snprintf(buf, sizeof buf, "%.1fk", v / 1e3);
  } else {
    std::snprintf(buf, sizeof buf, "%.1f", v);
  }
  return buf;
}

// ---- ingest --------------------------------------------------------------------
struct IngestConfig {
  std::string name;
  bool wal;
  SyncMode sync;
  std::size_t batch;
  std::size_t max_records;  // 0 = all
};

void bench_ingest(const DataSet& d, const fs::path& root, const IngestConfig& cfg, bool keep, fs::path* kept) {
  const fs::path dir = root / ("ingest-" + cfg.name);
  reset_dir(dir);
  Options o;
  o.wal.enabled = cfg.wal;
  o.wal.sync = cfg.sync;
  const std::size_t n = cfg.max_records == 0 ? d.records.size() : std::min(cfg.max_records, d.records.size());
  Store store = Store::open(dir, o);
  const auto t0 = Clock::now();
  for (std::size_t i = 0; i < n; i += cfg.batch) {
    const std::size_t len = std::min(cfg.batch, n - i);
    store.append(std::span<const Record>(d.records.data() + i, len));
  }
  store.sync();
  const double secs = seconds_since(t0);
  const Stats st = store.stats();
  const double raw_bytes = static_cast<double>(n) * 28.0;
  const double wa = static_cast<double>(st.flush_bytes_written + st.compaction_bytes_written) / raw_bytes;
  std::printf("%-28s rows=%zu batch=%zu  %8.3f s  %s rows/s  wal=%.0f MB syncs=%llu  flushes=%llu (%.2f s) "
              "compactions=%llu (%.2f s) segments=%zu  segment bytes/raw bytes=%.2f\n",
              cfg.name.c_str(), n, cfg.batch, secs, human(static_cast<double>(n) / secs).c_str(),
              static_cast<double>(st.wal_bytes_written) / 1e6, static_cast<unsigned long long>(st.wal_syncs),
              static_cast<unsigned long long>(st.flushes), st.flush_seconds,
              static_cast<unsigned long long>(st.compactions), st.compaction_seconds, st.segments.size(), wa);
  g_json.open(cfg.name);
  g_json.num("rows", static_cast<double>(n));
  g_json.num("batch", static_cast<double>(cfg.batch));
  g_json.num("seconds", secs);
  g_json.num("rows_per_second", static_cast<double>(n) / secs);
  g_json.num("wal_bytes", static_cast<double>(st.wal_bytes_written));
  g_json.num("wal_syncs", static_cast<double>(st.wal_syncs));
  g_json.num("flushes", static_cast<double>(st.flushes));
  g_json.num("flush_seconds", st.flush_seconds);
  g_json.num("compactions", static_cast<double>(st.compactions));
  g_json.num("compaction_seconds", st.compaction_seconds);
  g_json.num("segments", static_cast<double>(st.segments.size()));
  g_json.num("segment_bytes_per_raw_byte", wa);
  g_json.close();
  store.close();
  if (keep) {
    *kept = dir;
  } else {
    fs::remove_all(dir);
  }
}

// ---- point queries ---------------------------------------------------------------
struct Query {
  SeriesId s;
  Timestamp t;
  Timestamp k;
};

enum class KDist { kBacktest, kMixed, kDeep };

const char* kdist_name(KDist k) {
  switch (k) {
    case KDist::kBacktest: return "K=T";
    case KDist::kMixed: return "K=T+U(-10d,90d)";
    case KDist::kDeep: return "K=T-365d";
  }
  return "?";
}

std::vector<Query> make_queries(const DataSet& d, std::size_t n, KDist dist, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<Query> q(n);
  const auto span = static_cast<std::uint64_t>(d.vt_max - d.vt_min + kDay);
  for (auto& x : q) {
    x.s = static_cast<SeriesId>(rng() % d.series);
    x.t = d.vt_min + static_cast<Timestamp>(rng() % span);
    switch (dist) {
      case KDist::kBacktest: x.k = x.t; break;
      case KDist::kMixed: x.k = x.t - 10 * kDay + static_cast<Timestamp>(rng() % static_cast<std::uint64_t>(100 * kDay)); break;
      case KDist::kDeep: x.k = x.t - 365 * kDay; break;
    }
  }
  return q;
}

Percentiles measure_point(const Store& store, const std::vector<Query>& qs, const std::vector<Query>& warm,
                          double* found_frac) {
  // A full warm-up pass with different queries of the same distribution
  // faults the mapped pages in and warms the caches.
  double sink = 0;
  for (const Query& q : warm) {
    if (const auto p = store.as_of(q.s, q.t, q.k)) sink += p->value;
  }
  std::vector<std::uint32_t> lat(qs.size());
  std::size_t found = 0;
  for (std::size_t i = 0; i < qs.size(); ++i) {
    const auto t0 = Clock::now();
    const auto p = store.as_of(qs[i].s, qs[i].t, qs[i].k);
    const auto t1 = Clock::now();
    lat[i] = static_cast<std::uint32_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
    if (p) {
      ++found;
      sink += p->value;
    }
  }
  if (sink == 42.4242) std::puts("");  // keep results observable
  *found_frac = static_cast<double>(found) / static_cast<double>(qs.size());
  return percentiles(lat);
}

void report_latency(const std::string& label, const std::string& key, const Percentiles& p, double found) {
  std::printf("  %-58s p50=%6.0f ns  p99=%7.0f ns  p99.9=%7.0f ns  mean=%6.0f ns  max=%8.0f ns  found=%.3f\n",
              label.c_str(), p.p50, p.p99, p.p999, p.mean, p.max, found);
  g_json.open(key);
  g_json.num("p50_ns", p.p50);
  g_json.num("p99_ns", p.p99);
  g_json.num("p999_ns", p.p999);
  g_json.num("mean_ns", p.mean);
  g_json.num("max_ns", p.max);
  g_json.num("found_fraction", found);
  g_json.close();
}

void bench_point_queries(const DataSet& d, const fs::path& dir, const std::string& state, std::size_t nq,
                         bool ablations) {
  for (const KDist dist : {KDist::kBacktest, KDist::kMixed, KDist::kDeep}) {
    const auto qs = make_queries(d, nq, dist, kSeed + static_cast<std::uint64_t>(dist));
    const auto warm = make_queries(d, nq, dist, kSeed + 100 + static_cast<std::uint64_t>(dist));
    std::vector<std::pair<std::string, QueryTuning>> tunings = {{"default", {true, true}}};
    if (ablations) {
      tunings.push_back({"no-fence", {false, true}});
      tunings.push_back({"no-min-tree", {true, false}});
      tunings.push_back({"no-fence,no-min-tree", {false, false}});
    }
    for (const auto& [tname, tuning] : tunings) {
      Options o;
      o.tuning = tuning;
      o.verify_checksums_on_open = false;
      Store store = Store::open(dir, o);
      double found = 0;
      const Percentiles p = measure_point(store, qs, warm, &found);
      const std::string label = state + ", " + kdist_name(dist) + ", " + tname;
      report_latency(label, state + "|" + kdist_name(dist) + "|" + tname, p, found);
    }
  }
}

void bench_threads(const DataSet& d, const fs::path& dir, std::size_t per_thread) {
  Options o;
  o.verify_checksums_on_open = false;
  Store store = Store::open(dir, o);
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  for (const bool shared_snapshot : {false, true}) {
    for (unsigned threads = 1; threads <= hw; threads *= 2) {
      std::vector<std::vector<Query>> qs(threads);
      for (unsigned t = 0; t < threads; ++t) qs[t] = make_queries(d, per_thread, KDist::kMixed, 1000 + t);
      const Snapshot snap = store.snapshot();
      std::atomic<double> sink{0};
      std::barrier start(static_cast<std::ptrdiff_t>(threads) + 1);
      std::vector<std::thread> pool;
      for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
          start.arrive_and_wait();
          double local = 0;
          for (const Query& q : qs[t]) {
            const auto p = shared_snapshot ? snap.as_of(q.s, q.t, q.k) : store.as_of(q.s, q.t, q.k);
            if (p) local += p->value;
          }
          sink.fetch_add(local);
        });
      }
      const auto t0 = Clock::now();
      start.arrive_and_wait();
      for (auto& th : pool) th.join();
      const double secs = seconds_since(t0);
      const double qps = static_cast<double>(per_thread * threads) / secs;
      std::printf("  threads=%u %-28s %s queries/s\n", threads,
                  shared_snapshot ? "(one shared Snapshot)" : "(Store::as_of, reader slot per query)",
                  human(qps).c_str());
      g_json.num(std::string(shared_snapshot ? "shared_snapshot" : "store_as_of") + "_threads_" +
                     std::to_string(threads) + "_qps",
                 qps);
    }
  }
}

void bench_asof_join(const DataSet& d, const fs::path& dir, std::uint32_t series, std::size_t per_series) {
  Options o;
  o.verify_checksums_on_open = false;
  Store store = Store::open(dir, o);
  std::mt19937_64 rng(kSeed + 7);
  std::vector<std::vector<Timestamp>> sorted(series), shuffled(series);
  const auto span = static_cast<std::uint64_t>(d.vt_max - d.vt_min + kDay);
  for (std::uint32_t s = 0; s < series; ++s) {
    sorted[s].resize(per_series);
    for (auto& q : sorted[s]) q = d.vt_min + static_cast<Timestamp>(rng() % span);
    std::sort(sorted[s].begin(), sorted[s].end());
    shuffled[s] = sorted[s];
    std::shuffle(shuffled[s].begin(), shuffled[s].end(), rng);
  }
  const double total = static_cast<double>(series) * static_cast<double>(per_series);
  const auto run = [&](const std::vector<std::vector<Timestamp>>& qs, const char* name) {
    double sink = 0;
    for (std::uint32_t s = 0; s < std::min<std::uint32_t>(series, 50); ++s) sink += store.asof_join(s, qs[s], 0).value[0];
    const auto t0 = Clock::now();
    for (std::uint32_t s = 0; s < series; ++s) {
      const JoinResult r = store.asof_join(s, qs[s], 0);
      sink += r.found[per_series / 2];
    }
    const double secs = seconds_since(t0);
    std::printf("  asof_join %-36s %zu queries per call, %.0f queries in %.3f s: %s queries/s\n", name, per_series,
                total, secs, human(total / secs).c_str());
    g_json.num(std::string("asof_join_") + name + "_qps", total / secs);
    return sink;
  };
  double sink = run(sorted, "sorted");
  sink += run(shuffled, "unsorted");
  // The same queries as individual point lookups on one snapshot.
  const Snapshot snap = store.snapshot();
  const auto t0 = Clock::now();
  for (std::uint32_t s = 0; s < series; ++s) {
    for (const Timestamp q : sorted[s]) {
      if (const auto p = snap.as_of(s, q, q)) sink += p->value;
    }
  }
  const double secs = seconds_since(t0);
  std::printf("  as_of loop (same queries, one snapshot)    %.0f queries in %.3f s: %s queries/s\n", total, secs,
              human(total / secs).c_str());
  g_json.num("as_of_loop_qps", total / secs);
  if (sink == 42.4242) std::puts("");
}

void bench_recovery(const DataSet& d, const fs::path& root, std::size_t n) {
  n = std::min(n, d.records.size());
  const fs::path dir = root / ("recovery-" + std::to_string(n));
  reset_dir(dir);
  Options o;
  o.memtable_max_records = n + 1;  // everything stays in the log
  {
    Store store = Store::open(dir, o);
    for (std::size_t i = 0; i < n; i += 10000) {
      store.append(std::span<const Record>(d.records.data() + i, std::min<std::size_t>(10000, n - i)));
    }
    store.close();
  }
  std::uint64_t wal_bytes = 0;
  for (const auto& e : fs::directory_iterator(dir)) {
    if (e.path().extension() == ".log") wal_bytes += e.file_size();
  }
  const auto t0 = Clock::now();
  Store store = Store::open(dir, o);
  const double secs = seconds_since(t0);
  const RecoveryReport r = store.recovery_report();
  std::printf("  recover WAL of %zu records (%.1f MB, %llu batches): open took %.3f s, %s records/s, clean=%s\n", n,
              static_cast<double>(wal_bytes) / 1e6, static_cast<unsigned long long>(r.batches_replayed), secs,
              human(static_cast<double>(n) / secs).c_str(), r.wal_tail_discarded ? "no" : "yes");
  g_json.open("recovery_" + std::to_string(n));
  g_json.num("records", static_cast<double>(n));
  g_json.num("wal_bytes", static_cast<double>(wal_bytes));
  g_json.num("open_seconds", secs);
  g_json.num("records_per_second", static_cast<double>(n) / secs);
  g_json.close();
  store.close();
  fs::remove_all(dir);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path root = fs::absolute(fs::path(argv[0])).parent_path() / "bench-data";
  std::string json_path;
  bool quick = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--dir" && i + 1 < argc) {
      root = argv[++i];
    } else if (a == "--json" && i + 1 < argc) {
      json_path = argv[++i];
    } else if (a == "--quick") {
      quick = true;
    } else {
      std::cerr << "usage: pitstore_bench [--dir PATH] [--json PATH] [--quick]\n";
      return 2;
    }
  }
  fs::create_directories(root);
  g_json.open("");
  print_machine(root);
  std::printf("timer overhead (median of two steady_clock::now() calls): %.0f ns, included in latencies\n\n",
              timer_overhead_ns());
  g_json.num("timer_overhead_ns", timer_overhead_ns());
  {
    const Percentiles nf = noise_floor();
    std::printf("machine noise floor (fixed in-cache loop, 1M timings): p50=%.0f ns p99=%.0f ns p99.9=%.0f ns "
                "max=%.0f ns\n\n", nf.p50, nf.p99, nf.p999, nf.max);
    g_json.open("noise_floor");
    g_json.num("p50_ns", nf.p50);
    g_json.num("p99_ns", nf.p99);
    g_json.num("p999_ns", nf.p999);
    g_json.num("max_ns", nf.max);
    g_json.close();
  }

  const std::uint32_t series = quick ? 200 : 2000;
  const std::uint32_t valid_times = quick ? 500 : 2100;
  const auto tg = Clock::now();
  const DataSet d = make_dataset(series, valid_times);
  std::printf("== data set ==\n%u series x %u daily valid times, 1 to 4 releases each: %zu records (%.1f MB raw at "
              "28 B/record), appended in knowledge-time order; generated in %.1f s\n\n",
              series, valid_times, d.records.size(), static_cast<double>(d.records.size()) * 28 / 1e6,
              seconds_since(tg));
  g_json.open("dataset");
  g_json.num("series", series);
  g_json.num("valid_times", valid_times);
  g_json.num("records", static_cast<double>(d.records.size()));
  g_json.close();

  std::printf("== ingest (end to end: WAL, memtable, flushes every %zu records, automatic compaction) ==\n",
              Options{}.memtable_max_records);
  g_json.open("ingest");
  fs::path query_dir;
  const std::size_t small = quick ? 20000 : 200000;
  const std::vector<IngestConfig> configs = {
      {"wal-off", false, SyncMode::kNever, 10000, 0},
      {"wal-on-no-fsync", true, SyncMode::kNever, 10000, 0},
      {"wal-on-fsync-every-4MiB", true, SyncMode::kBatched, 10000, 0},
      {"wal-on-fsync-every-batch", true, SyncMode::kEveryBatch, 10000, 0},
      {"wal-on-fsync-every-batch-b100", true, SyncMode::kEveryBatch, 100, small},
  };
  for (const auto& cfg : configs) bench_ingest(d, root, cfg, cfg.name == "wal-on-fsync-every-4MiB", &query_dir);
  g_json.close();

  std::printf("\n== store open ==\n");
  {
    Store tmp = Store::open(query_dir);
    tmp.flush();  // move the memtable residue into a segment so queries read segments only
    tmp.close();
  }
  g_json.open("open");
  for (const bool verify : {true, false}) {
    Options o;
    o.verify_checksums_on_open = verify;
    const auto t0 = Clock::now();
    Store s = Store::open(query_dir, o);
    const double secs = seconds_since(t0);
    std::printf("  open %zu-segment store, column checksums %s: %.3f s\n", s.stats().segments.size(),
                verify ? "verified" : "skipped", secs);
    g_json.num(verify ? "verified_seconds" : "unverified_seconds", secs);
  }
  g_json.close();

  const std::size_t nq = quick ? 100000 : 1000000;
  std::size_t segs = 0;
  {
    Store s = Store::open(query_dir);
    segs = s.stats().segments.size();
  }
  std::printf("\n== point as_of latency (Store::as_of), %zu queries per row after a warm-up pass of %zu other "
              "queries, single thread ==\n", nq, nq);
  g_json.open("point_latency");
  bench_point_queries(d, query_dir, std::to_string(segs) + " segments", nq, false);

  double compact_secs = 0;
  std::uint64_t rows = 0;
  {
    Store s = Store::open(query_dir);
    for (const auto& seg : s.stats().segments) rows += seg.rows;
    const auto t0 = Clock::now();
    s.compact();
    compact_secs = seconds_since(t0);
  }
  bench_point_queries(d, query_dir, "1 segment", nq, true);
  g_json.close();
  std::printf("\n== compaction ==\n  full compaction of %zu segments, %llu rows: %.3f s, %s rows/s\n", segs,
              static_cast<unsigned long long>(rows), compact_secs,
              human(static_cast<double>(rows) / compact_secs).c_str());
  g_json.open("compaction");
  g_json.num("segments_in", static_cast<double>(segs));
  g_json.num("rows", static_cast<double>(rows));
  g_json.num("seconds", compact_secs);
  g_json.close();

  std::printf("\n== concurrent point queries (1 segment, K=T+U(-10d,90d)) ==\n");
  g_json.open("threads");
  bench_threads(d, query_dir, quick ? 100000 : 1000000);
  g_json.close();

  std::printf("\n== batch asof_join (1 segment, lag 0) ==\n");
  g_json.open("asof_join");
  bench_asof_join(d, query_dir, quick ? 100 : 1000, 10000);
  g_json.close();

  std::printf("\n== recovery (WAL replay into the memtable on open; files just written, so in page cache) ==\n");
  g_json.open("recovery");
  for (const std::size_t n : quick ? std::vector<std::size_t>{100000} : std::vector<std::size_t>{1000000, 4000000, 10000000}) {
    bench_recovery(d, root, n);
  }
  g_json.close();
  g_json.close();

  fs::remove_all(query_dir);
  if (!json_path.empty()) {
    std::ofstream f(json_path);
    f << g_json.text() << "\n";
  }
  return 0;
}
