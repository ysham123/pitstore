// Python bindings. Array arguments accept anything numpy can convert to a
// contiguous int64 / float64 / uint32 array; results are numpy arrays that
// take ownership of the C++ buffers without copying. The GIL is released
// while the store works.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pitstore/pitstore.hpp"

namespace py = pybind11;
using namespace pitstore;

namespace {

template <class T>
using InArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

template <class T>
py::array_t<T> to_numpy(std::vector<T>&& v) {
  auto owned = std::make_unique<std::vector<T>>(std::move(v));
  const auto size = static_cast<py::ssize_t>(owned->size());
  T* data = owned->data();
  py::capsule owner(owned.get(), [](void* p) { std::unique_ptr<std::vector<T>>(static_cast<std::vector<T>*>(p)); });
  owned.release();  // now owned by the capsule
  return py::array_t<T>({size}, {static_cast<py::ssize_t>(sizeof(T))}, data, owner);
}

py::array_t<bool> found_to_numpy(std::vector<std::uint8_t>&& v) {
  py::array_t<bool> out(static_cast<py::ssize_t>(v.size()));
  auto m = out.mutable_unchecked<1>();
  for (py::ssize_t i = 0; i < m.shape(0); ++i) m(i) = v[static_cast<std::size_t>(i)] != 0;
  return out;
}

py::object point_to_py(const std::optional<Point>& p) {
  if (!p) return py::none();
  return py::make_tuple(p->valid_time, p->knowledge_time, p->value);
}

py::dict range_to_py(RangeResult&& r) {
  py::dict d;
  d["valid_time"] = to_numpy(std::move(r.valid_time));
  d["knowledge_time"] = to_numpy(std::move(r.knowledge_time));
  d["value"] = to_numpy(std::move(r.value));
  return d;
}

py::dict join_to_py(JoinResult&& r) {
  py::dict d;
  d["value"] = to_numpy(std::move(r.value));
  d["valid_time"] = to_numpy(std::move(r.valid_time));
  d["knowledge_time"] = to_numpy(std::move(r.knowledge_time));
  d["found"] = found_to_numpy(std::move(r.found));
  return d;
}

std::span<const Timestamp> as_span(const InArray<std::int64_t>& a) {
  if (a.ndim() != 1) throw py::value_error("expected a one-dimensional array");
  return {a.data(), static_cast<std::size_t>(a.shape(0))};
}

SyncMode parse_sync(const std::string& s) {
  if (s == "never") return SyncMode::kNever;
  if (s == "every_batch") return SyncMode::kEveryBatch;
  if (s == "batched") return SyncMode::kBatched;
  throw py::value_error("sync must be 'never', 'every_batch' or 'batched'");
}

// Query methods shared by Store and Snapshot.
template <class Target, class Class>
void add_queries(Class& cls) {
  cls.def(
         "as_of",
         [](const Target& t, SeriesId s, Timestamp vt, Timestamp kt) {
           std::optional<Point> p;
           {
             py::gil_scoped_release nogil;
             p = t.as_of(s, vt, kt);
           }
           return point_to_py(p);
         },
         py::arg("series"), py::arg("valid_time"), py::arg("knowledge_time"),
         "Record with the greatest valid_time <= valid_time among records known by knowledge_time, "
         "as (valid_time, knowledge_time, value), or None.")
      .def(
          "latest",
          [](const Target& t, SeriesId s, Timestamp vt) {
            std::optional<Point> p;
            {
              py::gil_scoped_release nogil;
              p = t.latest(s, vt);
            }
            return point_to_py(p);
          },
          py::arg("series"), py::arg("valid_time"),
          "Fully revised value ignoring knowledge time (the look-ahead view).")
      .def(
          "range",
          [](const Target& t, SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) {
            RangeResult r;
            {
              py::gil_scoped_release nogil;
              r = t.range(s, t0, t1, k);
            }
            return range_to_py(std::move(r));
          },
          py::arg("series"), py::arg("valid_from"), py::arg("valid_to"), py::arg("knowledge_time"),
          "Newest revision known at knowledge_time for every valid time in [valid_from, valid_to].")
      .def(
          "history",
          [](const Target& t, SeriesId s, Timestamp t0, Timestamp t1, Timestamp k) {
            RangeResult r;
            {
              py::gil_scoped_release nogil;
              r = t.history(s, t0, t1, k);
            }
            return range_to_py(std::move(r));
          },
          py::arg("series"), py::arg("valid_from"), py::arg("valid_to"), py::arg("knowledge_time") = kMaxTime,
          "Every revision with valid_time in [valid_from, valid_to] known at knowledge_time.")
      .def(
          "asof_join",
          [](const Target& t, SeriesId s, const InArray<std::int64_t>& q, Timestamp lag) {
            const auto qs = as_span(q);
            JoinResult r;
            {
              py::gil_scoped_release nogil;
              r = t.asof_join(s, qs, lag);
            }
            return join_to_py(std::move(r));
          },
          py::arg("series"), py::arg("query_times"), py::arg("knowledge_lag") = 0,
          "Entry i is as_of(series, q[i], q[i] - knowledge_lag). Returns a dict of numpy arrays: "
          "value (NaN when not found), valid_time, knowledge_time, found.")
      .def(
          "as_of_batch",
          [](const Target& t, SeriesId s, const InArray<std::int64_t>& ts, const InArray<std::int64_t>& ks) {
            const auto a = as_span(ts);
            const auto b = as_span(ks);
            JoinResult r;
            {
              py::gil_scoped_release nogil;
              r = t.as_of_batch(s, a, b);
            }
            return join_to_py(std::move(r));
          },
          py::arg("series"), py::arg("valid_times"), py::arg("knowledge_times"),
          "Entry i is as_of(series, valid_times[i], knowledge_times[i]).");
}

}  // namespace

PYBIND11_MODULE(pitstore, m) {
  m.doc() = "pitstore: a bitemporal point-in-time time-series store";
  m.attr("MIN_TIME") = kMinTime;
  m.attr("MAX_TIME") = kMaxTime;
  m.attr("MAX_BATCH_RECORDS") = kMaxBatchRecords;

  py::register_exception<Error>(m, "PitstoreError", PyExc_RuntimeError);

  py::class_<Snapshot> snapshot(m, "Snapshot", "A consistent read view; see Store.snapshot().");
  add_queries<Snapshot>(snapshot);
  snapshot.def_property_readonly("sequence", &Snapshot::sequence);

  py::class_<Store> store(m, "Store");
  store.def(py::init([](const std::filesystem::path& path, bool create_if_missing, std::size_t memtable_max_records,
                        bool wal, const std::string& sync, std::uint64_t sync_bytes, bool fsync,
                        bool verify_checksums, unsigned compaction_growth_factor) {
              Options o;
              o.create_if_missing = create_if_missing;
              o.memtable_max_records = memtable_max_records;
              o.wal.enabled = wal;
              o.wal.sync = parse_sync(sync);
              o.wal.sync_bytes = sync_bytes;
              o.fsync = fsync;
              o.verify_checksums_on_open = verify_checksums;
              o.compaction_growth_factor = compaction_growth_factor;
              py::gil_scoped_release nogil;
              return std::make_unique<Store>(Store::open(path, std::move(o)));
            }),
            py::arg("path"), py::kw_only(), py::arg("create_if_missing") = true,
            py::arg("memtable_max_records") = std::size_t{1} << 20, py::arg("wal") = true,
            py::arg("sync") = "batched", py::arg("sync_bytes") = std::uint64_t{4} << 20, py::arg("fsync") = true,
            py::arg("verify_checksums") = true, py::arg("compaction_growth_factor") = 4u,
            "Open (or create) a store directory. sync is 'never', 'every_batch' or 'batched'.");

  store.def(
      "append",
      [](Store& st, const py::object& series, const InArray<std::int64_t>& vt, const InArray<std::int64_t>& kt,
         const InArray<double>& value) {
        const auto n = static_cast<std::size_t>(vt.size());
        if (vt.ndim() != 1 || kt.ndim() != 1 || value.ndim() != 1 || static_cast<std::size_t>(kt.size()) != n ||
            static_cast<std::size_t>(value.size()) != n) {
          throw py::value_error("valid_time, knowledge_time and value must be 1-d arrays of equal length");
        }
        std::vector<SeriesId> ids;
        const auto series_arr = series.cast<InArray<std::uint32_t>>();
        const bool scalar = series_arr.ndim() == 0;
        const SeriesId one = scalar ? *series_arr.data() : 0;
        if (!scalar) {
          if (series_arr.ndim() != 1 || static_cast<std::size_t>(series_arr.size()) != n) {
            throw py::value_error("series must be an int or a 1-d array matching the other arrays");
          }
          ids.assign(series_arr.data(), series_arr.data() + n);
        }
        const std::int64_t* pv = vt.data();
        const std::int64_t* pk = kt.data();
        const double* px = value.data();
        py::gil_scoped_release nogil;
        std::vector<Record> batch;
        for (std::size_t start = 0; start < n; start += kMaxBatchRecords) {
          const std::size_t end = std::min(n, start + kMaxBatchRecords);
          batch.resize(end - start);
          for (std::size_t i = start; i < end; ++i) {
            batch[i - start] = Record{scalar ? one : ids[i], pv[i], pk[i], px[i]};
          }
          st.append(batch);
        }
      },
      py::arg("series"), py::arg("valid_time"), py::arg("knowledge_time"), py::arg("value"),
      "Append records. series is one id for all rows or an array. Each chunk of up to "
      "MAX_BATCH_RECORDS rows is one atomic batch.");

  add_queries<Store>(store);
  store
      .def("snapshot", &Store::snapshot, "Consistent read view that ignores later writes.")
      .def("flush", &Store::flush, py::call_guard<py::gil_scoped_release>())
      .def("compact", &Store::compact, py::call_guard<py::gil_scoped_release>())
      .def("sync", &Store::sync, py::call_guard<py::gil_scoped_release>())
      .def("close", &Store::close, py::call_guard<py::gil_scoped_release>())
      .def("__enter__", [](Store& s) -> Store& { return s; }, py::return_value_policy::reference)
      .def("__exit__", [](Store& s, const py::args&) { s.close(); })
      .def("stats",
           [](const Store& s) {
             const Stats st = s.stats();
             py::dict d;
             d["last_sequence"] = st.last_sequence;
             d["memtable_entries"] = st.memtable_entries;
             d["memtable_bytes"] = st.memtable_bytes;
             py::list segs;
             for (const auto& seg : st.segments) {
               segs.append(py::dict(py::arg("number") = seg.number, py::arg("rows") = seg.rows,
                                    py::arg("file_bytes") = seg.file_bytes));
             }
             d["segments"] = segs;
             d["rows_appended"] = st.rows_appended;
             d["wal_bytes_written"] = st.wal_bytes_written;
             d["wal_syncs"] = st.wal_syncs;
             d["flushes"] = st.flushes;
             d["compactions"] = st.compactions;
             d["flush_bytes_written"] = st.flush_bytes_written;
             d["compaction_bytes_written"] = st.compaction_bytes_written;
             return d;
           })
      .def("recovery_report", [](const Store& s) {
        const RecoveryReport r = s.recovery_report();
        py::dict d;
        d["segments_opened"] = r.segments_opened;
        d["wal_files_replayed"] = r.wal_files_replayed;
        d["batches_replayed"] = r.batches_replayed;
        d["records_replayed"] = r.records_replayed;
        d["wal_tail_discarded"] = r.wal_tail_discarded;
        d["stop_reason"] = r.stop_reason;
        d["discarded_bytes"] = r.discarded_bytes;
        d["seconds"] = r.seconds;
        return d;
      });
}
