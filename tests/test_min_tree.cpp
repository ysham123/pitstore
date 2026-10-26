#include <algorithm>
#include <random>

#include "harness.hpp"
#include "run_view.hpp"

namespace {

using namespace pitstore;

std::optional<std::size_t> brute_rightmost(const std::vector<Timestamp>& a, std::size_t lo, std::size_t hi,
                                           Timestamp k) {
  for (std::size_t i = hi; i > lo; --i) {
    if (a[i - 1] <= k) return i - 1;
  }
  return std::nullopt;
}

}  // namespace

TEST_CASE(min_tree_matches_brute_force) {
  std::mt19937_64 rng(pt::base_seed());
  for (const std::size_t n : {0u, 1u, 2u, 15u, 16u, 17u, 255u, 256u, 257u, 4095u, 4096u, 4097u, 10000u}) {
    std::vector<Timestamp> a(n);
    for (auto& x : a) x = static_cast<Timestamp>(rng() % 1000) - 500;
    const std::vector<Timestamp> upper = MinTreeView::build_upper(a);
    CHECK_EQ(upper.size(), MinTreeView::upper_size(n));
    const MinTreeView tree(a, upper);
    for (int q = 0; q < 3000; ++q) {
      const std::size_t lo = n == 0 ? 0 : rng() % (n + 1);
      const std::size_t hi = n == 0 ? 0 : lo + rng() % (n - lo + 1);
      const Timestamp k = static_cast<Timestamp>(rng() % 1100) - 550;
      CHECK(tree.rightmost_leq(lo, hi, k) == brute_rightmost(a, lo, hi, k));
    }
  }
}

TEST_CASE(min_tree_extreme_values) {
  std::vector<Timestamp> a = {kMaxTime, kMinTime, kMaxTime, 0, kMaxTime};
  for (int i = 0; i < 100; ++i) a.push_back(i % 3 == 0 ? kMinTime : kMaxTime);
  const std::vector<Timestamp> upper = MinTreeView::build_upper(a);
  const MinTreeView tree(a, upper);
  for (std::size_t lo = 0; lo <= a.size(); ++lo) {
    for (std::size_t hi = lo; hi <= a.size(); hi += 3) {
      for (const Timestamp k : {kMinTime, Timestamp{-1}, Timestamp{0}, kMaxTime - 1, kMaxTime}) {
        CHECK(tree.rightmost_leq(lo, hi, k) == brute_rightmost(a, lo, hi, k));
      }
    }
  }
}

// Fence-assisted and plain searches must agree with std::lower_bound and
// std::upper_bound for runs at every alignment relative to the fence stride.
TEST_CASE(min_tree_fence_search_matches_std) {
  std::mt19937_64 rng(pt::base_seed() + 1);
  for (int trial = 0; trial < 300; ++trial) {
    // Several sorted runs back to back, like the series of one segment.
    std::vector<Timestamp> vt;
    std::vector<std::pair<std::size_t, std::size_t>> runs;
    const int nruns = 1 + static_cast<int>(rng() % 6);
    for (int r = 0; r < nruns; ++r) {
      const std::size_t len = 1 + rng() % 400;
      std::vector<Timestamp> run(len);
      for (auto& x : run) x = static_cast<Timestamp>(rng() % 200);
      std::sort(run.begin(), run.end());
      runs.emplace_back(vt.size(), vt.size() + len);
      vt.insert(vt.end(), run.begin(), run.end());
    }
    const std::vector<Timestamp> fence = build_fence(vt);
    for (const auto& [b, e] : runs) {
      RunView with_fence;
      with_fence.vt = vt.data();
      with_fence.begin = b;
      with_fence.end = e;
      with_fence.fence = fence.data();
      with_fence.fence_size = fence.size();
      RunView plain = with_fence;
      plain.fence = nullptr;
      for (Timestamp t = -2; t <= 202; ++t) {
        const auto lb = static_cast<std::size_t>(std::lower_bound(vt.begin() + b, vt.begin() + e, t) - vt.begin());
        const auto ub = static_cast<std::size_t>(std::upper_bound(vt.begin() + b, vt.begin() + e, t) - vt.begin());
        CHECK_EQ(with_fence.lower_bound(t), lb);
        CHECK_EQ(with_fence.upper_bound(t), ub);
        CHECK_EQ(plain.lower_bound(t), lb);
        CHECK_EQ(plain.upper_bound(t), ub);
        const std::size_t hint = b + (ub > b ? rng() % (ub - b + 1) : 0);
        CHECK_EQ(with_fence.upper_bound_from(hint, t), ub);
      }
    }
  }
}
