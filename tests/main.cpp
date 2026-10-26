#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <random>
#include <string_view>

#include "harness.hpp"

namespace pt {

std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

std::atomic<std::uint64_t>& check_counter() {
  static std::atomic<std::uint64_t> n{0};
  return n;
}

void fail(const char* file, int line, const std::string& message) {
  std::ostringstream os;
  os << file << ":" << line << ": " << message;
  throw Failure{os.str()};
}

TempDir::TempDir() {
  static std::atomic<int> counter{0};
  std::random_device rd;
  const auto base = std::filesystem::temp_directory_path();
  for (int attempt = 0; attempt < 100; ++attempt) {
    std::ostringstream name;
    name << "pitstore-test-" << ::getpid() << "-" << counter.fetch_add(1) << "-" << rd();
    std::filesystem::path p = base / name.str();
    if (std::filesystem::create_directory(p)) {
      path_ = p;
      return;
    }
  }
  throw std::runtime_error("could not create a temporary directory");
}

TempDir::~TempDir() {
  std::error_code ec;
  std::filesystem::remove_all(path_, ec);
}

std::uint64_t base_seed() {
  if (const char* s = std::getenv("PITSTORE_TEST_SEED")) return std::strtoull(s, nullptr, 10);
  return 20260101;
}

}  // namespace pt

int main(int argc, char** argv) {
  std::vector<std::string_view> filters;
  bool list = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view a = argv[i];
    if (a == "--list") {
      list = true;
    } else {
      filters.push_back(a);
    }
  }
  const auto selected = [&](const std::string& name) {
    if (filters.empty()) return true;
    for (const auto f : filters) {
      if (name.starts_with(f)) return true;
    }
    return false;
  };

  int passed = 0;
  int failed = 0;
  const auto t_start = std::chrono::steady_clock::now();
  for (const pt::TestCase& tc : pt::registry()) {
    if (!selected(tc.name)) continue;
    if (list) {
      std::cout << tc.name << "\n";
      continue;
    }
    const std::uint64_t checks_before = pt::check_counter().load();
    const auto t0 = std::chrono::steady_clock::now();
    std::string error;
    try {
      tc.fn();
    } catch (const pt::Failure& f) {
      error = f.message;
    } catch (const std::exception& e) {
      error = std::string("unexpected exception: ") + e.what();
    } catch (...) {
      error = "unexpected non-standard exception";
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const std::uint64_t checks = pt::check_counter().load() - checks_before;
    if (error.empty()) {
      ++passed;
      std::cout << "[  OK  ] " << tc.name << " (" << checks << " checks, " << ms << " ms)\n";
    } else {
      ++failed;
      std::cout << "[ FAIL ] " << tc.name << "\n         " << error << "\n";
    }
  }
  if (list) return 0;
  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  std::cout << "\n" << passed << " passed, " << failed << " failed, " << pt::check_counter().load()
            << " checks, " << total_s << " s\n";
  if (passed + failed == 0) {
    std::cout << "no tests matched the filter\n";
    return 1;
  }
  return failed == 0 ? 0 : 1;
}
