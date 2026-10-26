#pragma once

// Minimal test harness: self-registering test cases, CHECK macros that count
// every assertion, and a temporary-directory helper.

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "pitstore/error.hpp"

namespace pt {

using TestFn = void (*)();

struct TestCase {
  std::string name;
  TestFn fn;
};

std::vector<TestCase>& registry();

struct Registrar {
  Registrar(const char* name, TestFn fn) { registry().push_back(TestCase{name, fn}); }
};

// Thrown by a failed CHECK on the test's own thread.
struct Failure {
  std::string message;
};

std::atomic<std::uint64_t>& check_counter();
[[noreturn]] void fail(const char* file, int line, const std::string& message);

// Unique, empty directory removed (recursively) on destruction.
class TempDir {
 public:
  TempDir();
  ~TempDir();
  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

// Deterministic per-test seed; PITSTORE_TEST_SEED overrides the base.
std::uint64_t base_seed();

}  // namespace pt

#define PT_CONCAT_INNER(a, b) a##b
#define PT_CONCAT(a, b) PT_CONCAT_INNER(a, b)

#define TEST_CASE(name)                                                     \
  static void name();                                                       \
  static const ::pt::Registrar PT_CONCAT(name, _registrar){#name, &name};   \
  static void name()

#define CHECK(cond)                                                         \
  do {                                                                      \
    ::pt::check_counter().fetch_add(1, std::memory_order_relaxed);          \
    if (!(cond)) ::pt::fail(__FILE__, __LINE__, "CHECK(" #cond ")");        \
  } while (0)

#define CHECK_EQ(a, b)                                                      \
  do {                                                                      \
    ::pt::check_counter().fetch_add(1, std::memory_order_relaxed);          \
    const auto& pt_lhs_ = (a);                                              \
    const auto& pt_rhs_ = (b);                                              \
    if (!(pt_lhs_ == pt_rhs_)) {                                            \
      std::ostringstream pt_os_;                                            \
      pt_os_ << "CHECK_EQ(" #a ", " #b "): " << pt_lhs_ << " != " << pt_rhs_; \
      ::pt::fail(__FILE__, __LINE__, pt_os_.str());                         \
    }                                                                       \
  } while (0)

#define CHECK_THROWS_CODE(expr, error_code)                                 \
  do {                                                                      \
    ::pt::check_counter().fetch_add(1, std::memory_order_relaxed);          \
    bool pt_thrown_ = false;                                                \
    try {                                                                   \
      expr;                                                                 \
    } catch (const ::pitstore::Error& pt_e_) {                              \
      pt_thrown_ = true;                                                    \
      if (pt_e_.code() != (error_code)) {                                   \
        ::pt::fail(__FILE__, __LINE__,                                      \
                   std::string("wrong error code from " #expr ": ") + pt_e_.what()); \
      }                                                                     \
    }                                                                       \
    if (!pt_thrown_) ::pt::fail(__FILE__, __LINE__, "expected " #expr " to throw"); \
  } while (0)
