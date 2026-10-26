#pragma once

#include <stdexcept>
#include <string>

namespace pitstore {

enum class ErrorCode {
  kIo,               // an operating system call failed
  kCorruption,       // on-disk data failed validation (checksum, structure)
  kInvalidArgument,  // the caller passed an unusable argument
  kLocked,           // another handle already holds the store's directory lock
  kFailedState,      // an earlier write failed part way; reopen to recover
  kClosed,           // the store was closed
};

const char* to_string(ErrorCode code) noexcept;

// The only exception type pitstore throws on purpose. std::bad_alloc can still
// escape from allocations.
class Error : public std::runtime_error {
 public:
  Error(ErrorCode code, const std::string& message);
  ErrorCode code() const noexcept { return code_; }

 private:
  ErrorCode code_;
};

}  // namespace pitstore
