#include "pitstore/error.hpp"

namespace pitstore {

const char* to_string(ErrorCode code) noexcept {
  switch (code) {
    case ErrorCode::kIo: return "io error";
    case ErrorCode::kCorruption: return "corruption";
    case ErrorCode::kInvalidArgument: return "invalid argument";
    case ErrorCode::kLocked: return "locked";
    case ErrorCode::kFailedState: return "failed state";
    case ErrorCode::kClosed: return "closed";
  }
  return "unknown";
}

Error::Error(ErrorCode code, const std::string& message)
    : std::runtime_error(std::string(to_string(code)) + ": " + message), code_(code) {}

}  // namespace pitstore
