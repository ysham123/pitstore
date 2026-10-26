#pragma once

// Thin RAII wrappers over the POSIX calls pitstore needs. Every failure is
// reported as pitstore::Error with the errno text.

#include <sys/types.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace pitstore::detail {

[[noreturn]] void throw_io(const std::string& what, int err);

class FileHandle {
 public:
  FileHandle() noexcept = default;
  explicit FileHandle(int fd) noexcept : fd_(fd) {}
  FileHandle(FileHandle&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
  FileHandle& operator=(FileHandle&& other) noexcept {
    if (this != &other) {
      reset();
      fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
  }
  FileHandle(const FileHandle&) = delete;
  FileHandle& operator=(const FileHandle&) = delete;
  ~FileHandle() { reset(); }

  static FileHandle open(const std::filesystem::path& path, int flags, mode_t mode = 0644);

  int fd() const noexcept { return fd_; }
  bool valid() const noexcept { return fd_ >= 0; }

  // Writes all n bytes at the current offset, retrying short writes and EINTR.
  void write_all(const void* data, std::size_t n);
  void sync_data();  // fdatasync
  void sync_all();   // fsync
  void truncate(std::uint64_t size);
  std::uint64_t size() const;
  // Closes and reports a close() error; the destructor closes silently.
  void close();

 private:
  void reset() noexcept;
  int fd_ = -1;
};

// Read-only private mapping of a whole file. An empty file maps to an empty
// span without calling mmap.
class MappedFile {
 public:
  MappedFile() noexcept = default;
  MappedFile(MappedFile&& other) noexcept
      : addr_(std::exchange(other.addr_, nullptr)), size_(std::exchange(other.size_, 0)) {}
  MappedFile& operator=(MappedFile&& other) noexcept {
    if (this != &other) {
      reset();
      addr_ = std::exchange(other.addr_, nullptr);
      size_ = std::exchange(other.size_, 0);
    }
    return *this;
  }
  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  ~MappedFile() { reset(); }

  static MappedFile open_readonly(const std::filesystem::path& path);

  const std::byte* data() const noexcept { return static_cast<const std::byte*>(addr_); }
  std::size_t size() const noexcept { return size_; }

 private:
  void reset() noexcept;
  void* addr_ = nullptr;
  std::size_t size_ = 0;
};

// Exclusive advisory lock (flock) on a file inside the store directory. Held
// for the lifetime of the object. A second lock attempt, from this or another
// process, fails with ErrorCode::kLocked.
class DirLock {
 public:
  DirLock() noexcept = default;
  static DirLock acquire(const std::filesystem::path& lock_file);
  bool held() const noexcept { return file_.valid(); }

 private:
  explicit DirLock(FileHandle file) noexcept : file_(std::move(file)) {}
  FileHandle file_;
};

void fsync_directory(const std::filesystem::path& dir);

// Writes `bytes` to `path` so that a reader sees either the old file or the
// complete new one: write a temporary file, fsync it, rename it over the
// target, fsync the directory. With durable == false the fsyncs are skipped.
void write_file_atomic(const std::filesystem::path& path, std::span<const std::byte> bytes,
                       bool durable);

std::vector<std::byte> read_file(const std::filesystem::path& path);

void truncate_file(const std::filesystem::path& path, std::uint64_t size, bool durable);

}  // namespace pitstore::detail
