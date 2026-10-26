#include "file_util.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "pitstore/error.hpp"

namespace pitstore::detail {

void throw_io(const std::string& what, int err) {
  throw Error(ErrorCode::kIo, what + ": " + std::strerror(err));
}

FileHandle FileHandle::open(const std::filesystem::path& path, int flags, mode_t mode) {
  int fd;
  do {
    fd = ::open(path.c_str(), flags | O_CLOEXEC, mode);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) throw_io("open " + path.string(), errno);
  return FileHandle(fd);
}

void FileHandle::write_all(const void* data, std::size_t n) {
  const auto* p = static_cast<const char*>(data);
  while (n > 0) {
    const ssize_t w = ::write(fd_, p, n);
    if (w < 0) {
      if (errno == EINTR) continue;
      throw_io("write", errno);
    }
    p += w;
    n -= static_cast<std::size_t>(w);
  }
}

void FileHandle::sync_data() {
  if (::fdatasync(fd_) != 0) throw_io("fdatasync", errno);
}

void FileHandle::sync_all() {
  if (::fsync(fd_) != 0) throw_io("fsync", errno);
}

void FileHandle::truncate(std::uint64_t size) {
  if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) throw_io("ftruncate", errno);
}

std::uint64_t FileHandle::size() const {
  struct stat st {};
  if (::fstat(fd_, &st) != 0) throw_io("fstat", errno);
  return static_cast<std::uint64_t>(st.st_size);
}

void FileHandle::close() {
  if (fd_ < 0) return;
  const int fd = std::exchange(fd_, -1);
  if (::close(fd) != 0 && errno != EINTR) throw_io("close", errno);
}

void FileHandle::reset() noexcept {
  if (fd_ >= 0) ::close(fd_);
  fd_ = -1;
}

MappedFile MappedFile::open_readonly(const std::filesystem::path& path) {
  FileHandle file = FileHandle::open(path, O_RDONLY);
  const std::uint64_t size = file.size();
  MappedFile out;
  if (size == 0) return out;
  void* addr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file.fd(), 0);
  if (addr == MAP_FAILED) throw_io("mmap " + path.string(), errno);
  out.addr_ = addr;
  out.size_ = size;
  return out;  // the mapping stays valid after the descriptor is closed
}

void MappedFile::reset() noexcept {
  if (addr_ != nullptr) ::munmap(addr_, size_);
  addr_ = nullptr;
  size_ = 0;
}

DirLock DirLock::acquire(const std::filesystem::path& lock_file) {
  FileHandle file = FileHandle::open(lock_file, O_RDWR | O_CREAT);
  if (::flock(file.fd(), LOCK_EX | LOCK_NB) != 0) {
    if (errno == EWOULDBLOCK) {
      throw Error(ErrorCode::kLocked, "store is already open: " + lock_file.parent_path().string());
    }
    throw_io("flock " + lock_file.string(), errno);
  }
  return DirLock(std::move(file));
}

void fsync_directory(const std::filesystem::path& dir) {
  FileHandle d = FileHandle::open(dir, O_RDONLY | O_DIRECTORY);
  d.sync_all();
  d.close();
}

void write_file_atomic(const std::filesystem::path& path, std::span<const std::byte> bytes,
                       bool durable) {
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    FileHandle f = FileHandle::open(tmp, O_WRONLY | O_CREAT | O_TRUNC);
    f.write_all(bytes.data(), bytes.size());
    if (durable) f.sync_all();
    f.close();
  }
  if (::rename(tmp.c_str(), path.c_str()) != 0) throw_io("rename " + tmp.string(), errno);
  if (durable) fsync_directory(path.parent_path());
}

std::vector<std::byte> read_file(const std::filesystem::path& path) {
  FileHandle f = FileHandle::open(path, O_RDONLY);
  std::vector<std::byte> out(f.size());
  std::size_t done = 0;
  while (done < out.size()) {
    const ssize_t r = ::read(f.fd(), out.data() + done, out.size() - done);
    if (r < 0) {
      if (errno == EINTR) continue;
      throw_io("read " + path.string(), errno);
    }
    if (r == 0) break;
    done += static_cast<std::size_t>(r);
  }
  out.resize(done);
  return out;
}

void truncate_file(const std::filesystem::path& path, std::uint64_t size, bool durable) {
  FileHandle f = FileHandle::open(path, O_WRONLY);
  f.truncate(size);
  if (durable) f.sync_all();
  f.close();
}

}  // namespace pitstore::detail
