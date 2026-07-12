#include "quark/supervisor/process.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sched.h>
#include <unistd.h>
#include <utility>
#include <sys/wait.h>

extern char** environ;

namespace quark {
namespace supervisor {
namespace {

constexpr const char* kBootEnvironmentPrefix = "QUARK_BOOT_ID=";

bool read_exact(int descriptor, void* destination, std::size_t size,
                int& error_number) noexcept {
  auto* output = static_cast<unsigned char*>(destination);
  std::size_t offset = 0;
  while (offset < size) {
    const ssize_t count = ::read(descriptor, output + offset, size - offset);
    if (count > 0) {
      offset += static_cast<std::size_t>(count);
      continue;
    }
    if (count < 0 && errno == EINTR) {
      continue;
    }
    error_number = count == 0 ? EIO : errno;
    return false;
  }
  return true;
}

std::string environment_name(const std::string& entry) {
  const std::size_t separator = entry.find('=');
  return separator == std::string::npos ? std::string()
                                        : entry.substr(0, separator);
}

std::vector<std::string> child_environment(
    BootId boot_id, const std::vector<std::string>& overrides) {
  std::vector<std::string> values;
  for (char** item = environ; item != nullptr && *item != nullptr; ++item) {
    if (std::strncmp(*item, kBootEnvironmentPrefix,
                     std::strlen(kBootEnvironmentPrefix)) == 0) {
      continue;
    }
    const std::string inherited(*item);
    const std::string inherited_name = environment_name(inherited);
    bool replaced = false;
    for (const std::string& entry : overrides) {
      if (!inherited_name.empty() && environment_name(entry) == inherited_name) {
        replaced = true;
        break;
      }
    }
    if (!replaced) values.push_back(inherited);
  }
  if (boot_id != 0) {
    char entry[64]{};
    std::snprintf(entry, sizeof(entry), "QUARK_BOOT_ID=%llu",
                  static_cast<unsigned long long>(boot_id));
    values.emplace_back(entry);
  }
  values.insert(values.end(), overrides.begin(), overrides.end());
  return values;
}

std::vector<char*> mutable_pointers(std::vector<std::string>& values) {
  std::vector<char*> pointers;
  pointers.reserve(values.size() + 1);
  for (std::string& value : values) {
    pointers.push_back(&value[0]);
  }
  pointers.push_back(nullptr);
  return pointers;
}

}  // namespace

bool random_boot_id(BootId& boot_id, int& error_number) noexcept {
  boot_id = 0;
  error_number = 0;
  const int descriptor = ::open("/dev/random", O_RDONLY);
  if (descriptor == -1) {
    error_number = errno;
    return false;
  }

  bool success = false;
  do {
    success = read_exact(descriptor, &boot_id, sizeof(boot_id), error_number);
  } while (success && boot_id == 0);

  const int close_result = ::close(descriptor);
  if (success && close_result == -1) {
    error_number = errno;
    boot_id = 0;
    return false;
  }
  return success;
}

ChildProcess::~ChildProcess() {
  if (running()) {
    (void)::kill(pid_, SIGTERM);
  }
}

ChildProcess::ChildProcess(ChildProcess&& other) noexcept
    : pid_(other.pid_), last_error_(other.last_error_) {
  other.pid_ = -1;
  other.last_error_ = 0;
}

ChildProcess& ChildProcess::operator=(ChildProcess&& other) noexcept {
  if (this != &other) {
    if (running()) {
      (void)::kill(pid_, SIGTERM);
    }
    pid_ = other.pid_;
    last_error_ = other.last_error_;
    other.pid_ = -1;
    other.last_error_ = 0;
  }
  return *this;
}

bool ChildProcess::launch(const std::vector<std::string>& arguments,
                          BootId core_boot_id, int scheduling_priority,
                          const std::vector<std::string>& environment) noexcept {
  if (running() || arguments.empty() || arguments.front().empty()) {
    last_error_ = EINVAL;
    return false;
  }
  if (scheduling_priority < 0) {
    last_error_ = EINVAL;
    return false;
  }
  for (const std::string& entry : environment) {
    const std::size_t separator = entry.find('=');
    if (separator == std::string::npos || separator == 0) {
      last_error_ = EINVAL;
      return false;
    }
  }
  try {
    std::vector<std::string> argument_storage = arguments;
    std::vector<char*> argument_pointers = mutable_pointers(argument_storage);
    std::vector<std::string> environment_storage =
        child_environment(core_boot_id, environment);
    std::vector<char*> environment_pointers =
        mutable_pointers(environment_storage);
    pid_t child = -1;
    posix_spawnattr_t attributes;
    const int initialized = posix_spawnattr_init(&attributes);
    if (initialized != 0) {
      last_error_ = initialized;
      return false;
    }
    if (scheduling_priority > 0) {
      sched_param parameters{};
      parameters.sched_priority = scheduling_priority;
      int result = posix_spawnattr_setschedpolicy(&attributes, SCHED_RR);
      if (result == 0) {
        result = posix_spawnattr_setschedparam(&attributes, &parameters);
      }
      if (result == 0) {
        result = posix_spawnattr_setflags(
            &attributes, POSIX_SPAWN_SETSCHEDULER | POSIX_SPAWN_SETSCHEDPARAM);
      }
      if (result != 0) {
        (void)posix_spawnattr_destroy(&attributes);
        last_error_ = result;
        return false;
      }
    }
    const int result = ::posix_spawnp(
        &child, argument_pointers.front(), nullptr, &attributes,
        argument_pointers.data(), environment_pointers.data());
    (void)posix_spawnattr_destroy(&attributes);
    if (result != 0) {
      last_error_ = result;
      return false;
    }
    pid_ = child;
    last_error_ = 0;
    return true;
  } catch (...) {
    last_error_ = ENOMEM;
    return false;
  }
}

bool ChildProcess::poll_exit(int* wait_status) noexcept {
  if (!running()) {
    return false;
  }
  int status = 0;
  const pid_t result = ::waitpid(pid_, &status, WNOHANG);
  if (result == 0) {
    return false;
  }
  if (result == pid_ || (result == -1 && errno == ECHILD)) {
    pid_ = -1;
    last_error_ = 0;
    if (wait_status != nullptr) {
      *wait_status = status;
    }
    return true;
  }
  last_error_ = errno;
  return false;
}

bool ChildProcess::signal(int signal_number) noexcept {
  if (!running()) {
    last_error_ = ESRCH;
    return false;
  }
  if (::kill(pid_, signal_number) == -1) {
    last_error_ = errno;
    return false;
  }
  last_error_ = 0;
  return true;
}

void ChildProcess::forget() noexcept {
  pid_ = -1;
  last_error_ = 0;
}

}  // namespace supervisor
}  // namespace quark
