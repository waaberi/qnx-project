#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <sys/types.h>

#include "quark/types.h"

namespace quark {
namespace supervisor {

// Reads a fresh non-zero identifier from /dev/random. The supervisor calls
// this for every core launch so messages from an earlier process incarnation
// can never be accepted as current.
bool random_boot_id(BootId& boot_id, int& error_number) noexcept;

class ChildProcess {
 public:
  ChildProcess() noexcept = default;
  ~ChildProcess();

  ChildProcess(const ChildProcess&) = delete;
  ChildProcess& operator=(const ChildProcess&) = delete;
  ChildProcess(ChildProcess&& other) noexcept;
  ChildProcess& operator=(ChildProcess&& other) noexcept;

  bool launch(const std::vector<std::string>& arguments,
              BootId core_boot_id = 0, int scheduling_priority = 0,
              const std::vector<std::string>& environment = {}) noexcept;
  bool poll_exit(int* wait_status = nullptr) noexcept;
  bool signal(int signal_number) noexcept;
  void forget() noexcept;

  bool running() const noexcept { return pid_ > 0; }
  pid_t pid() const noexcept { return pid_; }
  int last_error() const noexcept { return last_error_; }

 private:
  pid_t pid_{-1};
  int last_error_{0};
};

}  // namespace supervisor
}  // namespace quark
