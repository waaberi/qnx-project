#include "quark/ipc/protocol.h"
#include "quark/ipc/transport.h"
#include "quark/supervisor/process.h"
#include "quark/supervisor/safety_authority.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cerrno>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <time.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>

#if defined(__QNXNTO__)
#include <sys/neutrino.h>
#endif

namespace {

constexpr quark::MonotonicNs kHeartbeatTimeoutNs = 750000000ULL;
constexpr quark::MonotonicNs kReceiveTimeoutNs = 750000000ULL;
constexpr quark::MonotonicNs kTerminateGraceNs = 100000000ULL;
constexpr auto kAudioRetryInterval = std::chrono::milliseconds(50);
constexpr auto kAudioRecoveryWindow = std::chrono::seconds(2);
constexpr auto kAudioPingInterval = std::chrono::milliseconds(250);
constexpr auto kLlmHealthInterval = std::chrono::seconds(1);
constexpr auto kLlmStartupGrace = std::chrono::seconds(20);
constexpr int kLlmFailedHealthChecks = 3;
constexpr int kLlmPriority = 15;

volatile sig_atomic_t stop_requested = 0;

void request_stop(int) { stop_requested = 1; }

quark::MonotonicNs monotonic_ns() noexcept {
  timespec value{};
  if (::clock_gettime(CLOCK_MONOTONIC, &value) != 0) {
    return 0;
  }
  return static_cast<quark::MonotonicNs>(value.tv_sec) * 1000000000ULL +
         static_cast<quark::MonotonicNs>(value.tv_nsec);
}

quark::MonotonicNs saturating_add(quark::MonotonicNs left,
                                  quark::MonotonicNs right) noexcept {
  if (left > std::numeric_limits<quark::MonotonicNs>::max() - right) {
    return std::numeric_limits<quark::MonotonicNs>::max();
  }
  return left + right;
}

bool set_realtime_priority(pthread_t thread, int priority) noexcept {
  sched_param parameters{};
  parameters.sched_priority = priority;
  return ::pthread_setschedparam(thread, SCHED_RR, &parameters) == 0;
}

struct Options {
  std::string audio_path{"./quark-audio"};
  std::string core_path{"./quark-core"};
  std::string audio_assets{"assets/warnings"};
  std::string audio_device{"default"};
  std::string llm_path{"./llama-server"};
  std::string llm_model{"models/qwen2.5-0.5b-instruct-q4_k_m.gguf"};
  std::string llm_library_path;
};

bool parse_options(int argc, char** argv, Options& options) {
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0) {
      std::printf("usage: %s [--audio path] [--core path] "
                  "[--audio-assets directory] [--audio-device name] "
                  "[--llm path] [--llm-model path] "
                  "[--llm-library-path directory]\n",
                  argv[0]);
      return false;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "quark-supervisor: missing value for %s\n", argv[i]);
      return false;
    }
    const std::string value = argv[++i];
    if (std::strcmp(argv[i - 1], "--audio") == 0) {
      options.audio_path = value;
    } else if (std::strcmp(argv[i - 1], "--core") == 0) {
      options.core_path = value;
    } else if (std::strcmp(argv[i - 1], "--audio-assets") == 0) {
      options.audio_assets = value;
    } else if (std::strcmp(argv[i - 1], "--audio-device") == 0) {
      options.audio_device = value;
    } else if (std::strcmp(argv[i - 1], "--llm") == 0) {
      options.llm_path = value;
    } else if (std::strcmp(argv[i - 1], "--llm-model") == 0) {
      options.llm_model = value;
    } else if (std::strcmp(argv[i - 1], "--llm-library-path") == 0) {
      options.llm_library_path = value;
    } else {
      std::fprintf(stderr, "quark-supervisor: unknown option %s\n", argv[i - 1]);
      return false;
    }
  }
  return true;
}

bool set_socket_timeout(int descriptor) noexcept {
  timeval timeout{};
  timeout.tv_usec = 250000;
  return ::setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                      sizeof(timeout)) == 0 &&
         ::setsockopt(descriptor, SOL_SOCKET, SO_SNDTIMEO, &timeout,
                      sizeof(timeout)) == 0;
}

bool wait_for_connection(int descriptor) noexcept {
  fd_set writable;
  FD_ZERO(&writable);
  FD_SET(descriptor, &writable);
  timeval timeout{};
  timeout.tv_usec = 250000;
  const int selected =
      ::select(descriptor + 1, nullptr, &writable, nullptr, &timeout);
  if (selected != 1) return false;
  int socket_error = 0;
  socklen_t length = sizeof(socket_error);
  return ::getsockopt(descriptor, SOL_SOCKET, SO_ERROR, &socket_error,
                      &length) == 0 &&
         socket_error == 0;
}

bool llm_health_ok() noexcept {
  const int descriptor = ::socket(AF_INET, SOCK_STREAM, 0);
  if (descriptor == -1) return false;
  const int original_flags = ::fcntl(descriptor, F_GETFL, 0);
  if (original_flags == -1 ||
      ::fcntl(descriptor, F_SETFL, original_flags | O_NONBLOCK) == -1) {
    (void)::close(descriptor);
    return false;
  }
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(8080);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  bool connected = ::connect(descriptor,
                             reinterpret_cast<const sockaddr*>(&address),
                             sizeof(address)) == 0;
  if (!connected && errno == EINPROGRESS) {
    connected = wait_for_connection(descriptor);
  }
  if (!connected ||
      ::fcntl(descriptor, F_SETFL, original_flags) == -1 ||
      !set_socket_timeout(descriptor)) {
    (void)::close(descriptor);
    return false;
  }
  static constexpr char request[] =
      "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  std::size_t sent = 0;
  while (sent < sizeof(request) - 1U) {
    const ssize_t count =
        ::send(descriptor, request + sent, sizeof(request) - 1U - sent, 0);
    if (count <= 0) {
      (void)::close(descriptor);
      return false;
    }
    sent += static_cast<std::size_t>(count);
  }
  char response[1024]{};
  const ssize_t received =
      ::recv(descriptor, response, sizeof(response) - 1U, 0);
  (void)::close(descriptor);
  if (received <= 0) return false;
  const std::string value(response, static_cast<std::size_t>(received));
  return value.find(" 200 ") != std::string::npos &&
         (value.find("\"status\":\"ok\"") != std::string::npos ||
          value.find("\"status\": \"ok\"") != std::string::npos);
}

class LlmWatchdog {
 public:
  ~LlmWatchdog() { stop(); }

  bool start() {
    std::unique_lock<std::mutex> lock(mutex_);
    running_ = true;
    worker_ = std::thread(&LlmWatchdog::run, this);
    initialized_condition_.wait(lock, [&] { return initialized_; });
    return priority_established_;
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      running_ = false;
      condition_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
  }

  void launched() {
    std::lock_guard<std::mutex> lock(mutex_);
    monitoring_ = true;
    restart_requested_ = false;
    failed_checks_ = 0;
    next_check_ = Clock::now() + kLlmStartupGrace;
    condition_.notify_all();
  }

  void exited() {
    std::lock_guard<std::mutex> lock(mutex_);
    monitoring_ = false;
    failed_checks_ = 0;
    condition_.notify_all();
  }

  bool consume_restart_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool requested = restart_requested_;
    restart_requested_ = false;
    return requested;
  }

 private:
  using Clock = std::chrono::steady_clock;

  void run() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      priority_established_ = set_realtime_priority(pthread_self(), kLlmPriority);
      initialized_ = true;
      initialized_condition_.notify_all();
    }
    if (!priority_established_) return;

    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [&] { return !running_ || monitoring_; });
        if (!running_) break;
        if (Clock::now() < next_check_) {
          condition_.wait_until(lock, next_check_, [&] {
            return !running_ || !monitoring_;
          });
          if (!running_) break;
          if (!monitoring_) continue;
        }
      }

      const bool healthy = llm_health_ok();
      std::lock_guard<std::mutex> lock(mutex_);
      if (!monitoring_) continue;
      failed_checks_ = healthy ? 0 : failed_checks_ + 1;
      if (failed_checks_ >= kLlmFailedHealthChecks) {
        restart_requested_ = true;
        monitoring_ = false;
      } else {
        next_check_ = Clock::now() + kLlmHealthInterval;
      }
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::condition_variable initialized_condition_;
  std::thread worker_;
  bool running_{false};
  bool initialized_{false};
  bool priority_established_{false};
  bool monitoring_{false};
  bool restart_requested_{false};
  int failed_checks_{0};
  Clock::time_point next_check_{};
};

struct DeferredReply {
  std::int64_t receive_id{-1};
  std::uint64_t epoch{0};
};

void reply_direct(const DeferredReply& deferred,
                  quark::ipc::ReplyStatus status,
                  std::uint64_t applied_epoch) noexcept {
#if defined(__QNXNTO__)
  quark::ipc::SupervisorReply reply;
  reply.status = status;
  reply.applied_safety_epoch = applied_epoch;
  if (::MsgReply(static_cast<rcvid_t>(deferred.receive_id), 0, &reply,
                 sizeof(reply)) == -1 && errno != ESRCH) {
    std::fprintf(stderr, "quark-supervisor: deferred reply failed (%d)\n", errno);
  }
#else
  (void)deferred;
  (void)status;
  (void)applied_epoch;
#endif
}

// Serializes all supervisor-to-audio traffic on its own connection. Safety
// sends can take their bounded 50 ms timeout without stopping MsgReceive, and
// an ATTENTION_STATE_CHANGED sender remains blocked until this worker observes
// audio's acknowledgement and replies to its rcvid.
class AudioLink {
 public:
  AudioLink() = default;
  ~AudioLink() { stop(); }

  bool start() {
    std::unique_lock<std::mutex> lock(mutex_);
    running_ = true;
    worker_ = std::thread(&AudioLink::run, this);
    initialized_condition_.wait(lock, [&] { return initialized_; });
    return priority_established_;
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!running_ && !worker_.joinable()) {
        return;
      }
      running_ = false;
      condition_.notify_all();
    }
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  void apply(const quark::supervisor::SafetyDecision& decision,
             std::int64_t receive_id = -1) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!desired_valid_ || decision.epoch >= desired_epoch_) {
      desired_valid_ = true;
      desired_state_ = decision.state;
      desired_epoch_ = decision.epoch;
      desired_dirty_ = true;
    }
    if (receive_id > 0) {
      pending_replies_.push_back(DeferredReply{receive_id, decision.epoch});
    }
    condition_.notify_all();
  }

  void audio_ready() {
    std::lock_guard<std::mutex> lock(mutex_);
    force_reconnect_ = true;
    desired_dirty_ = desired_valid_;
    begin_recovery_locked();
    condition_.notify_all();
  }

  void audio_restarted() { audio_ready(); }

  bool consume_restart_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    const bool requested = restart_requested_;
    restart_requested_ = false;
    return requested;
  }

 private:
  using Clock = std::chrono::steady_clock;

  void begin_recovery_locked() {
    healthy_ = false;
    if (!recovering_) {
      recovering_ = true;
      recovery_deadline_ = Clock::now() + kAudioRecoveryWindow;
    }
  }

  void send_completed_replies(std::deque<DeferredReply>& replies,
                              std::uint64_t applied_epoch) {
    while (!replies.empty()) {
      reply_direct(replies.front(), quark::ipc::ReplyStatus::Ok,
                   applied_epoch);
      replies.pop_front();
    }
  }

  bool valid_audio_reply(const quark::ipc::SendResult& sent,
                         const quark::ipc::AudioReply& reply,
                         std::uint64_t expected_epoch,
                         bool safety_message) const noexcept {
    if (!sent.sent || sent.reply_status != 0 ||
        reply.protocol_version != quark::ipc::kProtocolVersion ||
        reply.status != quark::ipc::ReplyStatus::Ok) {
      return false;
    }
    return !safety_message || reply.applied_safety_epoch == expected_epoch;
  }

  void run() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      priority_established_ = set_realtime_priority(::pthread_self(), 29);
      initialized_ = true;
      initialized_condition_.notify_all();
    }
    if (!priority_established_) {
      return;
    }

    quark::ipc::NamedClient client(quark::ipc::kAudioEndpoint);
    auto next_ping = Clock::now();
    for (;;) {
      bool send_safety = false;
      bool reconnect = false;
      quark::AttentionState state = quark::AttentionState::MonitorUnavailable;
      std::uint64_t epoch = 0;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto now = Clock::now();
        if (!running_) {
          break;
        }
        if (recovering_ && now >= recovery_deadline_) {
          restart_requested_ = true;
          recovery_deadline_ = now + kAudioRecoveryWindow;
        }
        reconnect = force_reconnect_;
        force_reconnect_ = false;
        if (desired_valid_ && desired_dirty_) {
          send_safety = true;
          state = desired_state_;
          epoch = desired_epoch_;
        } else if (now >= next_ping) {
          // No other audio IPC was needed during this 250 ms period.
        } else {
          auto wake = next_ping;
          if (recovering_) {
            wake = std::min(wake, now + kAudioRetryInterval);
          }
          condition_.wait_until(lock, wake);
          continue;
        }
      }

      if (reconnect) {
        client.disconnect();
      }

      quark::ipc::AudioControlMessage message;
      message.command = send_safety ? quark::ipc::AudioCommand::SetSafetyState
                                    : quark::ipc::AudioCommand::Ping;
      message.attention_state = state;
      message.safety_epoch = epoch;
      quark::ipc::AudioReply reply;
      const quark::ipc::SendResult sent = client.send(
          message, reply, quark::ipc::RetryPolicy::NoRetry);
      const bool success =
          valid_audio_reply(sent, reply, epoch, send_safety);
      std::deque<DeferredReply> completed;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto now = Clock::now();
        if (success) {
          healthy_ = true;
          recovering_ = false;
          next_ping = now + kAudioPingInterval;
          if (send_safety && desired_valid_ && desired_epoch_ == epoch &&
              desired_state_ == state) {
            desired_dirty_ = false;
          }
          if (send_safety) {
            while (!pending_replies_.empty() &&
                   pending_replies_.front().epoch <= epoch) {
              completed.push_back(pending_replies_.front());
              pending_replies_.pop_front();
            }
          }
        } else {
          client.disconnect();
          begin_recovery_locked();
          force_reconnect_ = true;
          if (send_safety) {
            desired_dirty_ = true;
          }
          next_ping = now + kAudioRetryInterval;
        }
      }
      send_completed_replies(completed, epoch);
      if (!success) {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait_for(lock, kAudioRetryInterval,
                            [&] { return !running_; });
      }
    }

    client.disconnect();
    std::deque<DeferredReply> abandoned;
    std::uint64_t abandoned_epoch = 0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      abandoned.swap(pending_replies_);
      abandoned_epoch = desired_epoch_;
    }
    while (!abandoned.empty()) {
      reply_direct(abandoned.front(), quark::ipc::ReplyStatus::InternalError,
                   abandoned_epoch);
      abandoned.pop_front();
    }
  }

  std::mutex mutex_;
  std::condition_variable condition_;
  std::condition_variable initialized_condition_;
  std::thread worker_;
  bool running_{false};
  bool initialized_{false};
  bool priority_established_{false};
  bool healthy_{false};
  bool recovering_{false};
  bool restart_requested_{false};
  bool force_reconnect_{false};
  bool desired_valid_{false};
  bool desired_dirty_{false};
  quark::AttentionState desired_state_{quark::AttentionState::MonitorUnavailable};
  std::uint64_t desired_epoch_{0};
  Clock::time_point recovery_deadline_{};
  std::deque<DeferredReply> pending_replies_;
};

struct RestartState {
  bool requested{false};
  bool terminate_sent{false};
  bool kill_sent{false};
  quark::MonotonicNs kill_deadline_ns{0};
  quark::MonotonicNs next_launch_ns{0};
};

void request_restart(quark::supervisor::ChildProcess& child,
                     RestartState& restart, quark::MonotonicNs now_ns) {
  if (!restart.requested) {
    restart.requested = true;
    restart.next_launch_ns = now_ns;
  }
  if (child.running() && !restart.terminate_sent) {
    (void)child.signal(SIGTERM);
    restart.terminate_sent = true;
    restart.kill_deadline_ns = saturating_add(now_ns, kTerminateGraceNs);
  }
}

void progress_termination(quark::supervisor::ChildProcess& child,
                          RestartState& restart,
                          quark::MonotonicNs now_ns) {
  (void)child.poll_exit();
  if (restart.requested && child.running() && restart.terminate_sent &&
      !restart.kill_sent && now_ns >= restart.kill_deadline_ns) {
    (void)child.signal(SIGKILL);
    restart.kill_sent = true;
  }
}

quark::supervisor::SafetyDecision force_core_failure(
    quark::supervisor::SafetyAuthority& authority,
    quark::MonotonicNs now_ns) noexcept {
  // tick() is the authority's fail-closed path. Advancing only its inspection
  // instant by one heartbeat timeout applies the same epoch/state transition
  // immediately when waitpid reports process exit.
  return authority.tick(saturating_add(now_ns, kHeartbeatTimeoutNs));
}

bool set_receive_timeout() noexcept {
#if defined(__QNXNTO__)
  const std::uint64_t timeout_ns = kReceiveTimeoutNs;
  return ::TimerTimeout(CLOCK_MONOTONIC, _NTO_TIMEOUT_RECEIVE, nullptr,
                        &timeout_ns, nullptr) != -1;
#else
  errno = ENOTSUP;
  return false;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_options(argc, argv, options)) {
    return argc > 1 && std::strcmp(argv[1], "--help") == 0 ? EXIT_SUCCESS
                                                            : EXIT_FAILURE;
  }
  if (!set_realtime_priority(::pthread_self(), 29)) {
    std::fprintf(stderr,
                 "quark-supervisor: cannot establish SCHED_RR priority 29\n");
    return EXIT_FAILURE;
  }

  quark::ipc::NamedServer server(quark::ipc::kSupervisorEndpoint);
  if (!server.attached()) {
    std::fprintf(stderr, "quark-supervisor: name_attach failed (%d)\n",
                 server.last_error());
    return EXIT_FAILURE;
  }

  AudioLink audio_link;
  if (!audio_link.start()) {
    std::fprintf(stderr,
                 "quark-supervisor: audio IPC worker cannot establish "
                 "SCHED_RR priority 29\n");
    return EXIT_FAILURE;
  }
  LlmWatchdog llm_watchdog;
  if (!llm_watchdog.start()) {
    std::fprintf(stderr,
                 "quark-supervisor: LLM watchdog cannot establish "
                 "SCHED_RR priority 15\n");
    return EXIT_FAILURE;
  }

  struct sigaction action {};
  action.sa_handler = request_stop;
  ::sigemptyset(&action.sa_mask);
  (void)::sigaction(SIGINT, &action, nullptr);
  (void)::sigaction(SIGTERM, &action, nullptr);

  quark::supervisor::ChildProcess audio_process;
  quark::supervisor::ChildProcess core_process;
  quark::supervisor::ChildProcess llm_process;
  RestartState audio_restart;
  RestartState core_restart;
  RestartState llm_restart;
  quark::supervisor::SafetyAuthority authority(monotonic_ns());

  const std::vector<std::string> audio_arguments{
      options.audio_path, "--assets", options.audio_assets, "--device",
      options.audio_device};
  const std::vector<std::string> core_arguments{options.core_path};
  const std::vector<std::string> llm_arguments{
      options.llm_path,
      "--model",
      options.llm_model,
      "--host",
      "127.0.0.1",
      "--port",
      "8080",
      "--ctx-size",
      "512",
      "--parallel",
      "1",
      "--batch-size",
      "128",
      "--ubatch-size",
      "128",
      "--threads",
      "4",
      "--threads-batch",
      "4",
      "--fit",
      "off",
      "--no-ui",
  };
  std::vector<std::string> llm_environment;
  if (!options.llm_library_path.empty()) {
    llm_environment.push_back("LD_LIBRARY_PATH=" + options.llm_library_path);
  }

  auto launch_audio = [&]() {
    if (!audio_process.launch(audio_arguments)) {
      std::fprintf(stderr, "quark-supervisor: audio launch failed (%d)\n",
                   audio_process.last_error());
      return false;
    }
    std::fprintf(stderr, "quark-supervisor: launched audio pid=%ld\n",
                 static_cast<long>(audio_process.pid()));
    audio_link.audio_restarted();
    return true;
  };
  auto launch_core = [&]() {
    quark::BootId boot_id = 0;
    int random_error = 0;
    if (!quark::supervisor::random_boot_id(boot_id, random_error)) {
      std::fprintf(stderr, "quark-supervisor: /dev/random failed (%d)\n",
                   random_error);
      return false;
    }
    const quark::MonotonicNs now_ns = monotonic_ns();
    authority.begin_core_boot(boot_id, now_ns);
    if (!core_process.launch(core_arguments, boot_id)) {
      std::fprintf(stderr, "quark-supervisor: core launch failed (%d)\n",
                   core_process.last_error());
      const auto failure = force_core_failure(authority, now_ns);
      if (failure.send_to_audio) {
        audio_link.apply(failure);
      }
      return false;
    }
    std::fprintf(stderr,
                 "quark-supervisor: launched core pid=%ld boot_id=%llu\n",
                 static_cast<long>(core_process.pid()),
                 static_cast<unsigned long long>(boot_id));
    return true;
  };
  auto launch_llm = [&]() {
    if (!llm_process.launch(llm_arguments, 0, kLlmPriority,
                            llm_environment)) {
      std::fprintf(stderr, "quark-supervisor: LLM launch failed (%d)\n",
                   llm_process.last_error());
      llm_watchdog.exited();
      return false;
    }
    std::fprintf(stderr, "quark-supervisor: launched LLM pid=%ld priority=%d\n",
                 static_cast<long>(llm_process.pid()), kLlmPriority);
    llm_watchdog.launched();
    return true;
  };

  // The safety audio owner always starts before the UI/attention process.
  if (!launch_audio()) {
    audio_restart.requested = true;
    audio_restart.next_launch_ns =
        saturating_add(monotonic_ns(), kTerminateGraceNs);
  }
  if (!launch_llm()) {
    llm_restart.requested = true;
    llm_restart.next_launch_ns =
        saturating_add(monotonic_ns(), kTerminateGraceNs);
  }
  if (!launch_core()) {
    core_restart.requested = true;
    core_restart.next_launch_ns =
        saturating_add(monotonic_ns(), kTerminateGraceNs);
  }

  quark::ipc::ReceiveBuffer buffer;
  while (stop_requested == 0) {
    quark::MonotonicNs now_ns = monotonic_ns();

    const bool audio_exited = audio_process.poll_exit();
    if (audio_exited) {
      std::fprintf(stderr, "quark-supervisor: audio exited\n");
      audio_link.audio_ready();
      request_restart(audio_process, audio_restart, now_ns);
    }
    const bool core_exited = core_process.poll_exit();
    if (core_exited && !core_restart.requested) {
      std::fprintf(stderr, "quark-supervisor: core exited\n");
      const auto failure = force_core_failure(authority, now_ns);
      if (failure.send_to_audio) {
        audio_link.apply(failure);
      }
      request_restart(core_process, core_restart, now_ns);
    }
    const bool llm_exited = llm_process.poll_exit();
    if (llm_exited) {
      std::fprintf(stderr, "quark-supervisor: LLM exited\n");
      llm_watchdog.exited();
      request_restart(llm_process, llm_restart, now_ns);
    }
    if (audio_link.consume_restart_request()) {
      request_restart(audio_process, audio_restart, now_ns);
    }
    if (llm_watchdog.consume_restart_request()) {
      std::fprintf(stderr, "quark-supervisor: LLM health check failed\n");
      request_restart(llm_process, llm_restart, now_ns);
    }

    progress_termination(audio_process, audio_restart, now_ns);
    progress_termination(core_process, core_restart, now_ns);
    progress_termination(llm_process, llm_restart, now_ns);
    if (audio_restart.requested && !audio_process.running() &&
        now_ns >= audio_restart.next_launch_ns) {
      if (launch_audio()) {
        audio_restart = RestartState{};
      } else {
        audio_restart.next_launch_ns = saturating_add(now_ns, kTerminateGraceNs);
      }
    }
    if (core_restart.requested && !core_process.running() &&
        now_ns >= core_restart.next_launch_ns) {
      if (launch_core()) {
        core_restart = RestartState{};
      } else {
        core_restart.next_launch_ns = saturating_add(now_ns, kTerminateGraceNs);
      }
    }
    if (llm_restart.requested && !llm_process.running() &&
        now_ns >= llm_restart.next_launch_ns) {
      if (launch_llm()) {
        llm_restart = RestartState{};
      } else {
        llm_restart.next_launch_ns = saturating_add(now_ns, kTerminateGraceNs);
      }
    }

    const auto timed_decision = authority.tick(now_ns);
    if (timed_decision.send_to_audio) {
      std::fprintf(stderr,
                   "quark-supervisor: safety epoch=%llu state=%s "
                   "transition_ns=%llu source=supervisor-tick\n",
                   static_cast<unsigned long long>(timed_decision.epoch),
                   quark::to_string(timed_decision.state),
                   static_cast<unsigned long long>(now_ns));
      audio_link.apply(timed_decision);
    }
    if (timed_decision.core_failed) {
      request_restart(core_process, core_restart, now_ns);
    }

    if (!set_receive_timeout()) {
      std::fprintf(stderr, "quark-supervisor: TimerTimeout failed (%d)\n", errno);
      break;
    }
    const quark::ipc::ReceiveResult received = server.receive(buffer);
    if (received.kind == quark::ipc::ReceiveKind::Pulse) {
      continue;
    }
    if (received.kind == quark::ipc::ReceiveKind::Error) {
      if (received.error_number == ETIMEDOUT || received.error_number == EINTR) {
        continue;
      }
      std::fprintf(stderr, "quark-supervisor: receive failed (%d)\n",
                   received.error_number);
      break;
    }

    const auto& message = *buffer.as<quark::ipc::SupervisorMessage>();
    quark::ipc::SupervisorReply reply;
    std::string validation_error;
    if (!quark::ipc::validate_supervisor_message(message, &validation_error)) {
      reply.status = message.protocol_version == quark::ipc::kProtocolVersion
                         ? quark::ipc::ReplyStatus::InvalidPayload
                         : quark::ipc::ReplyStatus::InvalidVersion;
      (void)server.reply(received.receive_id, reply);
      continue;
    }
    if (message.command == quark::ipc::SupervisorCommand::AudioReady) {
      audio_link.audio_ready();
      reply.applied_safety_epoch = authority.epoch();
      (void)server.reply(received.receive_id, reply);
      continue;
    }
    // Once a boot has failed, no late message from that process may clear the
    // fail-closed state while termination/relaunch is in progress.
    if (core_restart.requested) {
      reply.status = quark::ipc::ReplyStatus::InvalidPayload;
      reply.applied_safety_epoch = authority.epoch();
      (void)server.reply(received.receive_id, reply);
      continue;
    }

    const quark::MonotonicNs received_ns = monotonic_ns();
    quark::supervisor::SafetyDecision decision;
    switch (message.command) {
      case quark::ipc::SupervisorCommand::CoreHello:
        decision = authority.on_core_hello(message, received_ns);
        break;
      case quark::ipc::SupervisorCommand::CoreHeartbeat:
        decision = authority.on_heartbeat(message, received_ns);
        break;
      case quark::ipc::SupervisorCommand::AttentionStateChanged:
        decision = authority.on_attention_change(message, received_ns);
        break;
      case quark::ipc::SupervisorCommand::AudioReady:
        break;
    }
    if (decision.send_to_audio) {
      const quark::MonotonicNs transition_ns =
          message.transition_timestamp_ns != 0
              ? message.transition_timestamp_ns
              : received_ns;
      std::fprintf(stderr,
                   "quark-supervisor: safety epoch=%llu state=%s "
                   "transition_ns=%llu source=core\n",
                   static_cast<unsigned long long>(decision.epoch),
                   quark::to_string(decision.state),
                   static_cast<unsigned long long>(transition_ns));
      audio_link.apply(decision, received.receive_id);
    } else {
      reply.applied_safety_epoch = authority.epoch();
      (void)server.reply(received.receive_id, reply);
    }
    if (decision.core_failed) {
      request_restart(core_process, core_restart, received_ns);
    }
  }

  audio_link.stop();
  llm_watchdog.stop();
  if (core_process.running()) {
    (void)core_process.signal(SIGTERM);
  }
  if (audio_process.running()) {
    (void)audio_process.signal(SIGTERM);
  }
  if (llm_process.running()) {
    (void)llm_process.signal(SIGTERM);
  }
  return EXIT_SUCCESS;
}
