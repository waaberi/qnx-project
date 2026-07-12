#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>

#include "quark/ipc/protocol.h"

namespace quark {
namespace ipc {

constexpr std::uint64_t kSendTimeoutNs = 50ULL * 1000ULL * 1000ULL;

#if defined(__QNXNTO__)
constexpr bool kNamedMessageTransportAvailable = true;
#else
constexpr bool kNamedMessageTransportAvailable = false;
#endif

// A named endpoint may receive either of Quark's fixed-size messages or a QNX
// pulse. Keeping one maximally sized, suitably aligned buffer avoids the
// undersized-pulse-buffer corruption described by MsgReceive's contract.
class ReceiveBuffer {
 public:
  static constexpr std::size_t kSize = sizeof(AudioControlMessage);

  void* data() noexcept { return bytes_.data(); }
  const void* data() const noexcept { return bytes_.data(); }
  constexpr std::size_t size() const noexcept { return bytes_.size(); }

  template <typename Message>
  Message* as() noexcept {
    static_assert(std::is_trivially_copyable<Message>::value,
                  "IPC messages must be trivially copyable");
    static_assert(sizeof(Message) <= kSize,
                  "IPC message does not fit the receive buffer");
    return reinterpret_cast<Message*>(bytes_.data());
  }

  template <typename Message>
  const Message* as() const noexcept {
    static_assert(std::is_trivially_copyable<Message>::value,
                  "IPC messages must be trivially copyable");
    static_assert(sizeof(Message) <= kSize,
                  "IPC message does not fit the receive buffer");
    return reinterpret_cast<const Message*>(bytes_.data());
  }

 private:
  alignas(std::max_align_t) std::array<std::uint8_t, kSize> bytes_{};
};

static_assert(ReceiveBuffer::kSize >= sizeof(SupervisorMessage),
              "receive buffer must hold every Quark IPC message");

enum class ReceiveKind {
  Message,
  Pulse,
  Error,
};

struct PulseInfo {
  std::int8_t code{0};
  std::int32_t value{0};
  std::int32_t server_connection_id{0};
};

struct ReceiveResult {
  ReceiveKind kind{ReceiveKind::Error};
  std::int64_t receive_id{-1};
  int error_number{0};
  PulseInfo pulse{};
};

// Owns a name_attach endpoint and its channel. It intentionally provides only
// transport operations; command validation and service policy stay with the
// audio/supervisor processes.
class NamedServer {
 public:
  NamedServer() noexcept = default;
  explicit NamedServer(const char* endpoint) noexcept;
  ~NamedServer();

  NamedServer(const NamedServer&) = delete;
  NamedServer& operator=(const NamedServer&) = delete;
  NamedServer(NamedServer&& other) noexcept;
  NamedServer& operator=(NamedServer&& other) noexcept;

  bool attach(const char* endpoint) noexcept;
  void detach() noexcept;
  bool attached() const noexcept { return attachment_ != nullptr; }
  int last_error() const noexcept { return last_error_; }

  ReceiveResult receive(ReceiveBuffer& buffer) noexcept;
  bool reply(std::int64_t receive_id, long status, const void* reply,
             std::size_t reply_size) noexcept;

  template <typename Reply>
  bool reply(std::int64_t receive_id, const Reply& value,
             long status = 0) noexcept {
    static_assert(std::is_trivially_copyable<Reply>::value,
                  "IPC replies must be trivially copyable");
    return reply(receive_id, status, &value, sizeof(value));
  }

 private:
  void* attachment_{nullptr};
  int last_error_{0};
};

enum class RetryPolicy {
  NoRetry,
  ReconnectOnce,
};

struct SendResult {
  bool sent{false};
  long reply_status{-1};
  int error_number{0};
  unsigned attempts{0};
};

// Each instance owns exactly one name_open connection ID. A failed or timed
// out send always closes that ID; callers choose whether a non-safety message
// should reconnect and retry once. Safety replay/retry cadence remains a
// supervisor policy rather than being hidden in this blocking wrapper.
class NamedClient {
 public:
  explicit NamedClient(std::string endpoint);
  ~NamedClient();

  NamedClient(const NamedClient&) = delete;
  NamedClient& operator=(const NamedClient&) = delete;
  NamedClient(NamedClient&& other) noexcept;
  NamedClient& operator=(NamedClient&& other) noexcept;

  bool connect() noexcept;
  void disconnect() noexcept;
  bool connected() const noexcept { return connection_id_ >= 0; }
  int last_error() const noexcept { return last_error_; }
  const std::string& endpoint() const noexcept { return endpoint_; }

  SendResult send(const void* message, std::size_t message_size, void* reply,
                  std::size_t reply_size,
                  RetryPolicy retry = RetryPolicy::NoRetry) noexcept;

  template <typename Message, typename Reply>
  SendResult send(const Message& message, Reply& reply,
                  RetryPolicy retry = RetryPolicy::NoRetry) noexcept {
    static_assert(std::is_trivially_copyable<Message>::value,
                  "IPC messages must be trivially copyable");
    static_assert(std::is_trivially_copyable<Reply>::value,
                  "IPC replies must be trivially copyable");
    return send(&message, sizeof(message), &reply, sizeof(reply), retry);
  }

 private:
  SendResult send_once(const void* message, std::size_t message_size,
                       void* reply, std::size_t reply_size) noexcept;

  std::string endpoint_;
  int connection_id_{-1};
  int last_error_{0};
};

}  // namespace ipc
}  // namespace quark
