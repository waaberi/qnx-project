#include "quark/ipc/transport.h"

#include <cerrno>
#include <cstring>
#include <utility>

#if defined(__QNXNTO__)
#include <sys/dispatch.h>
#include <sys/neutrino.h>
#include <time.h>
#endif

namespace quark {
namespace ipc {

#if defined(__QNXNTO__)
static_assert(ReceiveBuffer::kSize >= sizeof(_pulse),
              "receive buffer must be large enough for a QNX pulse");
#endif

NamedServer::NamedServer(const char* endpoint) noexcept { attach(endpoint); }

NamedServer::~NamedServer() { detach(); }

NamedServer::NamedServer(NamedServer&& other) noexcept
    : attachment_(other.attachment_), last_error_(other.last_error_) {
  other.attachment_ = nullptr;
  other.last_error_ = 0;
}

NamedServer& NamedServer::operator=(NamedServer&& other) noexcept {
  if (this != &other) {
    detach();
    attachment_ = other.attachment_;
    last_error_ = other.last_error_;
    other.attachment_ = nullptr;
    other.last_error_ = 0;
  }
  return *this;
}

bool NamedServer::attach(const char* endpoint) noexcept {
  detach();
  if (endpoint == nullptr || endpoint[0] == '\0') {
    last_error_ = EINVAL;
    return false;
  }
#if defined(__QNXNTO__)
  attachment_ = name_attach(nullptr, endpoint, 0);
  if (attachment_ == nullptr) {
    last_error_ = errno;
    return false;
  }
  last_error_ = 0;
  return true;
#else
  (void)endpoint;
  last_error_ = ENOTSUP;
  return false;
#endif
}

void NamedServer::detach() noexcept {
#if defined(__QNXNTO__)
  if (attachment_ != nullptr) {
    name_detach(static_cast<name_attach_t*>(attachment_), 0);
  }
#endif
  attachment_ = nullptr;
}

ReceiveResult NamedServer::receive(ReceiveBuffer& buffer) noexcept {
  ReceiveResult result;
  if (!attached()) {
    result.error_number = last_error_ != 0 ? last_error_ : ENOTCONN;
    return result;
  }
#if defined(__QNXNTO__)
  const auto* attachment = static_cast<const name_attach_t*>(attachment_);
  std::memset(buffer.data(), 0, buffer.size());
  const rcvid_t receive_id =
      MsgReceive(attachment->chid, buffer.data(), buffer.size(), nullptr);
  if (receive_id < 0) {
    last_error_ = errno;
    result.error_number = last_error_;
    return result;
  }
  if (receive_id == 0) {
    const auto* pulse = static_cast<const _pulse*>(buffer.data());
    result.kind = ReceiveKind::Pulse;
    result.receive_id = 0;
    result.pulse.code = pulse->code;
    result.pulse.value = pulse->value.sival_int;
    result.pulse.server_connection_id = pulse->scoid;
    // name_attach creates its channel with _NTO_CHF_DISCONNECT. Releasing the
    // server-side connection here prevents a dead client's scoid from leaking;
    // the pulse is still returned so the service can update its own state.
    if (pulse->code == _PULSE_CODE_DISCONNECT) {
      ConnectDetach(pulse->scoid);
    }
  } else {
    result.kind = ReceiveKind::Message;
    result.receive_id = static_cast<std::int64_t>(receive_id);
  }
  last_error_ = 0;
  return result;
#else
  (void)buffer;
  last_error_ = ENOTSUP;
  result.error_number = last_error_;
  return result;
#endif
}

bool NamedServer::reply(std::int64_t receive_id, long status,
                        const void* reply_data,
                        std::size_t reply_size) noexcept {
  if (!attached() || receive_id <= 0 ||
      (reply_data == nullptr && reply_size != 0)) {
    last_error_ = !attached() ? ENOTCONN : EINVAL;
    return false;
  }
#if defined(__QNXNTO__)
  if (MsgReply(static_cast<rcvid_t>(receive_id), status, reply_data,
               reply_size) == -1) {
    last_error_ = errno;
    return false;
  }
  last_error_ = 0;
  return true;
#else
  (void)status;
  (void)reply_data;
  (void)reply_size;
  last_error_ = ENOTSUP;
  return false;
#endif
}

NamedClient::NamedClient(std::string endpoint)
    : endpoint_(std::move(endpoint)) {}

NamedClient::~NamedClient() { disconnect(); }

NamedClient::NamedClient(NamedClient&& other) noexcept
    : endpoint_(std::move(other.endpoint_)),
      connection_id_(other.connection_id_),
      last_error_(other.last_error_) {
  other.connection_id_ = -1;
  other.last_error_ = 0;
}

NamedClient& NamedClient::operator=(NamedClient&& other) noexcept {
  if (this != &other) {
    disconnect();
    endpoint_ = std::move(other.endpoint_);
    connection_id_ = other.connection_id_;
    last_error_ = other.last_error_;
    other.connection_id_ = -1;
    other.last_error_ = 0;
  }
  return *this;
}

bool NamedClient::connect() noexcept {
  disconnect();
  if (endpoint_.empty()) {
    last_error_ = EINVAL;
    return false;
  }
#if defined(__QNXNTO__)
  connection_id_ = name_open(endpoint_.c_str(), 0);
  if (connection_id_ == -1) {
    last_error_ = errno;
    return false;
  }
  last_error_ = 0;
  return true;
#else
  last_error_ = ENOTSUP;
  return false;
#endif
}

void NamedClient::disconnect() noexcept {
#if defined(__QNXNTO__)
  if (connection_id_ >= 0) {
    name_close(connection_id_);
  }
#endif
  connection_id_ = -1;
}

SendResult NamedClient::send(const void* message, std::size_t message_size,
                             void* reply_data, std::size_t reply_size,
                             RetryPolicy retry) noexcept {
  SendResult result;
  if (message == nullptr || message_size == 0 ||
      (reply_data == nullptr && reply_size != 0)) {
    last_error_ = EINVAL;
    result.error_number = last_error_;
    return result;
  }

  if (!connected() && !connect()) {
    result.error_number = last_error_;
    return result;
  }

  result = send_once(message, message_size, reply_data, reply_size);
  if (result.sent) {
    return result;
  }
  disconnect();

  if (retry != RetryPolicy::ReconnectOnce) {
    return result;
  }
  if (!connect()) {
    result.error_number = last_error_;
    return result;
  }

  SendResult retried = send_once(message, message_size, reply_data, reply_size);
  retried.attempts += result.attempts;
  if (!retried.sent) {
    disconnect();
  }
  return retried;
}

SendResult NamedClient::send_once(const void* message,
                                  std::size_t message_size, void* reply_data,
                                  std::size_t reply_size) noexcept {
  SendResult result;
  result.attempts = 1;
#if defined(__QNXNTO__)
  const std::uint64_t timeout_ns = kSendTimeoutNs;
  if (TimerTimeout(CLOCK_MONOTONIC,
                   _NTO_TIMEOUT_SEND | _NTO_TIMEOUT_REPLY, nullptr,
                   &timeout_ns, nullptr) == -1) {
    last_error_ = errno;
    result.error_number = last_error_;
    return result;
  }
  const long reply_status = MsgSend(connection_id_, message, message_size,
                                    reply_data, reply_size);
  if (reply_status == -1) {
    last_error_ = errno;
    result.error_number = last_error_;
    return result;
  }
  last_error_ = 0;
  result.sent = true;
  result.reply_status = reply_status;
  return result;
#else
  (void)message;
  (void)message_size;
  (void)reply_data;
  (void)reply_size;
  last_error_ = ENOTSUP;
  result.error_number = last_error_;
  return result;
#endif
}

}  // namespace ipc
}  // namespace quark
