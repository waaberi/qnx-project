#include "quark/assistant/llama_client.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "nlohmann/json.hpp"
#include "quark/assistant/response_normalizer.h"

namespace quark {
namespace assistant {
namespace {

class Socket {
 public:
  explicit Socket(int descriptor = -1) : descriptor_(descriptor) {}
  ~Socket() { if (descriptor_ >= 0) ::close(descriptor_); }
  Socket(const Socket&) = delete;
  Socket& operator=(const Socket&) = delete;
  Socket(Socket&& other) noexcept : descriptor_(other.descriptor_) { other.descriptor_ = -1; }
  Socket& operator=(Socket&& other) noexcept {
    if (this != &other) {
      if (descriptor_ >= 0) ::close(descriptor_);
      descriptor_ = other.descriptor_;
      other.descriptor_ = -1;
    }
    return *this;
  }
  int get() const noexcept { return descriptor_; }
 private:
  int descriptor_;
};

bool send_all(int descriptor, const std::string& data) {
  std::size_t offset = 0;
  while (offset < data.size()) {
    const ssize_t sent = ::send(descriptor, data.data() + offset,
                                data.size() - offset, 0);
    if (sent > 0) offset += static_cast<std::size_t>(sent);
    else if (sent < 0 && errno == EINTR) continue;
    else return false;
  }
  return true;
}

bool wait_before_retry(const std::function<bool()>& cancelled,
                       std::chrono::steady_clock::time_point deadline) {
  const auto retry_at = std::min(
      deadline, std::chrono::steady_clock::now() + std::chrono::milliseconds(250));
  while (!cancelled() && std::chrono::steady_clock::now() < retry_at) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  return !cancelled() && std::chrono::steady_clock::now() < deadline;
}

}  // namespace

LlamaClient::LlamaClient(std::string host, unsigned short port)
    : host_(std::move(host)), port_(port) {}

bool LlamaClient::complete(const std::string& prompt, std::string& response,
                           const std::function<bool()>& cancelled,
                           std::string& error) const {
  nlohmann::json request;
  request["model"] = "local";
  request["stream"] = false;
  request["temperature"] = 0.2;
  request["max_tokens"] = 32;
  request["messages"] = nlohmann::json::array({
      {{"role", "system"}, {"content", "You are Quark, a very small local assistant. Answer in no more than two short sentences."}},
      {{"role", "user"}, {"content", prompt}},
  });
  const std::string payload = request.dump();
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(45);

  while (!cancelled() && std::chrono::steady_clock::now() < deadline) {
    addrinfo hints{};
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* addresses = nullptr;
    const std::string port = std::to_string(port_);
    if (::getaddrinfo(host_.c_str(), port.c_str(), &hints, &addresses) != 0) {
      error = "cannot resolve llama-server";
      if (wait_before_retry(cancelled, deadline)) continue;
      break;
    }
    Socket connection;
    int connected = -1;
    for (addrinfo* address = addresses; address != nullptr;
         address = address->ai_next) {
      Socket candidate(::socket(address->ai_family, address->ai_socktype,
                                address->ai_protocol));
      if (candidate.get() >= 0 &&
          ::connect(candidate.get(), address->ai_addr, address->ai_addrlen) ==
              0) {
        connected = ::dup(candidate.get());
        break;
      }
    }
    ::freeaddrinfo(addresses);
    connection = Socket(connected);
    if (connection.get() < 0) {
      error = "cannot connect to llama-server";
      if (wait_before_retry(cancelled, deadline)) continue;
      break;
    }

    timeval timeout{};
    timeout.tv_usec = 200000;
    (void)::setsockopt(connection.get(), SOL_SOCKET, SO_RCVTIMEO, &timeout,
                       sizeof(timeout));
    std::ostringstream wire;
    wire << "POST /v1/chat/completions HTTP/1.1\r\nHost: " << host_
         << "\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: "
         << payload.size() << "\r\n\r\n" << payload;
    if (!send_all(connection.get(), wire.str())) {
      error = "llama request send failed";
      if (wait_before_retry(cancelled, deadline)) continue;
      break;
    }

    std::string received;
    std::vector<char> buffer(4096);
    while (!cancelled() && std::chrono::steady_clock::now() < deadline) {
      const ssize_t count =
          ::recv(connection.get(), buffer.data(), buffer.size(), 0);
      if (count > 0) {
        received.append(buffer.data(), static_cast<std::size_t>(count));
      } else if (count == 0) {
        break;
      } else if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
        continue;
      } else {
        error = "llama response receive failed";
        return false;
      }
    }
    if (cancelled()) {
      error = "generation cancelled";
      return false;
    }
    std::string body;
    int status_code = 0;
    if (parse_http_response(received, body, status_code, error)) {
      return parse_chat_completion(body, response, error);
    }
    if (status_code == 503 && wait_before_retry(cancelled, deadline)) {
      continue;
    }
    return false;
  }
  error = cancelled() ? "generation cancelled"
                      : "llama-server unavailable after 45 seconds";
  return false;
}

bool LlamaClient::parse_http_response(const std::string& message,
                                      std::string& body, int& status_code,
                                      std::string& error) {
  status_code = 0;
  const std::size_t header_end = message.find("\r\n\r\n");
  if (header_end == std::string::npos) {
    error = "incomplete HTTP response";
    return false;
  }
  const std::size_t first_space = message.find(' ');
  if (first_space == std::string::npos || first_space + 4 > message.size()) {
    error = "invalid llama-server HTTP response";
    return false;
  }
  const std::string status = message.substr(first_space + 1, 3);
  if (status.find_first_not_of("0123456789") != std::string::npos) {
    error = "invalid llama-server HTTP status";
    return false;
  }
  status_code = std::stoi(status);
  body = message.substr(header_end + 4);
  if (status_code != 200) {
    error = "llama-server HTTP " + std::to_string(status_code);
    return false;
  }
  return true;
}

bool LlamaClient::parse_chat_completion(const std::string& value,
                                        std::string& response,
                                        std::string& error) {
  try {
    const nlohmann::json json = nlohmann::json::parse(value);
    if (!json.contains("choices") || json["choices"].empty()) {
      error = "llama response contains no choice";
      return false;
    }
    const std::string content = json["choices"][0]["message"]["content"].get<std::string>();
    response = normalize_response(content);
    if (response.empty()) { error = "llama response is empty"; return false; }
    return true;
  } catch (const std::exception& exception) {
    error = exception.what();
    return false;
  }
}

}  // namespace assistant
}  // namespace quark
