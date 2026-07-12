#pragma once

#include <functional>
#include <string>

namespace quark {
namespace assistant {

class LlamaClient {
 public:
  LlamaClient(std::string host = "127.0.0.1", unsigned short port = 8080);

  bool complete(const std::string& prompt, std::string& response,
                const std::function<bool()>& cancelled,
                std::string& error) const;

  static bool parse_chat_completion(const std::string& json,
                                    std::string& response,
                                    std::string& error);
  static bool parse_http_response(const std::string& message,
                                  std::string& body, int& status_code,
                                  std::string& error);

 private:
  std::string host_;
  unsigned short port_;
};

}  // namespace assistant
}  // namespace quark
