#include "quark/assistant/llama_client.h"

#include <cassert>
#include <string>

int main() {
  std::string response;
  std::string error;
  std::string body;
  int status_code = 0;
  assert(quark::assistant::LlamaClient::parse_http_response(
      "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}", body,
      status_code, error));
  assert(status_code == 200);
  assert(body == "{}");
  assert(!quark::assistant::LlamaClient::parse_http_response(
      "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n",
      body, status_code, error));
  assert(status_code == 503);
  assert(error == "llama-server HTTP 503");
  assert(quark::assistant::LlamaClient::parse_chat_completion(
      R"({"choices":[{"message":{"content":"First sentence. Second sentence! Third."}}]})",
      response, error));
  assert(response == "First sentence. Second sentence!");
  assert(!quark::assistant::LlamaClient::parse_chat_completion("{}", response, error));
  return 0;
}
