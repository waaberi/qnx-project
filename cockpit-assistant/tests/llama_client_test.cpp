#include "quark/assistant/llama_client.h"

#include <cassert>
#include <string>

int main() {
  std::string response;
  std::string error;
  assert(quark::assistant::LlamaClient::parse_chat_completion(
      R"({"choices":[{"message":{"content":"First sentence. Second sentence! Third."}}]})",
      response, error));
  assert(response == "First sentence. Second sentence!");
  assert(!quark::assistant::LlamaClient::parse_chat_completion("{}", response, error));
  return 0;
}
