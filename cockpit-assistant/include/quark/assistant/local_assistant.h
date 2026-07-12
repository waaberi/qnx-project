#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "quark/types.h"

namespace quark {
namespace assistant {

class LocalAssistant {
 public:
  LocalAssistant();
  ~LocalAssistant();
  LocalAssistant(const LocalAssistant&) = delete;
  LocalAssistant& operator=(const LocalAssistant&) = delete;

  bool start();
  void stop() noexcept;
  GenerationId submit(std::string request);
  void cancel() noexcept;
  std::optional<AssistantResponse> take_response();
  bool busy() const noexcept;
  std::string error() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace assistant
}  // namespace quark
