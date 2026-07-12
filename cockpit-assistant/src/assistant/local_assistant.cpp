#include "quark/assistant/local_assistant.h"

#include "quark/assistant/generation_tracker.h"
#include "quark/assistant/llama_client.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

#include <pthread.h>
#include <sched.h>

namespace quark {
namespace assistant {

struct LocalAssistant::Impl {
  mutable std::mutex mutex;
  std::condition_variable condition;
  std::thread worker;
  std::atomic<bool> running{false};
  GenerationTracker generations;
  LlamaClient client;
  std::optional<AssistantRequest> pending;
  std::optional<AssistantResponse> response;
  std::string error;

  void loop() {
    while (running.load()) {
      AssistantRequest request;
      {
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock, [&] { return !running.load() || pending.has_value(); });
        if (!running.load()) break;
        request = std::move(*pending);
        pending.reset();
      }
      std::string text;
      std::string failure;
      const bool completed = client.complete(
          request.source_text, text,
          [&] { return !running.load() || !generations.is_current(request.generation_id); },
          failure);
      if (!generations.complete_if_current(request.generation_id)) continue;
      AssistantResponse result;
      result.generation_id = request.generation_id;
      result.complete = completed;
      result.text = std::move(text);
      result.error = std::move(failure);
      std::lock_guard<std::mutex> lock(mutex);
      response = std::move(result);
      error = response->error;
    }
  }
};

LocalAssistant::LocalAssistant() : impl_(new Impl) {}
LocalAssistant::~LocalAssistant() { stop(); }

bool LocalAssistant::start() {
  if (impl_->running.exchange(true)) return true;
  impl_->worker = std::thread(&Impl::loop, impl_.get());
#ifdef __QNXNTO__
  sched_param parameters{};
  parameters.sched_priority = 10;
  if (pthread_setschedparam(impl_->worker.native_handle(), SCHED_RR, &parameters) != 0) {
    stop();
    std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->error = "cannot establish assistant SCHED_RR priority 10";
    return false;
  }
#endif
  return true;
}

void LocalAssistant::stop() noexcept {
  impl_->running.store(false);
  impl_->generations.cancel_active();
  impl_->condition.notify_all();
  if (impl_->worker.joinable()) impl_->worker.join();
}

GenerationId LocalAssistant::submit(std::string request_text) {
  const GenerationId generation = impl_->generations.begin_request();
  AssistantRequest request;
  request.generation_id = generation;
  request.source_text = std::move(request_text);
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->pending = std::move(request);
  impl_->response.reset();
  impl_->condition.notify_all();
  return generation;
}

void LocalAssistant::cancel() noexcept {
  impl_->generations.cancel_active();
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->pending.reset();
}

std::optional<AssistantResponse> LocalAssistant::take_response() {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  auto result = std::move(impl_->response);
  impl_->response.reset();
  return result;
}

bool LocalAssistant::busy() const noexcept {
  return impl_->generations.active_generation().has_value();
}

std::string LocalAssistant::error() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->error;
}

}  // namespace assistant
}  // namespace quark
