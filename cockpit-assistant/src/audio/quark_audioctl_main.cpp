#include "quark/ipc/protocol.h"
#include "quark/ipc/transport.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s focused|not-focused|unavailable EPOCH\n",
                 argv[0]);
    return EXIT_FAILURE;
  }
  const bool speak = std::strcmp(argv[1], "speak") == 0;
  quark::AttentionState state = quark::AttentionState::MonitorUnavailable;
  if (std::strcmp(argv[1], "focused") == 0) {
    state = quark::AttentionState::Focused;
  } else if (std::strcmp(argv[1], "not-focused") == 0) {
    state = quark::AttentionState::NotFocused;
  } else if (!speak && std::strcmp(argv[1], "unavailable") != 0) {
    return EXIT_FAILURE;
  }
  char* end = nullptr;
  const unsigned long long epoch = std::strtoull(argv[2], &end, 10);
  if (end == argv[2] || *end != '\0') {
    return EXIT_FAILURE;
  }

  quark::ipc::AudioControlMessage message;
  message.command = speak ? quark::ipc::AudioCommand::SpeakText
                          : quark::ipc::AudioCommand::SetSafetyState;
  message.attention_state = state;
  message.safety_epoch = static_cast<std::uint64_t>(epoch);
  if (speak) {
    const char text[] = "Quark is ready.";
    message.generation_id = static_cast<std::uint64_t>(epoch);
    message.text_length = sizeof(text) - 1;
    std::memcpy(message.text, text, message.text_length);
  }
  quark::ipc::AudioReply reply;
  quark::ipc::NamedClient client(quark::ipc::kAudioEndpoint);
  const quark::ipc::SendResult result = client.send(message, reply);
  if (!result.sent) {
    std::fprintf(stderr, "send failed: %d\n", result.error_number);
    return EXIT_FAILURE;
  }
  std::printf("status=%d applied_epoch=%llu\n",
              static_cast<int>(reply.status),
              static_cast<unsigned long long>(reply.applied_safety_epoch));
  return reply.status == quark::ipc::ReplyStatus::Ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
