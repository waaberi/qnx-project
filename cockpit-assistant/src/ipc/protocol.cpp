#include "quark/ipc/protocol.h"

#include <cstring>

namespace quark {

const char* to_string(AttentionState state) noexcept {
  switch (state) {
    case AttentionState::Focused:
      return "FOCUSED";
    case AttentionState::NotFocused:
      return "NOT_FOCUSED";
    case AttentionState::MonitorUnavailable:
      return "MONITOR_UNAVAILABLE";
  }
  return "MONITOR_UNAVAILABLE";
}

namespace ipc {
namespace {

bool valid_attention_state(AttentionState state) noexcept {
  return state == AttentionState::Focused ||
         state == AttentionState::NotFocused ||
         state == AttentionState::MonitorUnavailable;
}

void set_error(std::string* error, const char* value) noexcept {
  if (error != nullptr) {
    try {
      *error = value;
    } catch (...) {
      // Validation is used on safety IPC paths and must remain noexcept.
    }
  }
}

}  // namespace

bool is_valid_utf8(const char* data, std::size_t size) noexcept {
  if (data == nullptr && size != 0) {
    return false;
  }

  std::size_t i = 0;
  while (i < size) {
    const auto first = static_cast<unsigned char>(data[i]);
    if (first <= 0x7FU) {
      ++i;
      continue;
    }

    std::size_t continuation_count = 0;
    std::uint32_t code_point = 0;
    if (first >= 0xC2U && first <= 0xDFU) {
      continuation_count = 1;
      code_point = first & 0x1FU;
    } else if (first >= 0xE0U && first <= 0xEFU) {
      continuation_count = 2;
      code_point = first & 0x0FU;
    } else if (first >= 0xF0U && first <= 0xF4U) {
      continuation_count = 3;
      code_point = first & 0x07U;
    } else {
      return false;
    }
    if (i + continuation_count >= size) {
      return false;
    }
    for (std::size_t j = 1; j <= continuation_count; ++j) {
      const auto next = static_cast<unsigned char>(data[i + j]);
      if ((next & 0xC0U) != 0x80U) {
        return false;
      }
      code_point = (code_point << 6U) | (next & 0x3FU);
    }
    if ((continuation_count == 2 && code_point < 0x800U) ||
        (continuation_count == 3 && code_point < 0x10000U) ||
        code_point > 0x10FFFFU ||
        (code_point >= 0xD800U && code_point <= 0xDFFFU)) {
      return false;
    }
    i += continuation_count + 1;
  }
  return true;
}

bool validate_audio_message(const AudioControlMessage& message,
                            std::string* error) noexcept {
  if (message.protocol_version != kProtocolVersion) {
    set_error(error, "unsupported protocol version");
    return false;
  }
  if (message.command < AudioCommand::SpeakText ||
      message.command > AudioCommand::Ping) {
    set_error(error, "unknown audio command");
    return false;
  }
  if (message.command == AudioCommand::SetSafetyState &&
      !valid_attention_state(message.attention_state)) {
    set_error(error, "invalid attention state");
    return false;
  }
  if (message.command == AudioCommand::SpeakText) {
    if (message.text_length > kMaxAssistantBytes ||
        message.text_length > kTextFieldBytes) {
      set_error(error, "assistant text exceeds wire limit");
      return false;
    }
    if (!is_valid_utf8(message.text, message.text_length)) {
      set_error(error, "assistant text is not valid UTF-8");
      return false;
    }
  } else if (message.text_length != 0) {
    set_error(error, "control message contains unexpected text");
    return false;
  }
  return true;
}

bool validate_supervisor_message(const SupervisorMessage& message,
                                 std::string* error) noexcept {
  if (message.protocol_version != kProtocolVersion) {
    set_error(error, "unsupported protocol version");
    return false;
  }
  if (message.command < SupervisorCommand::CoreHello ||
      message.command > SupervisorCommand::AudioReady) {
    set_error(error, "unknown supervisor command");
    return false;
  }
  if (message.command != SupervisorCommand::AudioReady && message.boot_id == 0) {
    set_error(error, "core message has no boot id");
    return false;
  }
  if ((message.command == SupervisorCommand::CoreHeartbeat ||
       message.command == SupervisorCommand::AttentionStateChanged) &&
      !valid_attention_state(message.attention_state)) {
    set_error(error, "invalid attention state");
    return false;
  }
  return true;
}

}  // namespace ipc
}  // namespace quark
