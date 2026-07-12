#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "quark/types.h"

namespace quark {
namespace ipc {

constexpr std::uint16_t kProtocolVersion = 1;
constexpr std::size_t kMaxAssistantBytes = 480;
constexpr std::size_t kTextFieldBytes = 512;
constexpr const char* kAudioEndpoint = "quark/audio";
constexpr const char* kSupervisorEndpoint = "quark/supervisor";

enum class AudioCommand : std::uint16_t {
  SpeakText = 1,
  SetSafetyState = 2,
  CancelConversation = 3,
  Ping = 4,
};

enum class SupervisorCommand : std::uint16_t {
  CoreHello = 1,
  CoreHeartbeat = 2,
  AttentionStateChanged = 3,
  AudioReady = 4,
};

enum HealthFlag : std::uint32_t {
  Calibrating = 1U << 0U,
  FreshCameraData = 1U << 1U,
  SafetyLoopProgress = 1U << 2U,
  ExplicitMonitorFailure = 1U << 3U,
};

enum AudioStatusFlag : std::uint16_t {
  ConversationActive = 1U << 0U,
};

enum class ReplyStatus : std::int32_t {
  Ok = 0,
  InvalidVersion = 1,
  InvalidCommand = 2,
  InvalidPayload = 3,
  StaleEpoch = 4,
  InternalError = 5,
};

struct AudioControlMessage {
  std::uint16_t protocol_version{kProtocolVersion};
  AudioCommand command{AudioCommand::Ping};
  AttentionState attention_state{AttentionState::MonitorUnavailable};
  std::uint8_t reserved0[3]{};
  std::uint64_t safety_epoch{0};
  GenerationId generation_id{0};
  std::uint16_t text_length{0};
  std::uint8_t reserved1[6]{};
  char text[kTextFieldBytes]{};
};

struct AudioReply {
  std::uint16_t protocol_version{kProtocolVersion};
  std::uint16_t status_flags{0};
  ReplyStatus status{ReplyStatus::Ok};
  std::uint64_t applied_safety_epoch{0};
  GenerationId generation_id{0};
};

struct SupervisorMessage {
  std::uint16_t protocol_version{kProtocolVersion};
  SupervisorCommand command{SupervisorCommand::CoreHeartbeat};
  BootId boot_id{0};
  std::uint64_t sequence{0};
  MonotonicNs send_timestamp_ns{0};
  MonotonicNs transition_timestamp_ns{0};
  AttentionState attention_state{AttentionState::MonitorUnavailable};
  std::uint8_t reserved0[3]{};
  std::uint32_t health_flags{0};
};

struct SupervisorReply {
  std::uint16_t protocol_version{kProtocolVersion};
  std::uint16_t reserved{0};
  ReplyStatus status{ReplyStatus::Ok};
  std::uint64_t applied_safety_epoch{0};
};

bool is_valid_utf8(const char* data, std::size_t size) noexcept;
bool validate_audio_message(const AudioControlMessage& message,
                            std::string* error = nullptr) noexcept;
bool validate_supervisor_message(const SupervisorMessage& message,
                                 std::string* error = nullptr) noexcept;

}  // namespace ipc
}  // namespace quark

static_assert(sizeof(quark::ipc::AudioControlMessage) == 544,
              "AudioControlMessage wire size changed");
static_assert(sizeof(quark::ipc::SupervisorMessage) == 48,
              "SupervisorMessage wire size changed");
