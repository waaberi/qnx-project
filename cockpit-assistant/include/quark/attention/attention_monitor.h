#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "quark/attention/tflite_attention_runtime.h"
#include "quark/camera/camera_capture.h"
#include "quark/types.h"

namespace quark {
namespace attention {

constexpr int kAttentionSafetyPriority = 30;
constexpr int kAttentionInferencePriority = 24;
constexpr MonotonicNs kAttentionHeartbeatPeriodNs = 250000000ULL;

struct AttentionMonitorOptions {
  AttentionModelPaths models;
};

struct AttentionMonitorStatus {
  AttentionSnapshot snapshot{};
  BootId boot_id{0};
  bool running{false};
  bool calibrating{true};
  bool fresh_camera_data{false};
  bool safety_loop_progress{false};
  bool inference_ready{false};
  bool inference_priority_established{false};
  bool safety_priority_established{false};
  bool supervisor_ipc_healthy{false};
  bool explicit_monitor_failure{false};
  std::uint64_t submitted_frames{0};
  std::uint64_t inferred_frames{0};
  std::uint64_t successful_inferences{0};
  std::uint64_t no_face_inferences{0};
  std::uint64_t landmark_presence_rejections{0};
  std::uint64_t invalid_landmark_inferences{0};
  std::uint64_t safety_iterations{0};
  std::uint64_t heartbeats_sent{0};
  std::size_t calibration_samples{0};
  AttentionInferenceStatus last_inference_status{
      AttentionInferenceStatus::NotInitialized};
  float last_face_confidence{0.0F};
  float last_landmark_presence{0.0F};
  float last_left_ear{0.0F};
  float last_right_ear{0.0F};
  float last_horizontal_pose{0.0F};
  float last_vertical_pose{0.0F};
  std::string error;
};

// Parses the supervisor-provided decimal boot ID. Zero, signs, whitespace,
// overflow, and trailing characters are rejected.
bool parse_quark_boot_id(const char* value, BootId& boot_id) noexcept;

// Coordinates the real-time attention path. The inference worker owns the
// TensorFlow Lite interpreters and discards queued stale frames. The independent
// safety worker owns AttentionEvaluator and all supervisor IPC.
class AttentionMonitor {
 public:
  explicit AttentionMonitor(AttentionMonitorOptions options);
  ~AttentionMonitor();

  AttentionMonitor(const AttentionMonitor&) = delete;
  AttentionMonitor& operator=(const AttentionMonitor&) = delete;
  AttentionMonitor(AttentionMonitor&&) = delete;
  AttentionMonitor& operator=(AttentionMonitor&&) = delete;

  // Starts automatic calibration. A false return means the monitor has already
  // failed closed; status() contains the exact initialization failure.
  bool start();
  void stop() noexcept;

  // Ownership is transferred into a bounded one-frame mailbox. Publishing a
  // newer frame always replaces work that inference has not started.
  bool submit_frame(camera::RgbaFrame frame);

  // Camera errors are safety failures, not an absence-of-face observation.
  void report_camera_failure(std::string error);

  // Safe to call from the UI thread. The priority-30 worker performs the reset
  // and immediately publishes MONITOR_UNAVAILABLE if the prior state differed.
  void request_recalibration() noexcept;

  AttentionMonitorStatus status() const;
  AttentionSnapshot snapshot() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace attention
}  // namespace quark
