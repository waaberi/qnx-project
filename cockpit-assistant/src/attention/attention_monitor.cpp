#include "quark/attention/attention_monitor.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <limits>
#include <mutex>
#include <new>
#include <pthread.h>
#include <sched.h>
#include <thread>
#include <utility>

#include "quark/attention/attention_evaluator.h"
#include "quark/ipc/protocol.h"
#include "quark/ipc/transport.h"
#include "quark/latest_value.h"

namespace quark {
namespace attention {
namespace {

constexpr auto kSafetyPollPeriod = std::chrono::milliseconds(10);
constexpr auto kHelloRetryPeriod = std::chrono::milliseconds(50);
constexpr auto kInferencePeriod = std::chrono::milliseconds(100);

MonotonicNs to_nanoseconds(MonotonicTime time) noexcept {
  const auto count = std::chrono::duration_cast<std::chrono::nanoseconds>(
                         time.time_since_epoch())
                         .count();
  return count > 0 ? static_cast<MonotonicNs>(count) : 0;
}

MonotonicTime from_nanoseconds(MonotonicNs value) noexcept {
  return MonotonicTime(std::chrono::duration_cast<MonotonicClock::duration>(
      std::chrono::nanoseconds(value)));
}

bool set_realtime_priority(int priority) noexcept {
  sched_param parameters{};
  parameters.sched_priority = priority;
  return ::pthread_setschedparam(::pthread_self(), SCHED_RR, &parameters) == 0;
}

bool valid_frame(const camera::RgbaFrame& frame) noexcept {
  if (frame.width <= 0 || frame.height <= 0) {
    return false;
  }
  const auto width = static_cast<std::size_t>(frame.width);
  const auto height = static_cast<std::size_t>(frame.height);
  if (width > std::numeric_limits<std::size_t>::max() / height ||
      width * height > std::numeric_limits<std::size_t>::max() / 4U) {
    return false;
  }
  return frame.pixels.size() >= width * height * 4U;
}

bool valid_supervisor_reply(const ipc::SendResult& sent,
                            const ipc::SupervisorReply& reply) noexcept {
  return sent.sent && sent.reply_status == 0 &&
         reply.protocol_version == ipc::kProtocolVersion &&
         reply.status == ipc::ReplyStatus::Ok;
}

}  // namespace

bool parse_quark_boot_id(const char* value, BootId& boot_id) noexcept {
  boot_id = 0;
  if (value == nullptr || value[0] == '\0') {
    return false;
  }
  BootId parsed = 0;
  for (const unsigned char* cursor =
           reinterpret_cast<const unsigned char*>(value);
       *cursor != '\0'; ++cursor) {
    if (*cursor < static_cast<unsigned char>('0') ||
        *cursor > static_cast<unsigned char>('9')) {
      return false;
    }
    const BootId digit = static_cast<BootId>(*cursor - '0');
    if (parsed > (std::numeric_limits<BootId>::max() - digit) / 10U) {
      return false;
    }
    parsed = parsed * 10U + digit;
  }
  if (parsed == 0) {
    return false;
  }
  boot_id = parsed;
  return true;
}

class AttentionMonitor::Impl {
 public:
  explicit Impl(AttentionMonitorOptions options)
      : options_(std::move(options)), runtime_(options_.models) {
    status_.snapshot.state = AttentionState::MonitorUnavailable;
  }

  ~Impl() { stop(); }

  bool start() {
    std::unique_lock<std::mutex> lifecycle_lock(lifecycle_mutex_);
    if (started_) {
      return healthy_start_locked();
    }

    BootId parsed_boot_id = 0;
    if (!parse_quark_boot_id(std::getenv("QUARK_BOOT_ID"), parsed_boot_id)) {
      std::lock_guard<std::mutex> lock(status_mutex_);
      latch_failure_locked("QUARK_BOOT_ID is missing or invalid");
      return false;
    }

    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_ = AttentionMonitorStatus{};
      status_.boot_id = parsed_boot_id;
      status_.snapshot.state = AttentionState::MonitorUnavailable;
      status_.running = true;
      status_.calibrating = true;
    }
    stop_requested_.store(false, std::memory_order_release);
    inference_initialized_ = false;
    safety_initialized_ = false;
    started_ = true;

    try {
      inference_thread_ = std::thread(&Impl::inference_loop, this);
      safety_thread_ = std::thread(&Impl::safety_loop, this);
    } catch (const std::exception& exception) {
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        latch_failure_locked(std::string("attention thread creation failed: ") +
                             exception.what());
      }
      lifecycle_lock.unlock();
      stop();
      return false;
    } catch (...) {
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        latch_failure_locked("attention thread creation failed");
      }
      lifecycle_lock.unlock();
      stop();
      return false;
    }

    initialized_condition_.wait(lifecycle_lock, [&] {
      return inference_initialized_ && safety_initialized_;
    });
    return healthy_start_locked();
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
      if (!started_) {
        return;
      }
      stop_requested_.store(true, std::memory_order_release);
    }
    work_condition_.notify_all();
    if (inference_thread_.joinable()) {
      inference_thread_.join();
    }
    if (safety_thread_.joinable()) {
      safety_thread_.join();
    }
    {
      std::lock_guard<std::mutex> lifecycle_lock(lifecycle_mutex_);
      started_ = false;
    }
    std::lock_guard<std::mutex> lock(status_mutex_);
    status_.running = false;
    status_.safety_loop_progress = false;
  }

  bool submit_frame(camera::RgbaFrame frame) {
    if (!valid_frame(frame)) {
      report_camera_failure("camera supplied an invalid RGBA frame");
      return false;
    }
    if (frame.timestamp_ns == 0) {
      frame.timestamp_ns = to_nanoseconds(MonotonicClock::now());
    }
    std::shared_ptr<const camera::RgbaFrame> published;
    try {
      published = std::make_shared<const camera::RgbaFrame>(std::move(frame));
    } catch (...) {
      report_camera_failure("camera frame allocation failed");
      return false;
    }
    {
      std::lock_guard<std::mutex> signal_lock(work_mutex_);
      frames_.publish(std::move(published));
    }
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      ++status_.submitted_frames;
      last_frame_submission_ns_ = to_nanoseconds(MonotonicClock::now());
    }
    work_condition_.notify_all();
    return true;
  }

  void report_camera_failure(std::string error) {
    if (error.empty()) {
      error = "camera failure";
    }
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      latch_failure_locked(std::move(error));
    }
    work_condition_.notify_all();
  }

  void request_recalibration() noexcept {
    recalibration_generation_.fetch_add(1, std::memory_order_release);
    work_condition_.notify_all();
  }

  AttentionMonitorStatus status() const {
    std::lock_guard<std::mutex> lock(status_mutex_);
    AttentionMonitorStatus value = status_;
    const MonotonicNs now_ns = to_nanoseconds(MonotonicClock::now());
    value.fresh_camera_data =
        !value.explicit_monitor_failure && last_frame_submission_ns_ != 0 &&
        now_ns >= last_frame_submission_ns_ &&
        now_ns - last_frame_submission_ns_ <=
            static_cast<MonotonicNs>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    AttentionEvaluator::kStaleResultDuration)
                    .count());
    value.safety_loop_progress =
        value.running && last_safety_progress_ns_ != 0 &&
        now_ns >= last_safety_progress_ns_ &&
        now_ns - last_safety_progress_ns_ <= kAttentionHeartbeatPeriodNs;
    return value;
  }

  AttentionSnapshot snapshot() const {
    std::lock_guard<std::mutex> lock(status_mutex_);
    return status_.snapshot;
  }

 private:
  bool healthy_start_locked() const {
    std::lock_guard<std::mutex> lock(status_mutex_);
    return status_.running && status_.inference_ready &&
           status_.inference_priority_established &&
           status_.safety_priority_established &&
           status_.supervisor_ipc_healthy &&
           !status_.explicit_monitor_failure;
  }

  void latch_failure_locked(std::string error) {
    status_.explicit_monitor_failure = true;
    status_.snapshot.state = AttentionState::MonitorUnavailable;
    status_.calibrating = false;
    status_.fresh_camera_data = false;
    if (status_.error.empty()) {
      status_.error = std::move(error);
    }
  }

  void finish_inference_initialization() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    inference_initialized_ = true;
    initialized_condition_.notify_all();
  }

  void finish_safety_initialization() {
    std::lock_guard<std::mutex> lock(lifecycle_mutex_);
    safety_initialized_ = true;
    initialized_condition_.notify_all();
  }

  void inference_loop() noexcept {
    const bool priority_established =
        set_realtime_priority(kAttentionInferencePriority);
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_.inference_priority_established = priority_established;
      if (!priority_established) {
        latch_failure_locked(
            "cannot establish attention inference SCHED_RR priority 24");
      }
    }
    if (!priority_established) {
      finish_inference_initialization();
      work_condition_.notify_all();
      return;
    }

    std::string initialization_error;
    AttentionInferenceStatus initialized = AttentionInferenceStatus::NotInitialized;
    try {
      initialized = runtime_.initialize(&initialization_error);
    } catch (const std::exception& exception) {
      initialization_error = exception.what();
    } catch (...) {
      initialization_error = "unknown TensorFlow Lite initialization error";
    }
    const bool runtime_ready = initialized == AttentionInferenceStatus::Success &&
                               runtime_.ready();
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_.inference_ready = runtime_ready;
      if (!runtime_ready) {
        latch_failure_locked(initialization_error.empty()
                                 ? "attention model initialization failed"
                                 : std::move(initialization_error));
      }
    }
    finish_inference_initialization();
    work_condition_.notify_all();
    if (!runtime_ready) {
      return;
    }

    std::uint64_t observed_frame_sequence = 0;
    while (!stop_requested_.load(std::memory_order_acquire)) {
      std::shared_ptr<const camera::RgbaFrame> frame;
      {
        std::unique_lock<std::mutex> lock(work_mutex_);
        work_condition_.wait(lock, [&] {
          return stop_requested_.load(std::memory_order_acquire) ||
                 frames_.sequence() != observed_frame_sequence;
        });
        if (stop_requested_.load(std::memory_order_acquire)) {
          break;
        }
        if (!frames_.take_if_new(observed_frame_sequence, frame) || !frame) {
          continue;
        }
      }

      AttentionInferenceResult result;
      try {
        const MonotonicTime timestamp = from_nanoseconds(frame->timestamp_ns);
        const RgbaFrameView view{frame->pixels.data(), frame->width,
                                 frame->height,
                                 static_cast<std::size_t>(frame->width) * 4U};
        result = runtime_.process_rgba(view, frame->frame_id, timestamp);
      } catch (const std::exception& exception) {
        result.status = AttentionInferenceStatus::LandmarkInferenceFailed;
        result.measurement.timestamp = from_nanoseconds(frame->timestamp_ns);
        result.measurement.frame_id = frame->frame_id;
        result.error = exception.what();
      } catch (...) {
        result.status = AttentionInferenceStatus::LandmarkInferenceFailed;
        result.measurement.timestamp = from_nanoseconds(frame->timestamp_ns);
        result.measurement.frame_id = frame->frame_id;
        result.error = "unknown attention inference error";
      }
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        ++status_.inferred_frames;
        status_.last_inference_status = result.status;
        switch (result.status) {
          case AttentionInferenceStatus::Success:
            ++status_.successful_inferences;
            break;
          case AttentionInferenceStatus::NoFace:
            ++status_.no_face_inferences;
            break;
          case AttentionInferenceStatus::LandmarkPresenceRejected:
            ++status_.landmark_presence_rejections;
            break;
          case AttentionInferenceStatus::InvalidLandmarks:
            ++status_.invalid_landmark_inferences;
            break;
          default:
            break;
        }
        status_.last_face_confidence =
            static_cast<float>(result.measurement.face_confidence);
        status_.last_landmark_presence = result.landmark_presence;
        status_.last_left_ear =
            static_cast<float>(result.measurement.left_ear);
        status_.last_right_ear =
            static_cast<float>(result.measurement.right_ear);
        status_.last_horizontal_pose =
            static_cast<float>(result.measurement.horizontal_pose);
        status_.last_vertical_pose =
            static_cast<float>(result.measurement.vertical_pose);
      }
      {
        std::lock_guard<std::mutex> lock(work_mutex_);
        results_.publish(std::move(result));
      }
      work_condition_.notify_all();

      // Cap inference at ten results per second. This is ample for monotonic
      // safety timers and leaves bounded CPU capacity for STT and the LLM.
      const MonotonicTime next_inference =
          MonotonicClock::now() + kInferencePeriod;
      std::unique_lock<std::mutex> lock(work_mutex_);
      work_condition_.wait_until(lock, next_inference, [&] {
        return stop_requested_.load(std::memory_order_acquire);
      });
    }
  }

  std::uint32_t health_flags(MonotonicTime now,
                             const AttentionEvaluator& evaluator) const {
    const MonotonicNs now_ns = to_nanoseconds(now);
    std::lock_guard<std::mutex> lock(status_mutex_);
    std::uint32_t flags = 0;
    const bool fresh = last_frame_submission_ns_ != 0 &&
                       now_ns >= last_frame_submission_ns_ &&
                       now_ns - last_frame_submission_ns_ <=
                           static_cast<MonotonicNs>(
                               std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   AttentionEvaluator::kStaleResultDuration)
                                   .count());
    if (!evaluator.calibrated() && !status_.explicit_monitor_failure) {
      flags |= ipc::Calibrating;
    }
    if (fresh) {
      flags |= ipc::FreshCameraData;
    }
    if (last_safety_progress_ns_ != 0 && now_ns >= last_safety_progress_ns_ &&
        now_ns - last_safety_progress_ns_ <= kAttentionHeartbeatPeriodNs) {
      flags |= ipc::SafetyLoopProgress;
    }
    if (status_.explicit_monitor_failure) {
      flags |= ipc::ExplicitMonitorFailure;
    }
    return flags;
  }

  bool send_message(ipc::NamedClient& client, ipc::SupervisorCommand command,
                    AttentionState state, MonotonicTime now,
                    MonotonicTime transition_time,
                    const AttentionEvaluator& evaluator) {
    ipc::SupervisorMessage message;
    message.command = command;
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      message.boot_id = status_.boot_id;
    }
    message.sequence = ++supervisor_sequence_;
    message.send_timestamp_ns = to_nanoseconds(now);
    message.transition_timestamp_ns =
        command == ipc::SupervisorCommand::AttentionStateChanged
            ? to_nanoseconds(transition_time)
            : 0;
    message.attention_state = state;
    message.health_flags = health_flags(now, evaluator);
    ipc::SupervisorReply reply;
    const ipc::SendResult sent = client.send(
        message, reply, ipc::RetryPolicy::NoRetry);
    const bool succeeded = valid_supervisor_reply(sent, reply);
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_.supervisor_ipc_healthy = succeeded;
      if (succeeded && command == ipc::SupervisorCommand::CoreHeartbeat) {
        ++status_.heartbeats_sent;
      }
      if (!succeeded) {
        latch_failure_locked("supervisor IPC send or acknowledgement failed");
      }
    }
    return succeeded;
  }

  void apply_evaluation(const AttentionEvaluation& evaluation,
                        const AttentionEvaluator& evaluator) {
    std::lock_guard<std::mutex> lock(status_mutex_);
    status_.snapshot = evaluation.snapshot;
    status_.calibration_samples = evaluator.calibration_sample_count();
    status_.calibrating =
        !status_.explicit_monitor_failure && !evaluator.calibrated();
  }

  void safety_loop() noexcept {
    const bool priority_established =
        set_realtime_priority(kAttentionSafetyPriority);
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_.safety_priority_established = priority_established;
      if (!priority_established) {
        latch_failure_locked(
            "cannot establish attention safety SCHED_RR priority 30");
      }
    }
    if (!priority_established) {
      finish_safety_initialization();
      return;
    }

    // CORE_HELLO is not sent until the model worker has completed its own
    // initialization and priority check.
    {
      std::unique_lock<std::mutex> lock(lifecycle_mutex_);
      initialized_condition_.wait(lock, [&] {
        return inference_initialized_ ||
               stop_requested_.load(std::memory_order_acquire);
      });
    }
    if (stop_requested_.load(std::memory_order_acquire)) {
      finish_safety_initialization();
      return;
    }

    AttentionEvaluator evaluator;
    AttentionEvaluation evaluation =
        evaluator.begin_calibration(MonotonicClock::now());
    apply_evaluation(evaluation, evaluator);

    ipc::NamedClient supervisor(ipc::kSupervisorEndpoint);
    MonotonicTime initial_send_time = MonotonicClock::now();
    bool hello_sent = send_message(
        supervisor, ipc::SupervisorCommand::CoreHello, evaluator.state(),
        initial_send_time, MonotonicTime{}, evaluator);
    auto next_hello = initial_send_time + kHelloRetryPeriod;
    auto next_heartbeat = initial_send_time +
                          std::chrono::nanoseconds(kAttentionHeartbeatPeriodNs);
    finish_safety_initialization();
    std::uint64_t observed_result_sequence = 0;
    std::uint64_t observed_recalibration = 0;
    bool pending_transition = false;
    AttentionState pending_state = AttentionState::MonitorUnavailable;
    MonotonicTime pending_transition_time{};
    bool explicit_failure_reported = false;

    while (!stop_requested_.load(std::memory_order_acquire)) {
      MonotonicTime now = MonotonicClock::now();
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        ++status_.safety_iterations;
        last_safety_progress_ns_ = to_nanoseconds(now);
      }

      if (!hello_sent && now >= next_hello) {
        hello_sent = send_message(supervisor, ipc::SupervisorCommand::CoreHello,
                                  evaluator.state(), now, MonotonicTime{},
                                  evaluator);
        next_hello = now + kHelloRetryPeriod;
        if (hello_sent) {
          next_heartbeat = now +
                           std::chrono::nanoseconds(kAttentionHeartbeatPeriodNs);
        }
      }

      const std::uint64_t requested_recalibration =
          recalibration_generation_.load(std::memory_order_acquire);
      bool have_evaluation = false;
      if (requested_recalibration != observed_recalibration) {
        observed_recalibration = requested_recalibration;
        evaluation = evaluator.begin_calibration(now);
        have_evaluation = true;
      }

      AttentionInferenceResult inference;
      {
        std::lock_guard<std::mutex> lock(work_mutex_);
        if (results_.take_if_new(observed_result_sequence, inference)) {
          if (inference.has_measurement()) {
            evaluation = evaluator.ingest(inference.measurement);
          } else {
            {
              std::lock_guard<std::mutex> status_lock(status_mutex_);
              latch_failure_locked(inference.error.empty()
                                       ? "attention inference failed"
                                       : inference.error);
            }
            evaluation = evaluator.report_monitor_failure(now);
          }
          have_evaluation = true;
        }
      }

      bool explicit_failure = false;
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        explicit_failure = status_.explicit_monitor_failure;
      }
      if (explicit_failure) {
        evaluation = evaluator.report_monitor_failure(now);
        have_evaluation = true;
      } else if (!have_evaluation) {
        evaluation = evaluator.poll(now);
        have_evaluation = true;
      }

      if (have_evaluation) {
        apply_evaluation(evaluation, evaluator);
        if (evaluation.event_emitted) {
          pending_transition = true;
          pending_state = evaluation.snapshot.state;
          pending_transition_time = evaluation.transition_time;
        }
      }
      // An initialization/camera/model/IPC fault may occur while the evaluator
      // is already MONITOR_UNAVAILABLE, so it has no ordinary state-change
      // event to emit. Still notify the supervisor immediately to end any
      // calibration grace period and apply the warning.
      if (explicit_failure && !explicit_failure_reported) {
        pending_transition = true;
        pending_state = AttentionState::MonitorUnavailable;
        pending_transition_time = now;
      }

      if (pending_transition && hello_sent) {
        if (send_message(supervisor,
                         ipc::SupervisorCommand::AttentionStateChanged,
                         pending_state, now, pending_transition_time,
                         evaluator)) {
          if (pending_state == AttentionState::MonitorUnavailable &&
              explicit_failure) {
            explicit_failure_reported = true;
          }
          pending_transition = false;
        } else {
          evaluation = evaluator.report_monitor_failure(MonotonicClock::now());
          apply_evaluation(evaluation, evaluator);
          if (evaluation.event_emitted) {
            pending_state = evaluation.snapshot.state;
            pending_transition_time = evaluation.transition_time;
          }
        }
      }

      now = MonotonicClock::now();
      if (hello_sent && now >= next_heartbeat) {
        if (!send_message(supervisor, ipc::SupervisorCommand::CoreHeartbeat,
                          evaluator.state(), now, MonotonicTime{}, evaluator)) {
          evaluation = evaluator.report_monitor_failure(MonotonicClock::now());
          apply_evaluation(evaluation, evaluator);
          if (evaluation.event_emitted) {
            pending_transition = true;
            pending_state = evaluation.snapshot.state;
            pending_transition_time = evaluation.transition_time;
          }
        }
        do {
          next_heartbeat +=
              std::chrono::nanoseconds(kAttentionHeartbeatPeriodNs);
        } while (next_heartbeat <= now);
      }

      const MonotonicTime poll_deadline = MonotonicClock::now() +
                                          kSafetyPollPeriod;
      MonotonicTime wake_deadline = poll_deadline;
      if (!hello_sent) {
        wake_deadline = std::min(wake_deadline, next_hello);
      } else {
        wake_deadline = std::min(wake_deadline, next_heartbeat);
      }
      std::unique_lock<std::mutex> lock(work_mutex_);
      work_condition_.wait_until(lock, wake_deadline, [&] {
        return stop_requested_.load(std::memory_order_acquire) ||
               results_.sequence() != observed_result_sequence ||
               recalibration_generation_.load(std::memory_order_acquire) !=
                   observed_recalibration;
      });
    }
    supervisor.disconnect();
  }

  AttentionMonitorOptions options_;
  TfliteAttentionRuntime runtime_;

  mutable std::mutex lifecycle_mutex_;
  std::condition_variable initialized_condition_;
  bool started_{false};
  bool inference_initialized_{false};
  bool safety_initialized_{false};

  mutable std::mutex status_mutex_;
  AttentionMonitorStatus status_{};
  MonotonicNs last_frame_submission_ns_{0};
  MonotonicNs last_safety_progress_ns_{0};

  std::mutex work_mutex_;
  std::condition_variable work_condition_;
  LatestValue<std::shared_ptr<const camera::RgbaFrame>> frames_;
  LatestValue<AttentionInferenceResult> results_;

  std::atomic<bool> stop_requested_{false};
  std::atomic<std::uint64_t> recalibration_generation_{0};
  std::thread inference_thread_;
  std::thread safety_thread_;
  std::uint64_t supervisor_sequence_{0};
};

AttentionMonitor::AttentionMonitor(AttentionMonitorOptions options)
    : impl_(new Impl(std::move(options))) {}

AttentionMonitor::~AttentionMonitor() = default;

bool AttentionMonitor::start() { return impl_->start(); }

void AttentionMonitor::stop() noexcept { impl_->stop(); }

bool AttentionMonitor::submit_frame(camera::RgbaFrame frame) {
  return impl_->submit_frame(std::move(frame));
}

void AttentionMonitor::report_camera_failure(std::string error) {
  impl_->report_camera_failure(std::move(error));
}

void AttentionMonitor::request_recalibration() noexcept {
  impl_->request_recalibration();
}

AttentionMonitorStatus AttentionMonitor::status() const {
  return impl_->status();
}

AttentionSnapshot AttentionMonitor::snapshot() const {
  return impl_->snapshot();
}

}  // namespace attention
}  // namespace quark
