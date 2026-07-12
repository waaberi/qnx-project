#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef __QNXNTO__
#include <camera/camera_api.h>
#endif

namespace quark {
namespace camera {

struct RgbaFrame {
  int width{0};
  int height{0};
  std::uint64_t frame_id{0};
  std::uint64_t timestamp_ns{0};
  std::vector<std::uint8_t> pixels;
};

class CameraCapture {
 public:
  CameraCapture() = default;
  ~CameraCapture();

  CameraCapture(const CameraCapture&) = delete;
  CameraCapture& operator=(const CameraCapture&) = delete;

  bool start(unsigned int camera_index = 0, int width = 640, int height = 480);
  void stop() noexcept;
  bool latest(std::uint64_t& observed_frame_id, RgbaFrame& frame) const;

  bool healthy() const noexcept;
  std::string error() const;

 private:
#ifdef __QNXNTO__
  static void frame_callback(camera_handle_t handle, camera_buffer_t* buffer,
                             void* argument) noexcept;
  static void status_callback(camera_handle_t handle, camera_devstatus_t status,
                              std::uint16_t extra, void* argument) noexcept;
  void consume(const camera_buffer_t& buffer) noexcept;
  bool convert(const camera_buffer_t& buffer, RgbaFrame& output) noexcept;
  void fail(const char* message, int code) noexcept;

  camera_handle_t handle_{CAMERA_HANDLE_INVALID};
#endif
  mutable std::mutex mutex_;
  RgbaFrame latest_;
  std::string error_;
  bool running_{false};
  bool healthy_{false};
};

}  // namespace camera
}  // namespace quark
