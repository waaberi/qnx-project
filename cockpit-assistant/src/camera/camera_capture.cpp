#include "quark/camera/camera_capture.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <limits>

namespace quark {
namespace camera {
namespace {

std::uint8_t clamp_byte(int value) noexcept {
  return static_cast<std::uint8_t>(std::max(0, std::min(255, value)));
}

void yuv_to_rgba(std::uint8_t y, std::uint8_t u, std::uint8_t v,
                 std::uint8_t* destination) noexcept {
  const int c = std::max(0, static_cast<int>(y) - 16);
  const int d = static_cast<int>(u) - 128;
  const int e = static_cast<int>(v) - 128;
  destination[0] = clamp_byte((298 * c + 409 * e + 128) >> 8);
  destination[1] = clamp_byte((298 * c - 100 * d - 208 * e + 128) >> 8);
  destination[2] = clamp_byte((298 * c + 516 * d + 128) >> 8);
  destination[3] = 255;
}

bool dimensions_valid(std::uint32_t width, std::uint32_t height) noexcept {
  constexpr std::uint32_t kMaximumDimension = 8192;
  return width > 0 && height > 0 && width <= kMaximumDimension &&
         height <= kMaximumDimension &&
         static_cast<std::uint64_t>(width) * height <=
             std::numeric_limits<std::size_t>::max() / 4U;
}

}  // namespace

CameraCapture::~CameraCapture() { stop(); }

bool CameraCapture::start(unsigned int camera_index, int width, int height) {
#ifndef __QNXNTO__
  (void)camera_index;
  (void)width;
  (void)height;
  std::lock_guard<std::mutex> lock(mutex_);
  error_ = "QNX Camera is unavailable on this host";
  return false;
#else
  stop();
  if (width <= 0 || height <= 0) {
    fail("invalid requested camera dimensions", EINVAL);
    return false;
  }

  std::uint32_t count = 0;
  int result = camera_get_supported_cameras(0, &count, nullptr);
  if (result != CAMERA_EOK || count == 0 || camera_index >= count) {
    fail("camera_get_supported_cameras failed", result != CAMERA_EOK ? result : ENODEV);
    return false;
  }
  std::vector<camera_unit_t> units(count);
  std::uint32_t returned = count;
  result = camera_get_supported_cameras(count, &returned, units.data());
  if (result != CAMERA_EOK || camera_index >= returned) {
    fail("camera list retrieval failed", result != CAMERA_EOK ? result : ENODEV);
    return false;
  }
  result = camera_open(units[camera_index], CAMERA_MODE_RW, &handle_);
  if (result != CAMERA_EOK) {
    fail("camera_open failed", result);
    return false;
  }

  camera_frametype_t format = CAMERA_FRAMETYPE_BGR8888;
  result = camera_set_vf_property(handle_, CAMERA_IMGPROP_CREATEWINDOW, 0,
                                  CAMERA_IMGPROP_WIDTH, width,
                                  CAMERA_IMGPROP_HEIGHT, height,
                                  CAMERA_IMGPROP_FORMAT, format);
  if (result != CAMERA_EOK) {
    format = CAMERA_FRAMETYPE_NV12;
    result = camera_set_vf_property(handle_, CAMERA_IMGPROP_CREATEWINDOW, 0,
                                    CAMERA_IMGPROP_WIDTH, width,
                                    CAMERA_IMGPROP_HEIGHT, height,
                                    CAMERA_IMGPROP_FORMAT, format);
  }
  if (result != CAMERA_EOK) {
    fail("no supported Quark camera format", result);
    stop();
    return false;
  }
  result = camera_set_buffer_retrieval_mode(handle_, CAMERA_BRM_LATEST_FLUSH);
  if (result != CAMERA_EOK) {
    fail("latest-frame camera mode failed", result);
    stop();
    return false;
  }

  result = camera_start_viewfinder(handle_, &CameraCapture::frame_callback,
                                   &CameraCapture::status_callback, this);
  if (result != CAMERA_EOK) {
    fail("camera_start_viewfinder failed", result);
    stop();
    return false;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = true;
    healthy_ = true;
    error_.clear();
  }
  return true;
#endif
}

void CameraCapture::stop() noexcept {
#ifdef __QNXNTO__
  if (handle_ != CAMERA_HANDLE_INVALID) {
    (void)camera_stop_viewfinder(handle_);
    (void)camera_close(handle_);
    handle_ = CAMERA_HANDLE_INVALID;
  }
#endif
  std::lock_guard<std::mutex> lock(mutex_);
  running_ = false;
  healthy_ = false;
}

bool CameraCapture::latest(std::uint64_t& observed_frame_id,
                           RgbaFrame& frame) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (latest_.frame_id == 0 || latest_.frame_id == observed_frame_id) {
    return false;
  }
  frame = latest_;
  observed_frame_id = latest_.frame_id;
  return true;
}

bool CameraCapture::healthy() const noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  return healthy_;
}

std::string CameraCapture::error() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return error_;
}

#ifdef __QNXNTO__
void CameraCapture::frame_callback(camera_handle_t, camera_buffer_t* buffer,
                                   void* argument) noexcept {
  if (buffer != nullptr && argument != nullptr) {
    static_cast<CameraCapture*>(argument)->consume(*buffer);
  }
}

void CameraCapture::status_callback(camera_handle_t, camera_devstatus_t status,
                                    std::uint16_t, void* argument) noexcept {
  if (argument == nullptr) {
    return;
  }
  if (status == CAMERA_STATUS_DISCONNECTED ||
      status == CAMERA_STATUS_MM_ERROR ||
      status == CAMERA_STATUS_VIEWFINDER_ERROR ||
      status == CAMERA_STATUS_PHYSICAL_REMOVAL ||
      status == CAMERA_STATUS_CAMERA_UNPLUGGED) {
    static_cast<CameraCapture*>(argument)->fail("camera status failure", status);
  }
}

void CameraCapture::consume(const camera_buffer_t& buffer) noexcept {
  try {
    RgbaFrame next;
    if (!convert(buffer, next)) {
      fail("unsupported or invalid camera frame", EINVAL);
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    next.frame_id = latest_.frame_id + 1;
    next.timestamp_ns = buffer.frametimestamp > 0
                            ? static_cast<std::uint64_t>(buffer.frametimestamp) * 1000ULL
                            : 0;
    latest_ = std::move(next);
    healthy_ = true;
    error_.clear();
  } catch (...) {
    fail("camera frame allocation failed", ENOMEM);
  }
}

bool CameraCapture::convert(const camera_buffer_t& buffer,
                            RgbaFrame& output) noexcept {
  if (buffer.framebuf == nullptr) {
    return false;
  }

  if (buffer.frametype == CAMERA_FRAMETYPE_BGR8888 ||
      buffer.frametype == CAMERA_FRAMETYPE_RGB8888) {
    const camera_frame_rgb8888_t& descriptor =
        buffer.frametype == CAMERA_FRAMETYPE_BGR8888
            ? buffer.framedesc.bgr8888
            : buffer.framedesc.rgb8888;
    if (!dimensions_valid(descriptor.width, descriptor.height) ||
        descriptor.stride < descriptor.width * 4U) {
      return false;
    }
    output.width = static_cast<int>(descriptor.width);
    output.height = static_cast<int>(descriptor.height);
    output.pixels.resize(static_cast<std::size_t>(descriptor.width) *
                         descriptor.height * 4U);
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
      const std::uint8_t* source = buffer.framebuf +
                                   static_cast<std::size_t>(y) * descriptor.stride;
      std::uint8_t* destination = output.pixels.data() +
                                  static_cast<std::size_t>(y) * descriptor.width * 4U;
      for (std::uint32_t x = 0; x < descriptor.width; ++x) {
        if (buffer.frametype == CAMERA_FRAMETYPE_BGR8888) {
          destination[x * 4U] = source[x * 4U + 2U];
          destination[x * 4U + 1U] = source[x * 4U + 1U];
          destination[x * 4U + 2U] = source[x * 4U];
        } else {
          destination[x * 4U] = source[x * 4U];
          destination[x * 4U + 1U] = source[x * 4U + 1U];
          destination[x * 4U + 2U] = source[x * 4U + 2U];
        }
        destination[x * 4U + 3U] = 255;
      }
    }
    return true;
  }

  if (buffer.frametype == CAMERA_FRAMETYPE_NV12) {
    const camera_frame_nv12_t& descriptor = buffer.framedesc.nv12;
    if (!dimensions_valid(descriptor.width, descriptor.height) ||
        descriptor.stride < descriptor.width || descriptor.uv_stride < 0 ||
        static_cast<std::uint64_t>(descriptor.uv_stride) < descriptor.width ||
        descriptor.uv_offset < 0) {
      return false;
    }
    output.width = static_cast<int>(descriptor.width);
    output.height = static_cast<int>(descriptor.height);
    output.pixels.resize(static_cast<std::size_t>(descriptor.width) *
                         descriptor.height * 4U);
    const std::uint8_t* uv_plane = buffer.framebuf + descriptor.uv_offset;
    for (std::uint32_t y = 0; y < descriptor.height; ++y) {
      const std::uint8_t* y_row = buffer.framebuf +
                                  static_cast<std::size_t>(y) * descriptor.stride;
      const std::uint8_t* uv_row = uv_plane +
                                   static_cast<std::size_t>(y / 2U) *
                                       static_cast<std::size_t>(descriptor.uv_stride);
      std::uint8_t* destination = output.pixels.data() +
                                  static_cast<std::size_t>(y) * descriptor.width * 4U;
      for (std::uint32_t x = 0; x < descriptor.width; ++x) {
        const std::size_t uv = static_cast<std::size_t>(x & ~1U);
        yuv_to_rgba(y_row[x], uv_row[uv], uv_row[uv + 1U],
                    destination + static_cast<std::size_t>(x) * 4U);
      }
    }
    return true;
  }
  return false;
}

void CameraCapture::fail(const char* message, int code) noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  healthy_ = false;
  char buffer[192]{};
  std::snprintf(buffer, sizeof(buffer), "%s (%d)", message, code);
  try {
    error_ = buffer;
  } catch (...) {
  }
}
#endif

}  // namespace camera
}  // namespace quark
