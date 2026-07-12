#pragma once

#include <cstddef>
#include <string>
#include <string_view>

namespace quark::assistant {

constexpr std::size_t kMaximumResponseBytes = 480;
constexpr std::size_t kMaximumResponseSentences = 2;

// Produces valid UTF-8, collapses whitespace, limits output to two sentences,
// and enforces the 480-byte display/audio protocol limit.
std::string normalize_response(std::string_view response);
bool is_valid_utf8(std::string_view text) noexcept;

}  // namespace quark::assistant
