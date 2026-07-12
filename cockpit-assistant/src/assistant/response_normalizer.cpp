#include "quark/assistant/response_normalizer.h"

#include <algorithm>
#include <cstdint>

namespace quark::assistant {
namespace {

constexpr std::string_view kReplacementCharacter = "\xEF\xBF\xBD";
constexpr std::string_view kEllipsis = "...";

bool is_continuation(unsigned char ch) { return (ch & 0xC0) == 0x80; }

std::size_t valid_sequence_length(std::string_view text, std::size_t offset) {
    const auto lead = static_cast<unsigned char>(text[offset]);
    if (lead < 0x80) return 1;
    if (lead >= 0xC2 && lead <= 0xDF) {
        return offset + 1 < text.size() &&
                       is_continuation(static_cast<unsigned char>(text[offset + 1]))
                   ? 2
                   : 0;
    }
    if (lead >= 0xE0 && lead <= 0xEF) {
        if (offset + 2 >= text.size()) return 0;
        const auto second = static_cast<unsigned char>(text[offset + 1]);
        const auto third = static_cast<unsigned char>(text[offset + 2]);
        if (!is_continuation(second) || !is_continuation(third)) return 0;
        if ((lead == 0xE0 && second < 0xA0) ||
            (lead == 0xED && second >= 0xA0)) {
            return 0;
        }
        return 3;
    }
    if (lead >= 0xF0 && lead <= 0xF4) {
        if (offset + 3 >= text.size()) return 0;
        const auto second = static_cast<unsigned char>(text[offset + 1]);
        if (!is_continuation(second) ||
            !is_continuation(static_cast<unsigned char>(text[offset + 2])) ||
            !is_continuation(static_cast<unsigned char>(text[offset + 3]))) {
            return 0;
        }
        if ((lead == 0xF0 && second < 0x90) ||
            (lead == 0xF4 && second >= 0x90)) {
            return 0;
        }
        return 4;
    }
    return 0;
}

std::string sanitize_utf8(std::string_view input) {
    std::string output;
    output.reserve(input.size());
    std::size_t offset = 0;
    while (offset < input.size()) {
        const std::size_t length = valid_sequence_length(input, offset);
        if (length == 0) {
            output.append(kReplacementCharacter);
            ++offset;
            continue;
        }
        output.append(input.substr(offset, length));
        offset += length;
    }
    return output;
}

bool is_ascii_whitespace(unsigned char ch) {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' ||
           ch == '\f' || ch == '\v';
}

std::string normalize_whitespace(std::string_view input) {
    std::string output;
    output.reserve(input.size());
    bool pending_space = false;
    for (std::size_t offset = 0; offset < input.size();) {
        const auto ch = static_cast<unsigned char>(input[offset]);
        if (ch < 0x80) {
            ++offset;
            if (is_ascii_whitespace(ch)) {
                pending_space = !output.empty();
                continue;
            }
            if (ch < 0x20 || ch == 0x7F) {
                continue;
            }
            if (pending_space) output.push_back(' ');
            pending_space = false;
            output.push_back(static_cast<char>(ch));
            continue;
        }
        const std::size_t length = valid_sequence_length(input, offset);
        if (pending_space) output.push_back(' ');
        pending_space = false;
        output.append(input.substr(offset, length));
        offset += length;
    }
    return output;
}

bool is_sentence_terminator(char ch) {
    return ch == '.' || ch == '!' || ch == '?';
}

bool is_ascii_closer(char ch) {
    return ch == '\'' || ch == '"' || ch == ')' || ch == ']' || ch == '}';
}

std::string limit_sentences(std::string_view input) {
    std::size_t sentences = 0;
    std::size_t offset = 0;
    while (offset < input.size()) {
        if (!is_sentence_terminator(input[offset])) {
            ++offset;
            continue;
        }
        ++sentences;
        while (offset + 1 < input.size() &&
               is_sentence_terminator(input[offset + 1])) {
            ++offset;
        }
        while (offset + 1 < input.size() && is_ascii_closer(input[offset + 1])) {
            ++offset;
        }
        ++offset;
        if (sentences == kMaximumResponseSentences) {
            return std::string(input.substr(0, offset));
        }
    }
    return std::string(input);
}

std::size_t utf8_boundary_at_or_before(std::string_view input,
                                       std::size_t byte_limit) {
    std::size_t offset = 0;
    std::size_t boundary = 0;
    while (offset < input.size()) {
        const std::size_t length = valid_sequence_length(input, offset);
        if (offset + length > byte_limit) break;
        offset += length;
        boundary = offset;
    }
    return boundary;
}

std::string limit_bytes(std::string_view input) {
    if (input.size() <= kMaximumResponseBytes) return std::string(input);

    const std::size_t content_limit = kMaximumResponseBytes - kEllipsis.size();
    const std::size_t safe_limit = utf8_boundary_at_or_before(input, content_limit);
    std::size_t sentence_boundary = 0;
    std::size_t whitespace_boundary = 0;
    for (std::size_t i = 0; i < safe_limit; ++i) {
        if (is_sentence_terminator(input[i])) sentence_boundary = i + 1;
        if (input[i] == ' ') whitespace_boundary = i;
    }

    std::size_t cut = std::max(sentence_boundary, whitespace_boundary);
    if (cut == 0) cut = safe_limit;
    while (cut > 0 && input[cut - 1] == ' ') --cut;

    std::string output(input.substr(0, cut));
    output.append(kEllipsis);
    return output;
}

}  // namespace

bool is_valid_utf8(std::string_view text) noexcept {
    std::size_t offset = 0;
    while (offset < text.size()) {
        const std::size_t length = valid_sequence_length(text, offset);
        if (length == 0) return false;
        offset += length;
    }
    return true;
}

std::string normalize_response(std::string_view response) {
    const std::string sanitized = sanitize_utf8(response);
    const std::string whitespace_normalized = normalize_whitespace(sanitized);
    return limit_bytes(limit_sentences(whitespace_normalized));
}

}  // namespace quark::assistant
