#pragma once

#include <string_view>

namespace quark::assistant {

enum class DeterministicCommand {
    none,
    status,
    repeat,
    mute,
    resume,
    clear,
    recalibrate,
};

// Recognizes only a complete command. Phrases that merely contain a command
// word remain open-ended assistant requests.
DeterministicCommand parse_deterministic_command(std::string_view request);

}  // namespace quark::assistant
