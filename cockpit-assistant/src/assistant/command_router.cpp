#include "quark/assistant/command_router.h"

#include "quark/assistant/transcript_gate.h"

#include <string>

namespace quark::assistant {
namespace {

std::string command_token(std::string_view request) {
    std::string token = normalize_transcript(request);
    while (!token.empty()) {
        const char ch = token.back();
        if (ch != '.' && ch != '!' && ch != '?' && ch != ',' && ch != ';' &&
            ch != ':') {
            break;
        }
        token.pop_back();
    }
    return token;
}

}  // namespace

DeterministicCommand parse_deterministic_command(std::string_view request) {
    const std::string token = command_token(request);
    if (token == "status") return DeterministicCommand::status;
    if (token == "repeat") return DeterministicCommand::repeat;
    if (token == "mute") return DeterministicCommand::mute;
    if (token == "resume") return DeterministicCommand::resume;
    if (token == "clear") return DeterministicCommand::clear;
    if (token == "recalibrate") return DeterministicCommand::recalibrate;
    return DeterministicCommand::none;
}

}  // namespace quark::assistant
