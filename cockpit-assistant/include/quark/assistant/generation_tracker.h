#pragma once

#include <cstdint>
#include <mutex>
#include <optional>

namespace quark::assistant {

using GenerationId = std::uint64_t;

// Owns the one-active-request generation lifecycle. A response may be consumed
// exactly once and only while its generation is still current.
class GenerationTracker {
public:
    GenerationId begin_request();
    std::optional<GenerationId> cancel_active();
    bool cancel_if_current(GenerationId generation);
    bool complete_if_current(GenerationId generation);
    bool is_current(GenerationId generation) const;
    std::optional<GenerationId> active_generation() const;

private:
    GenerationId next_id_locked() noexcept;

    mutable std::mutex mutex_;
    GenerationId last_issued_ = 0;
    std::optional<GenerationId> active_;
};

}  // namespace quark::assistant
