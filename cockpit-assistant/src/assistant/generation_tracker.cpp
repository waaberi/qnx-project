#include "quark/assistant/generation_tracker.h"

#include <limits>

namespace quark::assistant {

GenerationId GenerationTracker::next_id_locked() noexcept {
    if (last_issued_ == std::numeric_limits<GenerationId>::max()) {
        last_issued_ = 1;
    } else {
        ++last_issued_;
        if (last_issued_ == 0) last_issued_ = 1;
    }
    return last_issued_;
}

GenerationId GenerationTracker::begin_request() {
    std::lock_guard<std::mutex> lock(mutex_);
    const GenerationId generation = next_id_locked();
    active_ = generation;
    return generation;
}

std::optional<GenerationId> GenerationTracker::cancel_active() {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto cancelled = active_;
    active_.reset();
    return cancelled;
}

bool GenerationTracker::cancel_if_current(GenerationId generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || *active_ != generation) return false;
    active_.reset();
    return true;
}

bool GenerationTracker::complete_if_current(GenerationId generation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!active_ || *active_ != generation) return false;
    active_.reset();
    return true;
}

bool GenerationTracker::is_current(GenerationId generation) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_ && *active_ == generation;
}

std::optional<GenerationId> GenerationTracker::active_generation() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return active_;
}

}  // namespace quark::assistant
