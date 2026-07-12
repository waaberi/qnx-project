#ifndef QUARK_ATTENTION_ROLLING_MEDIAN_H
#define QUARK_ATTENTION_ROLLING_MEDIAN_H

#include <algorithm>
#include <array>
#include <cstddef>

namespace quark {
namespace attention {

template <std::size_t WindowSize>
class RollingMedian {
    static_assert(WindowSize > 0, "a rolling median needs a non-empty window");

public:
    void push(double value) noexcept {
        values_[next_] = value;
        next_ = (next_ + 1) % WindowSize;
        if (size_ < WindowSize) {
            ++size_;
        }
    }

    void clear() noexcept {
        next_ = 0;
        size_ = 0;
    }

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    bool full() const noexcept { return size_ == WindowSize; }

    double median() const noexcept {
        if (size_ == 0) {
            return 0.0;
        }

        std::array<double, WindowSize> sorted{};
        for (std::size_t index = 0; index < size_; ++index) {
            sorted[index] = values_[index];
        }
        std::sort(sorted.begin(), sorted.begin() + size_);

        const std::size_t middle = size_ / 2;
        if ((size_ % 2) != 0) {
            return sorted[middle];
        }
        return (sorted[middle - 1] + sorted[middle]) / 2.0;
    }

private:
    std::array<double, WindowSize> values_{};
    std::size_t next_{0};
    std::size_t size_{0};
};

}  // namespace attention
}  // namespace quark

#endif  // QUARK_ATTENTION_ROLLING_MEDIAN_H
