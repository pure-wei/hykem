#pragma once

#include <chrono>
#include <cstdint>

namespace hykem {

struct StageTimes {
    std::uint64_t pre_ns = 0;
    std::uint64_t x_ns = 0;
    std::uint64_t kem_ns = 0;
    std::uint64_t k_ns = 0;
    std::uint64_t post_ns = 0;
};

class Timer {
public:
    std::uint64_t elapsed_ns() const noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started_).count();
    }

private:
    using Clock = std::chrono::steady_clock;
    Clock::time_point started_ = Clock::now();
};

}  // namespace hykem
