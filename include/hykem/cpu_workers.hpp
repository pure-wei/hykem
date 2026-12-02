#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace hykem {

// Single coordinating thread plus one parked background worker on every
// other listed CPU. Only the coordinator submits tasks or calls run_one().
class CpuWorkers {
public:
    explicit CpuWorkers(const std::vector<int>& cpus, unsigned work_chunk = 0);
    ~CpuWorkers();
    CpuWorkers(const CpuWorkers&) = delete;
    CpuWorkers& operator=(const CpuWorkers&) = delete;

    std::size_t size() const;
    std::size_t parallelism(std::size_t items) const;

    // A synchronous indexed batch, with a stripe executed by the caller.
    void run(std::size_t items, const std::function<void(std::size_t)>& task);
    // Asynchronous jobs must catch their own exceptions. The caller can help
    // drain the same work queue without allocating another execution thread.
    void post(std::function<void()> task);
    bool run_one();
    void drain();
    std::uint64_t background_cpu_ns() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

std::vector<int> cpu_affinity();
std::uint64_t current_thread_cpu_ns();

}  // namespace hykem
