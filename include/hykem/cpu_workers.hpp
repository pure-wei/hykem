#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <memory>
#include <vector>

namespace hykem {

// A generation protects the handoff from checking for work to parking.
class WorkSignal {
public:
    using Time = std::chrono::steady_clock::time_point;
    std::uint64_t ticket() const;
    void notify();
    void wait_until(std::uint64_t ticket, Time deadline);

private:
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::atomic<std::uint64_t> generation_{0};
};

// The coordinator and one worker per other listed CPU share a task queue.
// A cooperative loop may post tasks and help execute them via run_one().
// The coordinator alone starts a new run or drains the queue.
class CpuWorkers {
public:
    explicit CpuWorkers(const std::vector<int>& cpus, unsigned work_chunk = 0);
    ~CpuWorkers();
    CpuWorkers(const CpuWorkers&) = delete;
    CpuWorkers& operator=(const CpuWorkers&) = delete;

    std::size_t size() const;
    std::size_t parallelism(std::size_t items) const;

    // A synchronous indexed batch, with a stripe executed by the caller.
    void run(std::size_t items, const std::function<void(std::size_t)>& task, unsigned chunk_override = 0);
    // Start one loop per worker before any loop may help with pooled tasks.
    void run_cooperative(const std::function<void(std::size_t)>& loop);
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
