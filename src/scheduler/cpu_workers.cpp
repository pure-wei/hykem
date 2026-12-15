#include "hykem/cpu_workers.hpp"

#include <sched.h>
#include <pthread.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hykem {
namespace {

cpu_set_t affinity_mask() {
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) throw std::runtime_error("read CPU affinity");
    return mask;
}

void pin(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    if (sched_setaffinity(0, sizeof(mask), &mask) != 0) throw std::runtime_error("pin CPU worker");
}

}  // namespace

std::uint64_t WorkSignal::ticket() const {
    return generation_.load(std::memory_order_acquire);
}

void WorkSignal::notify() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        generation_.fetch_add(1, std::memory_order_release);
    }
    changed_.notify_all();
}

void WorkSignal::wait_until(std::uint64_t ticket, Time deadline) {
    std::unique_lock<std::mutex> lock(mutex_);
    changed_.wait_until(lock, deadline, [&] { return generation_.load(std::memory_order_relaxed) != ticket; });
}

std::vector<int> cpu_affinity() {
    const auto mask = affinity_mask();
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu, &mask)) cpus.push_back(cpu);
    return cpus;
}

namespace {
std::uint64_t cpu_clock_ns(clockid_t id) {
    timespec value{};
    if (clock_gettime(id, &value) != 0) throw std::runtime_error("read thread CPU clock");
    return static_cast<std::uint64_t>(value.tv_sec) * 1000000000 + value.tv_nsec;
}
}

std::uint64_t current_thread_cpu_ns() { return cpu_clock_ns(CLOCK_THREAD_CPUTIME_ID); }

struct CpuWorkers::State {
    State(const std::vector<int>& cpus, unsigned chunk) : original(affinity_mask()), work_chunk(chunk) {
        if (cpus.empty()) throw std::invalid_argument("worker CPU list is empty");
        auto sorted = cpus;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            throw std::invalid_argument("duplicate worker CPU");
        }
        for (const auto cpu : sorted) {
            if (cpu < 0 || cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &original)) {
                throw std::invalid_argument("worker CPU outside current affinity");
            }
        }
        try {
            threads.reserve(cpus.size() - 1);
            for (std::size_t i = 0; i + 1 < cpus.size(); ++i) {
                threads.emplace_back([this, cpu = cpus[i]] { worker(cpu); });
            }
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return ready == threads.size(); });
                if (failure) std::rethrow_exception(failure);
            }
            pin(cpus.back());
        } catch (...) {
            stop();
            throw;
        }
    }

    ~State() {
        stop();
        sched_setaffinity(0, sizeof(original), &original);
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        work.notify_all();
        for (auto& thread : threads) thread.join();
    }

    void worker(int cpu) {
        std::exception_ptr pin_failure;
        try { pin(cpu); } catch (...) { pin_failure = std::current_exception(); }
        std::unique_lock<std::mutex> lock(mutex);
        if (pin_failure) failure = pin_failure;
        ++ready;
        changed.notify_one();
        while (true) {
            work.wait(lock, [&] { return stopping || !queue.empty(); });
            if (queue.empty()) return;
            auto task = std::move(queue.front());
            queue.pop_front();
            ++running;
            lock.unlock();
            try { task(); } catch (...) {
                std::lock_guard<std::mutex> record(mutex);
                if (!failure) failure = std::current_exception();
            }
            lock.lock();
            --running;
            if (queue.empty() && running == 0) changed.notify_one();
        }
    }

    cpu_set_t original;
    unsigned work_chunk;
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable work, changed;
    std::deque<std::function<void()>> queue;
    std::size_t ready = 0, running = 0;
    std::exception_ptr failure;
    bool stopping = false;
};

CpuWorkers::CpuWorkers(const std::vector<int>& cpus, unsigned work_chunk)
    : state_(std::make_unique<State>(cpus, work_chunk)) {}
CpuWorkers::~CpuWorkers() = default;

std::size_t CpuWorkers::size() const { return state_->threads.size() + 1; }
std::size_t CpuWorkers::parallelism(std::size_t items) const { return std::min(items, size()); }

void CpuWorkers::post(std::function<void()> task) {
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->queue.push_back(std::move(task));
    }
    state_->work.notify_one();
}

bool CpuWorkers::run_one() {
    std::function<void()> task;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->queue.empty()) return false;
        task = std::move(state_->queue.front());
        state_->queue.pop_front();
    }
    task();
    return true;
}

void CpuWorkers::drain() {
    while (run_one()) {}
    std::unique_lock<std::mutex> lock(state_->mutex);
    state_->changed.wait(lock, [&] { return state_->queue.empty() && state_->running == 0; });
    if (auto error = std::exchange(state_->failure, nullptr)) std::rethrow_exception(error);
}

std::uint64_t CpuWorkers::background_cpu_ns() const {
    std::uint64_t total = 0;
    for (auto& thread : state_->threads) {
        clockid_t id;
        if (pthread_getcpuclockid(thread.native_handle(), &id) != 0) throw std::runtime_error("read worker CPU clock ID");
        total += cpu_clock_ns(id);
    }
    return total;
}

void CpuWorkers::run_cooperative(const std::function<void(std::size_t)>& loop) {
    const auto lanes = size();
    std::mutex mutex;
    std::condition_variable started;
    std::size_t arrived = 0;
    auto run = [&](std::size_t lane) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            if (++arrived == lanes) started.notify_all();
            else started.wait(lock, [&] { return arrived == lanes; });
        }
        loop(lane);
    };
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        const auto first = state_->queue.size();
        try {
            for (std::size_t lane = 1; lane < lanes; ++lane) {
                state_->queue.emplace_back([&, lane] { run(lane); });
            }
        } catch (...) {
            while (state_->queue.size() > first) state_->queue.pop_back();
            throw;
        }
    }
    state_->work.notify_all();
    std::exception_ptr caller_error;
    try { run(0); } catch (...) { caller_error = std::current_exception(); }
    drain();
    if (caller_error) std::rethrow_exception(caller_error);
}

void CpuWorkers::run(std::size_t items, const std::function<void(std::size_t)>& task, unsigned chunk_override) {
    const auto lanes = parallelism(items);
    if (lanes <= 1) {
        for (std::size_t i = 0; i < items; ++i) task(i);
        return;
    }
    std::mutex mutex;
    std::condition_variable done;
    std::size_t pending = 0;
    std::exception_ptr error;
    const auto chunk = chunk_override ? chunk_override : state_->work_chunk;
    std::atomic<std::size_t> next(chunk);
    const auto stripe = [&](std::size_t lane) {
        if (chunk == 0) {
            for (auto i = lane; i < items; i += lanes) task(i);
            return;
        }
        // The coordinator starts its own chunk immediately. All threads
        // share the remainder so a late wakeup does not delay a static stripe.
        if (lane == 0) for (std::size_t i = 0; i < std::min<std::size_t>(chunk, items); ++i) task(i);
        while (true) {
            const auto first = next.fetch_add(chunk, std::memory_order_relaxed);
            if (first >= items) return;
            for (auto i = first; i < first + std::min<std::size_t>(chunk, items-first); ++i) task(i);
        }
    };
    for (std::size_t lane = 1; lane < lanes; ++lane) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++pending;
        }
        try {
            post([&, lane] {
                std::exception_ptr exception;
                try { stripe(lane); } catch (...) { exception = std::current_exception(); }
                std::lock_guard<std::mutex> lock(mutex);
                if (exception && !error) error = exception;
                if (--pending == 0) done.notify_one();
            });
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            --pending;
            error = std::current_exception();
            break;
        }
    }
    std::exception_ptr caller_error;
    try { stripe(0); } catch (...) { caller_error = std::current_exception(); }
    std::unique_lock<std::mutex> lock(mutex);
    done.wait(lock, [&] { return pending == 0; });
    if (caller_error) std::rethrow_exception(caller_error);
    if (error) std::rethrow_exception(error);
}

}  // namespace hykem
