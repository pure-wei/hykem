#pragma once

#include "hykem/cpu_workers.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <chrono>
#include <array>
#include <functional>
#include <optional>
#include <string>

namespace hykem {

using SchedulerClock = std::chrono::steady_clock;
using SchedulerTime = SchedulerClock::time_point;
using RequestId = std::uint64_t;

enum class SchedulingPolicy { cpu_avx2_mt, fixed_batch_gpu, sla_hybrid, raw_cupqc_fixed, cpu_ifma_mb8 };
enum class CompletionStatus { success, timed_out, cancelled, overloaded, failed, shed_early };

struct BatchCost {
    unsigned batch;
    double pre_us, x_us, g_us, cpu_kem_us, k_us;
    double cpu_p95_us, gpu_p95_us;
};

// Strict YAML subset. Batches are mappings from size to a seven-value
// flow sequence in the order of BatchCost fields after batch.
struct CostModel {
    std::string arch;
    std::vector<BatchCost> batches;

    static CostModel load(const std::string& path);
    const BatchCost& covering(unsigned actual) const;
    std::vector<unsigned> buckets() const;
};

struct SchedulerOptions {
    SchedulingPolicy policy;
    unsigned p99_sla_us, max_wait_us, fixed_batch, min_gpu_batch, cpu_batch;
    unsigned cpu_quantum, max_queued, max_in_flight, poll_us;
    double gpu_contention_weight;
    bool cooperative = false;
    // Optional soft routing deadline (for TLS); p99_sla_us still expires work.
    unsigned planning_sla_us = 0;
    unsigned gpu_reserve_us = 0;
    bool allow_late_ready_gpu_batch = false;
    HybridOutput output = HybridOutput::prototype_key;
    bool fixed_eager = false; // overlap CPU with one eager batch in the ablation
    bool profile_routes = false;
    // Hard completion deadline and soft GPU planning horizon are distinct.
    bool early_shed = false;
    bool slack_routing = false;
    double shed_cpu_factor = 1.0; // multiples of the model's single-request CPU cost
    bool verify_discard = false; // test only, inspect the buffer before releasing ownership
};

// Evaluate the production SLA cost policy on public state. The caller passes
// validated options and costs, an eligible prefix, and remaining routing time.
unsigned choose_gpu_batch(const CostModel& model, const SchedulerOptions& options,
                          unsigned available, double remaining_us, std::size_t cpu_active,
                          unsigned active_gpu);

// Optional Group A experiment. Both devices share one in-flight budget.
struct AdaptiveRoutes {
    CostModel reverse_cost;
    unsigned min_batch, reserve_us;
};

struct ScheduledResult {
    RequestId id;
    CompletionStatus status;
    SchedulerTime planned, accepted, dispatched, completed;
    std::optional<GpuRequest> token;
    std::optional<ServerResult> result;
    bool reversed = false;
};

struct SchedulerStats {
    std::size_t cpu_requests = 0, gpu_requests = 0, gpu_batches = 0, gpu_tail_batches = 0;
    std::size_t peak_in_flight = 0, peak_queue = 0;
    std::size_t reverse_requests = 0, mb8_batches = 0;
    // Request-weighted eligible prefix at dispatch (1-3,4-7,8-15,16-31,32-47,48-63,64+).
    std::array<std::size_t, 7> eligible{};
    std::size_t short_prefix = 0, deadline_limited = 0, busy = 0, cost_limited = 0;
    double wait_sum_us = 0;
    std::size_t shed_early = 0, rejected_overload = 0;
    std::size_t expired_queued = 0, expired_running = 0, discarded_bytes = 0;
};

// By default the CpuWorkers coordinator owns submissions and callbacks.
// In cooperative mode those workers may submit and poll concurrently;
// each callback runs on the worker that retires its request. Drain and
// destruction require quiescent callers. The pool and GPU must outlive it.
// raw_cupqc_fixed takes an eager-only cuPQC backend and max_in_flight = 1.
class ReverseSplitBackend;

class HybridScheduler {
public:
    using Callback = std::function<void(ScheduledResult)>;

    HybridScheduler(CpuWorkers& workers, GpuBackend* gpu, CostModel model, SchedulerOptions options,
                    ReverseSplitBackend* reverse = nullptr, std::optional<AdaptiveRoutes> routes = {});
    ~HybridScheduler();
    HybridScheduler(const HybridScheduler&) = delete;
    HybridScheduler& operator=(const HybridScheduler&) = delete;

    RequestId submit(Group group, Bytes peer_share, SchedulerTime planned, Callback completion);
    bool cancel(RequestId id);
    bool poll();
    void drain();
    std::size_t outstanding() const;
    std::size_t queued() const;
    SchedulerStats stats() const;
    std::shared_ptr<WorkSignal> work_signal() const;
    SchedulerTime next_wake() const;

private:
    struct State;
    std::unique_ptr<State> state_;
};

const char* policy_name(SchedulingPolicy policy);

}  // namespace hykem
