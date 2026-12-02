#include "hykem/scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace hykem {
namespace {

constexpr auto group_a = Group::x25519_mlkem768;
using Microseconds = std::chrono::microseconds;
double elapsed(SchedulerTime end, SchedulerTime start) {
    return std::chrono::duration<double, std::micro>(end - start).count();
}

std::string trim(const std::string& input) {
    const auto first = input.find_first_not_of(" \t\r");
    return first == std::string::npos ? "" : input.substr(first, input.find_last_not_of(" \t\r") - first + 1);
}

void check_model(const CostModel& model) {
    if (model.arch.empty() || model.batches.empty() || model.batches.front().batch != 1) {
        throw std::invalid_argument("cost model needs arch and a B=1 row");
    }
    unsigned previous = 0;
    for (const auto& b : model.batches) {
        if (b.batch <= previous || b.batch > 65535) throw std::invalid_argument("cost buckets must be increasing");
        const double fields[]{b.pre_us,b.x_us,b.g_us,b.cpu_kem_us,b.k_us,b.cpu_p95_us,b.gpu_p95_us};
        for (const auto value : fields) {
            if (!std::isfinite(value) || value < 0) throw std::invalid_argument("invalid batch cost");
        }
        if (b.cpu_p95_us == 0 || b.gpu_p95_us == 0) throw std::invalid_argument("missing positive wall costs");
        previous = b.batch;
    }
}

double cpu_cost(const BatchCost& b) { return std::max(b.cpu_p95_us, b.x_us + b.cpu_kem_us + b.k_us); }
double gpu_cost(const BatchCost& b) { return std::max(b.gpu_p95_us, b.pre_us + std::max(b.x_us,b.g_us) + b.k_us); }

}  // namespace

CostModel CostModel::load(const std::string& path) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("read cost model " + path);
    CostModel model;
    std::string line;
    bool in_batches = false;
    while (std::getline(input, line)) {
        line = trim(line.substr(0, line.find('#')));
        if (line.empty()) continue;
        const auto colon = line.find(':');
        if (colon == std::string::npos) throw std::invalid_argument("malformed cost model row");
        const auto key = trim(line.substr(0, colon));
        auto value = trim(line.substr(colon + 1));
        if (!in_batches && key == "arch" && model.arch.empty()) {
            model.arch = value;
        } else if (!in_batches && key == "batches" && value.empty()) {
            in_batches = true;
        } else if (in_batches && !key.empty() && key.find_first_not_of("0123456789") == std::string::npos &&
                   value.size() >= 2 && value.front() == '[' && value.back() == ']') {
            const auto size = std::stoul(key);
            if (size > 65535 || std::count(value.begin(), value.end(), ',') != 6) {
                throw std::invalid_argument("invalid batch cost sequence");
            }
            std::replace(value.begin(), value.end(), ',', ' ');
            std::istringstream values(value.substr(1, value.size() - 2));
            BatchCost b{static_cast<unsigned>(size),0,0,0,0,0,0,0};
            std::string extra;
            if (!(values >> b.pre_us >> b.x_us >> b.g_us >> b.cpu_kem_us >> b.k_us >> b.cpu_p95_us >> b.gpu_p95_us)
                || (values >> extra)) {
                throw std::invalid_argument("expected seven numeric costs");
            }
            model.batches.push_back(b);
        } else {
            throw std::invalid_argument("unexpected cost model field " + key);
        }
    }
    check_model(model);
    return model;
}

const BatchCost& CostModel::covering(unsigned actual) const {
    const auto bucket = std::lower_bound(batches.begin(), batches.end(), actual,
        [](const auto& entry, unsigned size) { return entry.batch < size; });
    if (bucket == batches.end()) throw std::out_of_range("batch exceeds cost model");
    return *bucket;
}

std::vector<unsigned> CostModel::buckets() const {
    std::vector<unsigned> result;
    for (const auto& b : batches) result.push_back(b.batch);
    return result;
}

const char* policy_name(SchedulingPolicy policy) {
    switch (policy) {
        case SchedulingPolicy::cpu_avx2_mt: return "cpu_avx2_mt";
        case SchedulingPolicy::fixed_batch_gpu: return "fixed_batch_gpu";
        case SchedulingPolicy::sla_hybrid: return "sla_hybrid";
        case SchedulingPolicy::sla_full_gpu: return "sla_full_gpu";
    }
    throw std::invalid_argument("unknown scheduling policy");
}

struct HybridScheduler::State {
    struct Job {
        RequestId id;
        Group group;
        Bytes share;
        SchedulerTime planned, accepted, dispatched{};
        Callback callback;
        bool cancelled = false;
        std::optional<ServerResult> result;
        Bytes ecdhe_public;
        SecretBytes ecdhe_secret;
    };
    struct Flight {
        std::vector<std::unique_ptr<Job>> jobs;
        std::atomic<unsigned> unfinished{0};
        std::optional<GpuRequest> token;
        SchedulerTime started;
        double estimated_us = 0;
        bool consumed = false;
    };

    State(CpuWorkers& pool, GpuBackend* device, CostModel table, SchedulerOptions options)
        : workers(pool), gpu(device), model(std::move(table)), cfg(options) {
        check_model(model);
        policy_name(cfg.policy);
        if ((cfg.policy != SchedulingPolicy::cpu_avx2_mt && !gpu) ||
            cfg.max_in_flight == 0 || cfg.max_in_flight > flights.size() ||
            cfg.p99_sla_us == 0 || cfg.max_wait_us > cfg.p99_sla_us || cfg.cpu_quantum == 0 ||
            cfg.max_queued == 0 || cfg.poll_us == 0 || cfg.cpu_batch == 0 || cfg.min_gpu_batch == 0 ||
            cfg.fixed_batch == 0 || !std::isfinite(cfg.gpu_contention_weight) || cfg.gpu_contention_weight < 0) {
            throw std::invalid_argument("invalid scheduler policy options");
        }
        if (cfg.policy != SchedulingPolicy::cpu_avx2_mt &&
            full_gpu() != (gpu->offload_mode() == GpuOffloadMode::full_hybrid)) {
            throw std::invalid_argument("scheduler policy and GPU offload mode differ");
        }
        model.covering(cfg.fixed_batch);
        model.covering(cfg.cpu_batch);
        model.covering(cfg.min_gpu_batch);
    }

    bool full_gpu() const { return cfg.policy == SchedulingPolicy::sla_full_gpu; }

    unsigned active_gpu() const {
        return static_cast<unsigned>(std::count_if(flights.begin(), flights.end(), [](const auto& f) { return !!f; }));
    }

    std::size_t size() const {
        auto count = queue.size() + (cpu ? cpu->jobs.size() : 0);
        for (const auto& flight : flights) if (flight) count += flight->jobs.size();
        return count;
    }

    CompletionStatus terminal(const Job& job, SchedulerTime now) const {
        if (job.cancelled) return CompletionStatus::cancelled;
        if (elapsed(now, job.planned) > cfg.p99_sla_us) return CompletionStatus::timed_out;
        return job.result ? CompletionStatus::success : CompletionStatus::failed;
    }

    void emit(Job& job, CompletionStatus status, SchedulerTime now, std::optional<GpuRequest> token = {}) {
        if (status != CompletionStatus::success) job.result.reset();
        job.callback({job.id, status, job.planned, job.accepted, job.dispatched, now, token, std::move(job.result)});
    }

    void finish(std::shared_ptr<Flight> flight) {
        const auto now = SchedulerClock::now();
        for (auto& job : flight->jobs) emit(*job, terminal(*job, now), now, flight->token);
    }

    using Pending = std::deque<std::unique_ptr<Job>>;

    std::shared_ptr<Flight> take(unsigned size, Pending& pending) {
        auto flight = std::make_shared<Flight>();
        flight->jobs.reserve(size);
        flight->started = SchedulerClock::now();
        while (size-- != 0) {
            pending.front()->dispatched = flight->started;
            flight->jobs.push_back(std::move(pending.front()));
            pending.pop_front();
        }
        return flight;
    }

    void post(const std::shared_ptr<Flight>& flight, bool offloaded) {
        const auto count = static_cast<unsigned>(flight->jobs.size());
        const auto execute = [flight, offloaded](unsigned first, unsigned last) {
            for (auto i = first; i < last; ++i) {
                auto& job = *flight->jobs[i];
                try {
                    if (offloaded) {
                        constexpr auto ek_size = mlkem768_ek_bytes;
                        Bytes peer(job.share.begin() + ek_size, job.share.end());
                        auto local = ecdhe_keygen(group_a);
                        job.ecdhe_secret = ecdhe_derive(group_a, local, peer);
                        job.ecdhe_public = std::move(local.public_key);
                    } else {
                        job.result = respond(job.group, Backend::liboqs, job.share);
                    }
                } catch (...) {
                    job.ecdhe_secret = SecretBytes();
                }
            }
            flight->unfinished.fetch_sub(1, std::memory_order_acq_rel);
        };
        for (unsigned first = 0; first < count;) {
            const auto last = first + std::min(cfg.cpu_quantum, count - first);
            flight->unfinished.fetch_add(1, std::memory_order_relaxed);
            try {
                workers.post([execute, first, last] { execute(first,last); });
            } catch (...) {
                execute(first,last);
            }
            first = last;
        }
    }

    void cpu_submit(Pending& pending) {
        const auto count = std::min<std::size_t>(cfg.cpu_batch, pending.size());
        cpu = take(count, pending);
        cpu->estimated_us = cpu_cost(model.covering(count));
        accounting.cpu_requests += count;
        post(cpu, false);
    }

    void gpu_submit(unsigned count) {
        auto flight = take(count, queue);
        Bytes keys;
        const auto stride = full_gpu() ? spec(group_a).client_share_bytes : mlkem768_ek_bytes;
        keys.reserve(count * stride);
        for (const auto& job : flight->jobs) {
            keys.insert(keys.end(), job->share.begin(), job->share.begin() + stride);
        }
        // Bad EKs are rejected by the common GPU ABI before launch. Isolate
        // them with the existing per-request CPU validation on this batch.
        try {
            const auto id = flight->jobs.front()->id;
            flight->token = full_gpu()
                ? gpu->submit_full_batch(id, keys.data(), keys.size(), count)
                : gpu->submit_batch(id, keys.data(), keys.size(), count, GpuExecution::graph);
        } catch (const std::invalid_argument&) {
            for (auto& job : flight->jobs) cpu_fallback.push_back(std::move(job));
            return;
        }
        auto& entry = flights.at(flight->token->slot);
        if (entry) throw std::logic_error("GPU reused a scheduler-owned slot");
        entry = flight;
        const auto& bucket = model.covering(count);
        flight->estimated_us = gpu_cost(bucket);
        ++accounting.gpu_batches;
        accounting.gpu_requests += count;
        accounting.gpu_tail_batches += count != cfg.fixed_batch && cfg.policy == SchedulingPolicy::fixed_batch_gpu;
        accounting.peak_in_flight = std::max<std::size_t>(accounting.peak_in_flight, active_gpu());
        if (!full_gpu()) post(flight, true);
    }

    void finalize_gpu(Job& job, const SecretBytes& kem, const unsigned char* ciphertext) {
        try {
            auto combined = combine_shared_secret(group_a, job.ecdhe_secret, kem);
            auto derived = derive_hybrid_key(combined);
            auto encoded = encode_share(group_a, ShareRole::server, job.ecdhe_public,
                                        Bytes(ciphertext, ciphertext + mlkem768_ct_bytes));
            job.result = ServerResult{std::move(encoded), std::move(combined), std::move(derived)};
        } catch (...) {}
        job.ecdhe_secret = SecretBytes();
    }

    void consume_gpu(Flight& flight, bool discard = false) {
        const auto count = flight.jobs.size();
        if (full_gpu()) {
            FullGpuOutputs outputs(count);
            gpu->wait_full_batch(*flight.token, outputs);
            flight.consumed = true;
            if (discard) return;
            for (std::size_t i = 0; i < count; ++i) {
                auto& job = *flight.jobs[i];
                const auto& out = outputs[i];
                if (job.cancelled || !out.ecdhe_ok) {
                    outputs.cleanse_secrets(i);
                    continue;
                }
                try {
                    job.ecdhe_public.assign(out.server_ecdhe_pub.begin(), out.server_ecdhe_pub.end());
                    job.ecdhe_secret = SecretBytes(x25519_bytes);
                    SecretBytes kem(mlkem768_secret_bytes);
                    std::memcpy(job.ecdhe_secret.data(), out.ecdhe_secret.data(), x25519_bytes);
                    std::memcpy(kem.data(), out.kem_secret.data(), mlkem768_secret_bytes);
                    outputs.cleanse_secrets(i);
                    finalize_gpu(job, kem, out.kem_ciphertext.data());
                } catch (...) {
                    outputs.cleanse_secrets(i);
                    job.ecdhe_secret = SecretBytes();
                }
            }
            return;
        }
        Bytes ct(count * mlkem768_ct_bytes);
        SecretBytes ss(count * mlkem768_secret_bytes);
        gpu->wait_batch(*flight.token, ct.data(), ct.size(), ss.data(), ss.size());
        flight.consumed = true;
        if (discard) return;
        for (std::size_t i = 0; i < count; ++i) {
            auto& job = *flight.jobs[i];
            if (job.ecdhe_secret.size() != mlkem768_secret_bytes) continue;
            SecretBytes kem(mlkem768_secret_bytes);
            std::memcpy(kem.data(), ss.data() + i * mlkem768_secret_bytes, mlkem768_secret_bytes);
            finalize_gpu(job, kem, ct.data() + i * mlkem768_ct_bytes);
        }
    }

    bool reap() {
        bool progress = false;
        if (cpu && cpu->unfinished.load(std::memory_order_acquire) == 0) {
            finish(std::exchange(cpu, nullptr));
            progress = true;
        }
        for (auto& flight : flights) {
            if (!flight) continue;
            const auto token = *flight->token;
            if (!flight->consumed && flight->unfinished.load(std::memory_order_acquire) == 0 && gpu->batch_ready(token)) {
                consume_gpu(*flight);
                progress = true;
            }
            if (flight->consumed && gpu->cleanup_ready(token)) {
                finish(std::exchange(flight, nullptr));
                progress = true;
            }
        }
        return progress;
    }

    bool gpu_available() const {
        if (!gpu || active_gpu() >= cfg.max_in_flight) return false;
        // A consumed flight still owns its generation until cleanup and
        // publication. Avoid acquiring that slot before reap() releases it.
        return std::none_of(flights.begin(), flights.end(), [](const auto& f) { return f && f->consumed; });
    }

    unsigned eligible_prefix() const {
        unsigned count = 0;
        for (const auto& job : queue) {
            if (job->group != group_a || job->share.size() != spec(group_a).client_share_bytes ||
                count == model.batches.back().batch) break;
            ++count;
        }
        return count;
    }

    unsigned choose_gpu(unsigned available, double remaining, SchedulerTime now) const {
        if (!gpu_available() || available < cfg.min_gpu_batch) return 0;
        const auto active = active_gpu();
        double cpu_delay = 0;
        if (cpu) cpu_delay = std::max(cpu_cost(model.covering(1)), cpu->estimated_us - elapsed(now, cpu->started));
        unsigned best = 0;
        double best_rate = 0;
        for (const auto& bucket : model.batches) {
            const auto n = std::min(bucket.batch, available);
            if (n >= cfg.min_gpu_batch) {
                const double gpu_finish = gpu_cost(bucket) * (1 + cfg.gpu_contention_weight * active);
                double cpu_finish = cpu_delay;
                double gpu_alternative_cpu = 0;
                for (auto waiting = n; waiting > 0;) {
                    const auto portion = std::min(waiting, cfg.cpu_batch);
                    gpu_alternative_cpu += cpu_cost(model.covering(portion));
                    waiting -= portion;
                }
                cpu_finish += gpu_alternative_cpu;
                const auto rate = n / gpu_finish;
                if (gpu_finish <= remaining && gpu_finish < cpu_finish && rate > best_rate) {
                    best = n;
                    best_rate = rate;
                }
            }
            if (n == available) break;
        }
        return best;
    }

    bool dispatch(SchedulerTime now) {
        if (!cpu && !cpu_fallback.empty()) {
            cpu_submit(cpu_fallback);
            return true;
        }
        if (queue.empty()) return false;
        const auto age = elapsed(now, queue.front()->planned);
        const auto available = cfg.policy == SchedulingPolicy::cpu_avx2_mt ? 0 : eligible_prefix();
        if (cfg.policy == SchedulingPolicy::fixed_batch_gpu && available != 0) {
            if (gpu_available() && (available >= cfg.fixed_batch || age >= cfg.max_wait_us)) {
                gpu_submit(std::min(available, cfg.fixed_batch));
                return true;
            }
            return false;
        }

        // Refuse to hold the oldest request past its grouping budget or
        // dispatch a GPU batch whose expected finish exceeds its deadline.
        if ((cfg.policy == SchedulingPolicy::sla_hybrid || full_gpu()) && age < cfg.max_wait_us) {
            if (const auto count = choose_gpu(available, cfg.p99_sla_us - age, now)) {
                gpu_submit(count);
                return true;
            }
        }
        if (cpu) return false;
        cpu_submit(queue);
        return true;
    }

    CpuWorkers& workers;
    GpuBackend* gpu;
    CostModel model;
    SchedulerOptions cfg;
    SchedulerStats accounting;
    Pending queue, cpu_fallback;
    std::shared_ptr<Flight> cpu;
    std::array<std::shared_ptr<Flight>, 2> flights{};
    RequestId next_id = 0;
};

HybridScheduler::HybridScheduler(CpuWorkers& workers, GpuBackend* gpu, CostModel model, SchedulerOptions options)
    : state_(std::make_unique<State>(workers, gpu, std::move(model), options)) {}

HybridScheduler::~HybridScheduler() {
    // Explicit drain publishes outstanding results. Destruction discards
    // queued requests and retires any previously enqueued CUDA generation.
    if (outstanding() == 0) return;
    try { state_->workers.drain(); } catch (...) {}
    for (auto& flight : state_->flights) {
        if (!flight || flight->consumed) continue;
        try {
            state_->consume_gpu(*flight, true);
        } catch (...) {}
    }
    if (state_->gpu) {
        try { state_->gpu->drain_cleanup(); } catch (...) {}
    }
}

RequestId HybridScheduler::submit(Group group, Bytes share, SchedulerTime planned, Callback callback) {
    auto& s = *state_;
    if (!callback || s.next_id == std::numeric_limits<RequestId>::max()) {
        throw std::invalid_argument("invalid scheduler submission");
    }
    spec(group);
    const auto now = SchedulerClock::now();
    if (planned > now) throw std::invalid_argument("arrival is in the future");
    auto job = std::make_unique<State::Job>(State::Job{++s.next_id, group, std::move(share), planned, now,
                                                      {}, std::move(callback), false, {}, {}, SecretBytes()});
    const auto id = job->id;
    if (s.queue.size() + s.cpu_fallback.size() >= s.cfg.max_queued) {
        s.emit(*job, CompletionStatus::overloaded, now);
    } else {
        s.queue.push_back(std::move(job));
        s.accounting.peak_queue = std::max(s.accounting.peak_queue, s.queue.size() + s.cpu_fallback.size());
    }
    return id;
}

bool HybridScheduler::cancel(RequestId id) {
    auto mark = [id](auto& items) {
        for (auto& job : items) if (job->id == id) { job->cancelled = true; return true; }
        return false;
    };
    auto& s = *state_;
    if (mark(s.queue) || mark(s.cpu_fallback) || (s.cpu && mark(s.cpu->jobs))) return true;
    for (const auto& flight : s.flights) if (flight && mark(flight->jobs)) return true;
    return false;
}

bool HybridScheduler::poll() {
    auto& s = *state_;
    bool progress = s.reap();
    const auto now = SchedulerClock::now();
    const auto expire = [&](auto& items) {
        for (auto it = items.begin(); it != items.end();) {
            if ((*it)->cancelled || elapsed(now, (*it)->planned) > s.cfg.p99_sla_us) {
                auto job = std::move(*it);
                it = items.erase(it);
                s.emit(*job, s.terminal(*job, now), now);
                progress = true;
            } else {
                ++it;
            }
        }
    };
    expire(s.queue);
    expire(s.cpu_fallback);
    // Limit each turn so future arrivals are observed even with deep queues.
    for (std::size_t i = 0; i < s.flights.size() + 1 && s.dispatch(SchedulerClock::now()); ++i) progress = true;
    return s.workers.run_one() || progress;
}

void HybridScheduler::drain() {
    while (outstanding()) if (!poll()) std::this_thread::sleep_for(Microseconds(state_->cfg.poll_us));
    state_->workers.drain();
    if (state_->gpu) state_->gpu->drain_cleanup();
}

std::size_t HybridScheduler::outstanding() const { return state_->size() + state_->cpu_fallback.size(); }
std::size_t HybridScheduler::queued() const { return state_->queue.size() + state_->cpu_fallback.size(); }
const SchedulerStats& HybridScheduler::stats() const { return state_->accounting; }

}  // namespace hykem
