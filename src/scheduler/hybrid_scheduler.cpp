#include "hykem/scheduler.hpp"
#include "hykem/reverse_split.hpp"

#ifdef HYKEM_BENCH_IFMA
#include "ifma_x25519.hpp"
#endif
#include <openssl/crypto.h>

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
        case SchedulingPolicy::cpu_ifma_mb8: return "cpu_ifma_mb8";
        case SchedulingPolicy::cpu_avx2_mt: return "cpu_avx2_mt";
        case SchedulingPolicy::fixed_batch_gpu: return "fixed_batch_gpu";
        case SchedulingPolicy::sla_hybrid: return "sla_hybrid";
        case SchedulingPolicy::raw_cupqc_fixed: return "raw_cupqc_fixed";
    }
    throw std::invalid_argument("unknown scheduling policy");
}

unsigned choose_gpu_batch(const CostModel& model, const SchedulerOptions& cfg,
                          unsigned available, double remaining, std::size_t cpu_active, unsigned active) {
    if (active >= cfg.max_in_flight || available < cfg.min_gpu_batch) return 0;
    const double cpu_wave = cpu_cost(model.covering(cfg.cpu_batch));
    const double cpu_delay = cpu_wave * cpu_active / cfg.cpu_batch;
    // A GPU candidate must fit with room for one CPU service wave. This
    // covers dispatch jitter and leaves room for arrivals behind the head.
    const double gpu_budget = remaining - std::max(cpu_wave, double(cfg.gpu_reserve_us));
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
            if (gpu_finish <= gpu_budget && gpu_finish < cpu_finish && rate > best_rate) {
                best = n;
                best_rate = rate;
            }
        }
        if (n == available) break;
    }
    return best;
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
        std::optional<KemEncapsulation> kem;
    };
    struct GpuOutput {
        Bytes ciphertexts;
        SecretBytes secrets;
    };
    struct Flight {
        std::vector<std::unique_ptr<Job>> jobs;
        std::atomic<unsigned> unfinished{0};
        std::optional<GpuRequest> token;
        std::optional<GpuOutput> serial_output;
        bool reversed = false;
        bool consumed = false;
        bool cpu_posted = false;
    };

    State(CpuWorkers& pool, GpuBackend* device, CostModel table, SchedulerOptions options,
          ReverseSplitBackend* reverse_device, std::optional<AdaptiveRoutes> extra)
        : workers(pool), gpu(device), reverse(reverse_device), model(std::move(table)), cfg(options),
          routes(std::move(extra)), reverse_cfg(options),
          signal(options.cooperative ? std::make_shared<WorkSignal>() : nullptr) {
        check_model(model);
        policy_name(cfg.policy);
        if (routes) {
            check_model(routes->reverse_cost);
            if (!gpu || !reverse || gpu->group() != Group::x25519_mlkem768 ||
                cfg.policy != SchedulingPolicy::sla_hybrid || routes->min_batch < 32 ||
                routes->reverse_cost.arch != model.arch || routes->reverse_cost.buckets() != model.buckets())
                throw std::invalid_argument("adaptive routing needs two matching Group A devices and cost tables");
            reverse_cfg.min_gpu_batch = routes->min_batch;
            reverse_cfg.gpu_reserve_us = std::max(cfg.gpu_reserve_us, routes->reserve_us);
            model.covering(routes->min_batch);
        }
        if (mb8()) {
#ifdef HYKEM_BENCH_IFMA
            bench::check_ifma_cpu();
            if (gpu || reverse || cfg.cpu_batch < 8)
                throw std::invalid_argument("MB8 requires CPU-only scheduling and a batch limit >= 8");
            cfg.cpu_quantum = 8;
#else
            throw std::invalid_argument("MB8 unavailable: configure HYKEM_MBX_ARCHIVE and HYKEM_MBX_INCLUDE");
#endif
        }
        if ((!mb8() && cfg.policy != SchedulingPolicy::cpu_avx2_mt && !gpu && !reverse) ||
            (reverse && !routes && (gpu || (cfg.policy != SchedulingPolicy::sla_hybrid &&
                                cfg.policy != SchedulingPolicy::fixed_batch_gpu) ||
                         (cfg.min_gpu_batch < 32 && !(cfg.profile_routes && cfg.min_gpu_batch == 16)))) ||
            (cfg.fixed_eager && (cfg.policy != SchedulingPolicy::fixed_batch_gpu || cfg.max_in_flight != 1)) ||
            cfg.max_in_flight == 0 || cfg.max_in_flight > flights.size() || (raw() && cfg.max_in_flight != 1) ||
            cfg.p99_sla_us == 0 || cfg.max_wait_us > cfg.p99_sla_us || cfg.cpu_quantum == 0 ||
            cfg.max_queued == 0 || cfg.poll_us == 0 || cfg.cpu_batch == 0 || cfg.min_gpu_batch == 0 ||
            cfg.fixed_batch == 0 || !std::isfinite(cfg.gpu_contention_weight) || cfg.gpu_contention_weight < 0) {
            throw std::invalid_argument("invalid scheduler policy options");
        }
        if (!std::isfinite(cfg.shed_cpu_factor) || cfg.shed_cpu_factor <= 0 ||
            cfg.shed_cpu_factor > 1'000 || (fixed_queue() && (cfg.early_shed || cfg.slack_routing)))
            throw std::invalid_argument("invalid shedding or slack policy");
        if (cfg.early_shed) {
            const auto threshold = cfg.shed_cpu_factor * cpu_cost(model.covering(1));
            // Bound duration conversion even for a malformed, very large cost.
            shed_margin = std::chrono::ceil<SchedulerClock::duration>(
                std::chrono::duration<double, std::micro>(std::min(threshold, double(cfg.p99_sla_us)+1)));
        }
        model.covering(cfg.fixed_batch);
        model.covering(cfg.cpu_batch);
        model.covering(cfg.min_gpu_batch);
        planning_sla = cfg.planning_sla_us ? std::min(cfg.planning_sla_us, cfg.p99_sla_us) : cfg.p99_sla_us;
        cpu_only = mb8() || cfg.policy == SchedulingPolicy::cpu_avx2_mt;
        if (cfg.policy == SchedulingPolicy::sla_hybrid) {
            // A GPU batch cannot have a larger budget after queueing or with
            // another GPU batch active. Skip route planning if none fits now.
            const auto impossible = [&](const CostModel& costs, const SchedulerOptions& route) {
                const double max_gpu_us = planning_sla -
                    std::max(cpu_cost(costs.covering(route.cpu_batch)), double(route.gpu_reserve_us));
                return std::none_of(costs.batches.begin(), costs.batches.end(), [&](const auto& batch) {
                    return batch.batch >= route.min_gpu_batch && gpu_cost(batch) <= max_gpu_us;
                });
            };
            cpu_only = impossible(model,cfg) && (!routes || impossible(routes->reverse_cost,reverse_cfg));
        }
    }

    Group gpu_group() const { return reverse ? Group::x25519_mlkem768 : gpu->group(); }
    bool ready(GpuRequest token, bool reversed) const { return reversed ? reverse->batch_ready(token) : gpu->batch_ready(token); }
    bool cleaned(GpuRequest token, bool reversed) const {
        return reversed ? reverse->cleanup_ready(token) : gpu->cleanup_ready(token);
    }

    bool mb8() const { return cfg.policy == SchedulingPolicy::cpu_ifma_mb8; }
    bool raw() const { return cfg.policy == SchedulingPolicy::raw_cupqc_fixed; }
    bool fixed_queue() const { return cfg.policy == SchedulingPolicy::fixed_batch_gpu || raw(); }

    unsigned active_gpu() const {
        return static_cast<unsigned>(std::count_if(flights.begin(), flights.end(), [](const auto& f) { return !!f; }));
    }

    std::size_t size() const {
        auto count = queue.size() + cpu_active;
        for (const auto& flight : flights) if (flight) count += flight->jobs.size();
        return count;
    }

    CompletionStatus terminal(const Job& job, SchedulerTime now) const {
        if (job.cancelled) return CompletionStatus::cancelled;
        if (elapsed(now, job.planned) > cfg.p99_sla_us) return CompletionStatus::timed_out;
        return job.result ? CompletionStatus::success : CompletionStatus::failed;
    }

    using Publications = std::vector<std::pair<Callback, ScheduledResult>>;

    void wipe_discard(Job& job) const {
        if (job.share.empty()) return;
        OPENSSL_cleanse(job.share.data(), job.share.size());
        if (cfg.verify_discard && std::any_of(job.share.begin(), job.share.end(),
                                              [](auto byte) { return byte != 0; }))
            throw std::logic_error("discarded peer buffer was not cleansed");
    }

    void emit(Job& job, CompletionStatus status, SchedulerTime now, std::optional<GpuRequest> token = {}, bool reversed = false) {
        if (status != CompletionStatus::success) {
            job.result.reset();
            job.ecdhe_secret = SecretBytes();
            job.kem.reset();
            // Clear the owned peer buffer before publishing any rejection.
            wipe_discard(job);
            accounting.discarded_bytes += job.share.size();
            if (status == CompletionStatus::shed_early) ++accounting.shed_early;
            if (status == CompletionStatus::overloaded) ++accounting.rejected_overload;
            if (status == CompletionStatus::timed_out) {
                if (job.dispatched == SchedulerTime{}) ++accounting.expired_queued;
                else ++accounting.expired_running;
            }
        }
        ScheduledResult result{job.id, status, job.planned, job.accepted, job.dispatched, now, token,
                               std::move(job.result), reversed};
        if (signal) publications.emplace_back(std::move(job.callback), std::move(result));
        else job.callback(std::move(result));
    }

    static void publish(Publications ready) {
        for (auto& [callback, result] : ready) callback(std::move(result));
    }

    auto lock() const {
        std::unique_lock<std::mutex> guard(mutex, std::defer_lock);
        if (signal) guard.lock();
        return guard;
    }

    void finish(std::shared_ptr<Flight> flight) {
        const auto now = SchedulerClock::now();
        for (auto& job : flight->jobs) emit(*job, terminal(*job, now), now, flight->token, flight->reversed);
    }

    using Pending = std::deque<std::unique_ptr<Job>>;

    bool track_pending_expiry() const { return !signal && (cpu_only || cfg.early_shed); }

    void track_pending_deadline(const Job& job) {
        expiry_scan_at = std::min(expiry_scan_at, job.planned + Microseconds(cfg.p99_sla_us) - shed_margin);
    }

    auto lock_ingress() const {
        std::unique_lock<std::mutex> guard(ingress, std::defer_lock);
        if (signal) guard.lock();
        return guard;
    }

    void accept_inbox() {
        if (!signal) return;
        auto guard = lock_ingress();
        if (inbox.empty()) return;
        if (queue.empty()) {
            queue.swap(inbox);
            return;
        }
        Pending submitted;
        submitted.swap(inbox);
        guard.unlock();
        while (!submitted.empty()) {
            queue.push_back(std::move(submitted.front()));
            submitted.pop_front();
        }
    }

    void dequeued(std::size_t count) {
        if (signal) pending_count.fetch_sub(count, std::memory_order_relaxed);
    }

    std::shared_ptr<Flight> take(Pending& pending, unsigned size) {
        auto flight = std::make_shared<Flight>();
        flight->jobs.reserve(size);
        if (cfg.profile_routes && (gpu || reverse) && &pending == &queue) {
            const auto n = eligible_prefix();
            constexpr std::array<unsigned,6> boundaries{4,8,16,32,48,64};
            const auto bin = std::upper_bound(boundaries.begin(),boundaries.end(),n);
            accounting.eligible[bin-boundaries.begin()] += size;
        }
        const auto dispatched = SchedulerClock::now();
        while (size-- != 0) {
            if (cfg.profile_routes) accounting.wait_sum_us += elapsed(dispatched,pending.front()->planned);
            pending.front()->dispatched = dispatched;
            flight->jobs.push_back(std::move(pending.front()));
            pending.pop_front();
        }
        return flight;
    }

#ifdef HYKEM_BENCH_IFMA
    // One pool task per vector, including the cost of independent padded
    // lanes. Never run a nested parallel region from a TLS worker.
    static void vector_response(Flight& flight, unsigned first, unsigned n, HybridOutput output) {
        constexpr auto group = Group::x25519_mlkem768;
        ShareParts parts[8];
        const Bytes* peers[8];
        Bytes* pubs[8];
        SecretBytes* secrets[8];
        try {
            for (unsigned i=0; i<n; ++i) {
                auto& job=*flight.jobs[first+i];
                parts[i]=decode_share(group, ShareRole::client, job.share);
                peers[i]=&parts[i].ecdhe;
                pubs[i]=&job.ecdhe_public;
                secrets[i]=&job.ecdhe_secret;
            }
            bench::ifma_x25519(peers,pubs,secrets,n);
        } catch (const std::invalid_argument&) {
            // Bad wire length or low-order peer: isolate malformed public
            // inputs without publishing an invalid lane or losing its peers.
            if (n>1) for (unsigned i=0;i<n;++i) vector_response(flight,first+i,1,output);
            return;
        }
        for (unsigned i=0; i<n; ++i) {
            auto& job=*flight.jobs[first+i];
            try {
                auto kem=kem_encaps(group,Backend::liboqs,parts[i].kem);
                auto raw=combine_shared_secret(group,job.ecdhe_secret,kem.shared_secret);
                auto key=output==HybridOutput::prototype_key ? derive_hybrid_key(raw) : SecretBytes();
                auto wire=encode_share(group,ShareRole::server,job.ecdhe_public,kem.ciphertext);
                job.result=ServerResult{std::move(wire),std::move(raw),std::move(key)};
            } catch (...) { job.result.reset(); }
            job.ecdhe_secret=SecretBytes();
        }
    }
#endif

    void post(const std::shared_ptr<Flight>& flight, bool offloaded) {
        const auto count = static_cast<unsigned>(flight->jobs.size());
#ifdef HYKEM_BENCH_IFMA
        if (mb8()) {
            ++accounting.mb8_batches;
            flight->unfinished.store(1, std::memory_order_relaxed);
            const auto task=[flight,count,signal=signal,output=cfg.output] {
                try { vector_response(*flight,0,count,output); }
                catch (...) { for (auto& job : flight->jobs) job->result.reset(); }
                flight->unfinished.store(0,std::memory_order_release);
                if (signal) signal->notify();
            };
            try { workers.post(task); } catch (...) { task(); }
            return;
        }
#endif
        const auto execute = [flight, offloaded, reverse = flight->reversed,
                              signal = signal, output = cfg.output](unsigned first, unsigned last) {
            for (auto i = first; i < last; ++i) {
                auto& job = *flight->jobs[i];
                try {
                    if (offloaded && reverse) {
                        const auto end = job.share.begin() + mlkem768_ek_bytes;
                        job.kem = kem_encaps(job.group, Backend::liboqs, Bytes(job.share.begin(), end));
                    } else if (offloaded) {
                        const auto& definition = spec(job.group);
                        const auto first = job.share.begin() + (definition.kem_first ? definition.kem_public_bytes : 0);
                        Bytes peer(first, first + definition.ecdhe_share_bytes);
                        auto local = ecdhe_keygen(job.group);
                        job.ecdhe_secret = ecdhe_derive(job.group, local, peer);
                        job.ecdhe_public = std::move(local.public_key);
                    } else {
                        job.result = respond(job.group, Backend::liboqs, job.share, nullptr, output);
                    }
                } catch (...) {
                    job.ecdhe_secret = SecretBytes();
                }
            }
            flight->unfinished.fetch_sub(1, std::memory_order_acq_rel);
            if (signal) signal->notify();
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
        const auto count = std::min({std::size_t(cfg.cpu_batch), std::size_t(cfg.cpu_quantum),
                                     pending.size(), cpu_capacity() - cpu_active});
        if (cfg.profile_routes && reverse && &pending == &queue) {
            const auto n = eligible_prefix();
            const auto left = planning_sla - elapsed(SchedulerClock::now(),queue.front()->planned);
            if (n < cfg.min_gpu_batch) accounting.short_prefix += count;
            else if (left <= cfg.gpu_reserve_us || cpu_only) accounting.deadline_limited += count;
            else if (!gpu_available()) accounting.busy += count;
            else accounting.cost_limited += count;
        }
        auto flight = take(pending, static_cast<unsigned>(count));
        cpu.push_back(flight);
        cpu_active += count;
        dequeued(count);
        accounting.cpu_requests += count;
        post(flight, false);
    }

    void gpu_submit(unsigned count, bool reversed = false, Pending* selected = nullptr) {
        auto flight = take(selected ? *selected : queue, count);
        flight->reversed = reversed;
        const auto& definition = spec(gpu_group());
        const auto width = reversed ? x25519_bytes : definition.kem_public_bytes;
        const auto offset = reversed ? definition.kem_public_bytes : (definition.kem_first ? 0 : definition.ecdhe_share_bytes);
        Bytes keys;
        keys.reserve(count * width);
        for (const auto& job : flight->jobs) {
            const auto first = job->share.begin() + offset;
            keys.insert(keys.end(), first, first + width);
        }
        // The common ABI rejects malformed encapsulation keys before launch.
        try {
            const auto id = flight->jobs.front()->id;
            flight->token = reversed ? reverse->submit(id, keys)
                                     : gpu->submit_batch(id, keys.data(), keys.size(), count,
                                                         (raw() || cfg.fixed_eager) ? GpuExecution::eager : GpuExecution::graph);
        } catch (const std::invalid_argument&) {
            if (raw()) {
                dequeued(count);
                finish(std::move(flight));
            } else {
                for (auto& job : flight->jobs) cpu_fallback.push_back(std::move(job));
            }
            return;
        }
        dequeued(count);
        // Slot numbers live in different backend namespaces. At most two
        // logical flights in total, even when both devices return slot 0.
        for (const auto& other : flights) {
            if (other && other->reversed == reversed && other->token->slot == flight->token->slot)
                throw std::logic_error("GPU reused a scheduler-owned slot");
        }
        auto entry = std::find(flights.begin(), flights.end(), nullptr);
        if (entry == flights.end()) throw std::logic_error("in-flight limit exceeded");
        *entry = flight;
        ++accounting.gpu_batches;
        accounting.gpu_requests += count;
        if (reversed) accounting.reverse_requests += count;
        accounting.gpu_tail_batches += count != cfg.fixed_batch && fixed_queue();
        accounting.peak_in_flight = std::max<std::size_t>(accounting.peak_in_flight, active_gpu());
        if (!raw()) post(flight, true);
        if (signal) {
            const auto callback = [](void* context) { static_cast<WorkSignal*>(context)->notify(); };
            if (reversed) reverse->notify_batch(*flight->token, callback, signal.get());
            else gpu->notify_batch(*flight->token, callback, signal.get());
            notifications = true;
        }
    }

    void finish_gpu_results(Flight& flight, const GpuOutput& output) {
        const auto& definition = spec(gpu->group());
        const auto ct_bytes = definition.kem_ciphertext_bytes;
        for (std::size_t i = 0; i < flight.jobs.size(); ++i) {
            auto& job = *flight.jobs[i];
            if (job.ecdhe_secret.size() != definition.ecdhe_secret_bytes) continue;
            SecretBytes kem(mlkem768_secret_bytes);
            std::memcpy(kem.data(), output.secrets.data() + i * mlkem768_secret_bytes, mlkem768_secret_bytes);
            const auto* first = output.ciphertexts.data() + i * ct_bytes;
            try {
                auto combined = combine_shared_secret(job.group, job.ecdhe_secret, kem);
                auto derived = cfg.output == HybridOutput::prototype_key ? derive_hybrid_key(combined) : SecretBytes();
                auto encoded = encode_share(job.group, ShareRole::server, job.ecdhe_public,
                                            Bytes(first, first + ct_bytes));
                job.result = ServerResult{std::move(encoded), std::move(combined), std::move(derived)};
            } catch (...) {}
            job.ecdhe_secret = SecretBytes();
        }
    }

    void finish_reverse_results(Flight& flight) {
        X25519BatchOutput output(static_cast<unsigned>(flight.jobs.size()));
        reverse->wait(*flight.token, output);
        for (std::size_t i = 0; i < flight.jobs.size(); ++i) {
            auto& job = *flight.jobs[i];
            if (!job.kem || !output.accepted(i)) continue;
            try {
                SecretBytes ec(x25519_bytes);
                std::memcpy(ec.data(), output.secrets.data() + i * x25519_bytes, x25519_bytes);
                auto combined = combine_shared_secret(job.group, ec, job.kem->shared_secret);
                auto derived = cfg.output == HybridOutput::prototype_key ? derive_hybrid_key(combined) : SecretBytes();
                const auto* pub = output.public_keys.data() + i * x25519_bytes;
                auto encoded = encode_share(job.group, ShareRole::server, Bytes(pub, pub + x25519_bytes),
                                            job.kem->ciphertext);
                job.result = ServerResult{std::move(encoded), std::move(combined), std::move(derived)};
            } catch (...) {}
            job.kem.reset();
        }
    }

    bool reap() {
        bool progress = false;
        for (auto it = cpu.begin(); it != cpu.end();) {
            if ((*it)->unfinished.load(std::memory_order_acquire) != 0) {
                ++it;
                continue;
            }
            auto completed = std::move(*it);
            it = cpu.erase(it);
            cpu_active -= completed->jobs.size();
            finish(std::move(completed));
            progress = true;
        }
        for (auto& flight : flights) {
            if (!flight) continue;
            const auto token = *flight->token;
            if (!flight->consumed && flight->unfinished.load(std::memory_order_acquire) == 0 && ready(token, flight->reversed)) {
                if (flight->reversed) {
                    finish_reverse_results(*flight);
                } else {
                    const auto count = flight->jobs.size();
                    const auto ct_bytes = spec(gpu_group()).kem_ciphertext_bytes;
                    GpuOutput output{Bytes(count * ct_bytes), SecretBytes(count * mlkem768_secret_bytes)};
                    gpu->wait_batch(token, output.ciphertexts.data(), output.ciphertexts.size(),
                                    output.secrets.data(), output.secrets.size());
                    if (raw()) flight->serial_output.emplace(std::move(output));
                    else finish_gpu_results(*flight, output);
                }
                flight->consumed = true;
                progress = true;
            }
            if (flight->consumed && (flight->cpu_posted || cleaned(token, flight->reversed))) {
                if (raw()) {
                    // The fixed Eager control starts CPU work after the GPU and
                    // wipe complete, and retires it before taking another batch.
                    if (!flight->cpu_posted) {
                        flight->cpu_posted = true;
                        post(flight, true);
                        progress = true;
                    }
                    if (flight->unfinished.load(std::memory_order_acquire) != 0) continue;
                    finish_gpu_results(*flight, *flight->serial_output);
                    flight->serial_output.reset();
                }
                finish(std::exchange(flight, nullptr));
                progress = true;
            }
        }
        return progress;
    }

    bool gpu_available() const {
        if ((!gpu && !reverse) || active_gpu() >= cfg.max_in_flight) return false;
        // A consumed flight still owns its generation until cleanup and
        // publication. Avoid acquiring that slot before reap() releases it.
        return std::none_of(flights.begin(), flights.end(), [](const auto& f) { return f && f->consumed; });
    }

    unsigned eligible_prefix() const {
        const auto group = gpu_group();
        const auto wire_bytes = spec(group).client_share_bytes;
        unsigned count = 0;
        for (const auto& job : queue) {
            if (job->group != group || job->share.size() != wire_bytes ||
                count == model.batches.back().batch) break;
            ++count;
        }
        return count;
    }

    // Keep CPU order intact. For each bucket, walk back from the newest
    // submissions, checking the soft deadline of *each* eligible request.
    // No key bytes enter route selection. Splits share the same two slots.
    bool dispatch_slack() {
        if (!gpu_available() || queue.size() < cfg.min_gpu_batch) return false;
        const auto now = SchedulerClock::now();
        const auto active = active_gpu();
        const auto group = gpu_group();
        const auto width = spec(group).client_share_bytes;
        double best_rate = 0;
        bool reversed = false;
        candidate.clear();
        const auto consider = [&](const CostModel& costs, const SchedulerOptions& options, bool rev) {
            const double reserve = std::max(cpu_cost(costs.covering(options.cpu_batch)),
                                            double(options.gpu_reserve_us));
            unsigned previous = 0;
            for (const auto& b : costs.batches) {
                const auto lower = std::max(previous+1, options.min_gpu_batch);
                previous = b.batch;
                if (lower > b.batch) continue;
                if (lower > queue.size()) break;
                const double finish = gpu_cost(b) * (1 + options.gpu_contention_weight * active);
                if (b.batch / finish <= best_rate || reserve + finish > planning_sla) continue;
                eligible.clear();
                double remaining = planning_sla;
                for (auto i = queue.size(); i && eligible.size() < b.batch; ) {
                    const auto& job = *queue[--i];
                    if (job.group != group || job.share.size() != width) continue;
                    const double left = planning_sla - elapsed(now, job.planned);
                    if (left < reserve + finish) continue;
                    eligible.push_back(i);
                    remaining = std::min(remaining, left);
                }
                const auto n = static_cast<unsigned>(eligible.size());
                if (n < lower || n / finish <= best_rate) continue;
                // Preserve V10's CPU alternative and contention comparison.
                if (choose_gpu_batch(costs, options, n, remaining, cpu_active, active) != n) continue;
                candidate = eligible;
                reversed = rev;
                best_rate = n / finish;
            }
        };
        if (gpu) consider(model, cfg, false);
        if (routes) consider(routes->reverse_cost, reverse_cfg, true);
        else if (reverse) consider(model, cfg, true);
        if (candidate.empty()) return false;
        Pending selected;
        // Indices descend, so removing a newer item preserves all older indices.
        for (auto i : candidate) {
            selected.push_front(std::move(queue[i]));
            queue.erase(queue.begin()+i);
        }
        gpu_submit(static_cast<unsigned>(selected.size()), reversed, &selected);
        return true;
    }

    bool dispatch_cpu() {
        if (cpu_active >= cpu_capacity()) return false;
        cpu_submit(queue);
        return true;
    }

    bool dispatch() {
        if (!cpu_fallback.empty() && cpu.empty()) {
            cpu_submit(cpu_fallback);
            return true;
        }
        if (queue.empty()) return false;
        if (mb8() && queue.size()<8 && SchedulerClock::now()<queue.front()->planned+Microseconds(cfg.max_wait_us))
            return false;
        if (cpu_only) return dispatch_cpu();
        if (cfg.slack_routing) return dispatch_slack() || dispatch_cpu();
        const auto age = elapsed(SchedulerClock::now(), queue.front()->planned);
        const auto remaining = planning_sla - age;
        if (reverse && !routes && !fixed_queue()) {
            // Never hold work to form a reverse batch. A ready prefix can
            // still go to the GPU after max_wait_us if it has deadline slack.
            if (queue.size() >= cfg.min_gpu_batch && remaining > cfg.gpu_reserve_us && gpu_available()) {
                const auto count = choose_gpu_batch(model, cfg, eligible_prefix(), remaining, cpu_active, active_gpu());
                if (count != 0) {
                    gpu_submit(count, true);
                    return true;
                }
            }
            return dispatch_cpu();
        }
        const bool within_grouping_window = age < cfg.max_wait_us;
        const bool plan_gpu = cfg.policy == SchedulingPolicy::sla_hybrid && remaining > cfg.gpu_reserve_us &&
                              (within_grouping_window || (cfg.allow_late_ready_gpu_batch &&
                               queue.size() >= cfg.fixed_batch && active_gpu() == 0)) && gpu_available();
        const bool plan_reverse = routes && queue.size() >= reverse_cfg.min_gpu_batch &&
                                  remaining > reverse_cfg.gpu_reserve_us && gpu_available();
        const auto available = fixed_queue() || plan_gpu || plan_reverse ? eligible_prefix() : 0;
        if (fixed_queue() && available != 0) {
            if (gpu_available() && (available >= cfg.fixed_batch || age >= cfg.max_wait_us)) {
                gpu_submit(std::min(available, cfg.fixed_batch), reverse != nullptr);
                return true;
            }
            return false;
        }
        if (raw()) {
            auto rejected = std::move(queue.front());
            queue.pop_front();
            dequeued(1);
            emit(*rejected, CompletionStatus::failed, SchedulerClock::now());
            return true;
        }

        // Do not build another queue on a busy GPU after the grouping
        // window. An idle GPU may still take one full, already ready batch.
        unsigned forward_n = 0;
        if (plan_gpu && (within_grouping_window || available >= cfg.fixed_batch)) {
            const auto candidate = within_grouping_window ? available : cfg.fixed_batch;
            const auto count = choose_gpu_batch(model, cfg, candidate, remaining, cpu_active, active_gpu());
            if (within_grouping_window || count == cfg.fixed_batch) forward_n = count;
        }
        const auto reverse_n = plan_reverse ? choose_gpu_batch(routes->reverse_cost, reverse_cfg,
            available, remaining, cpu_active, active_gpu()) : 0;
        // The same contention multiplier applies to both rate estimates.
        if (reverse_n && (!forward_n || reverse_n * gpu_cost(model.covering(forward_n)) >
                           forward_n * gpu_cost(routes->reverse_cost.covering(reverse_n)))) {
            gpu_submit(reverse_n, true);
            return true;
        }
        if (forward_n) {
            gpu_submit(forward_n);
            return true;
        }
        return dispatch_cpu();
    }

    std::size_t cpu_capacity() const {
        return std::max<std::size_t>(cfg.cpu_batch, workers.size() * cfg.cpu_quantum);
    }

    void drain_gpu() {
        if (reverse) reverse->drain();
        if (notifications && gpu) gpu->drain_notifications();
        notifications = false;
        if (gpu) gpu->drain_cleanup();
    }

    CpuWorkers& workers;
    GpuBackend* gpu;
    ReverseSplitBackend* reverse;
    CostModel model;
    SchedulerOptions cfg;
    std::optional<AdaptiveRoutes> routes;
    SchedulerOptions reverse_cfg;
    const std::shared_ptr<WorkSignal> signal;
    SchedulerClock::duration shed_margin{};
    std::vector<std::size_t> candidate, eligible;
    std::size_t ingress_rejected = 0, ingress_discarded = 0;
    unsigned planning_sla = 0;
    bool cpu_only = false;
    // A lower bound on the next deadline in the coordinator-owned CPU queue.
    // Dispatch may leave an earlier value behind. Cancellation forces a scan.
    SchedulerTime expiry_scan_at = SchedulerTime::max();
    mutable std::mutex mutex, ingress;
    Pending inbox;
    std::atomic<std::size_t> pending_count{0};
    std::size_t ingress_peak = 0;
    Publications publications;
    bool notifications = false;
    SchedulerStats accounting;
    Pending queue, cpu_fallback;
    std::deque<std::shared_ptr<Flight>> cpu;
    std::size_t cpu_active = 0;
    std::array<std::shared_ptr<Flight>, 2> flights{};
    RequestId next_id = 0;
};

HybridScheduler::HybridScheduler(CpuWorkers& workers, GpuBackend* gpu, CostModel model, SchedulerOptions options,
                                 ReverseSplitBackend* reverse, std::optional<AdaptiveRoutes> routes)
    : state_(std::make_unique<State>(workers, gpu, std::move(model), options, reverse, std::move(routes))) {}

HybridScheduler::~HybridScheduler() {
    // Explicit drain publishes outstanding results. Destruction discards
    // queued requests and retires any previously enqueued CUDA generation.
    if (outstanding() != 0) {
        try { state_->workers.drain(); } catch (...) {}
    }
    for (auto& flight : state_->flights) {
        if (!flight || flight->reversed || flight->consumed) continue;
        try {
            Bytes ct(flight->jobs.size() * spec(state_->gpu->group()).kem_ciphertext_bytes);
            SecretBytes ss(flight->jobs.size() * mlkem768_secret_bytes);
            state_->gpu->wait_batch(*flight->token, ct.data(), ct.size(), ss.data(), ss.size());
        } catch (...) {}
    }
    try { state_->drain_gpu(); } catch (...) {}
}

RequestId HybridScheduler::submit(Group group, Bytes share, SchedulerTime planned, Callback callback) {
    auto& s = *state_;
    auto guard = s.lock_ingress();
    if (s.mb8() && group != Group::x25519_mlkem768)
        throw std::invalid_argument("MB8 only supports X25519MLKEM768");
    if (!callback || s.next_id == std::numeric_limits<RequestId>::max()) {
        throw std::invalid_argument("invalid scheduler submission");
    }
    spec(group);
    const auto now = SchedulerClock::now();
    if (planned > now) throw std::invalid_argument("arrival is in the future");
    auto job = std::make_unique<State::Job>(State::Job{++s.next_id, group, std::move(share), planned, now,
                                                      {}, std::move(callback), false, {}, {}, SecretBytes(), {}});
    const auto id = job->id;
    if (s.signal) {
        if (s.pending_count.load(std::memory_order_relaxed) >= s.cfg.max_queued) {
            ++s.ingress_rejected;
            s.wipe_discard(*job);
            s.ingress_discarded += job->share.size();
            guard.unlock();
            job->callback({id, CompletionStatus::overloaded, planned, now, {}, now, {}, {}});
            return id;
        }
        const bool notify = s.inbox.empty();
        s.inbox.push_back(std::move(job));
        const auto count = s.pending_count.fetch_add(1, std::memory_order_relaxed) + 1;
        s.ingress_peak = std::max(s.ingress_peak, count);
        guard.unlock();
        if (notify) s.signal->notify();
    } else if (s.queue.size() + s.cpu_fallback.size() >= s.cfg.max_queued) {
        s.emit(*job, CompletionStatus::overloaded, now);
    } else {
        s.queue.push_back(std::move(job));
        if (s.track_pending_expiry()) s.track_pending_deadline(*s.queue.back());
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
    auto guard = s.lock();
    if (s.signal) {
        auto input = s.lock_ingress();
        s.signal->notify();
        if (mark(s.inbox)) return true;
    }
    if (mark(s.queue) || mark(s.cpu_fallback)) {
        if (s.track_pending_expiry()) s.expiry_scan_at = SchedulerTime::min();
        return true;
    }
    for (const auto& flight : s.cpu) if (mark(flight->jobs)) return true;
    for (const auto& flight : s.flights) if (flight && mark(flight->jobs)) return true;
    return false;
}

bool HybridScheduler::poll() {
    auto& s = *state_;
    auto guard = s.lock();
    s.accept_inbox();
    bool progress = s.reap();
    const auto prune = [&] {
        const auto now = SchedulerClock::now();
        const bool track_expiry = s.track_pending_expiry();
        if (track_expiry && now < s.expiry_scan_at) return;
        s.expiry_scan_at = SchedulerTime::max();
        const auto expire = [&](auto& items) {
            for (auto it = items.begin(); it != items.end();) {
                const auto remaining = Microseconds(s.cfg.p99_sla_us) - (now - (*it)->planned);
                if ((*it)->cancelled || remaining < s.shed_margin) {
                    auto job = std::move(*it);
                    it = items.erase(it);
                    s.dequeued(1);
                    const auto status = !job->cancelled && remaining >= SchedulerClock::duration::zero()
                        ? CompletionStatus::shed_early : s.terminal(*job, now);
                    s.emit(*job, status, now);
                    progress = true;
                } else {
                    if (track_expiry) s.track_pending_deadline(**it);
                    ++it;
                }
            }
        };
        expire(s.queue);
        expire(s.cpu_fallback);
    };
    prune();
    // Limit each turn so future arrivals are observed even with deep queues.
    const auto budget = s.workers.size() + s.flights.size();
    for (std::size_t i = 0; i < budget; ++i) {
        // A previous CUDA submission in this turn may have used up the head's slack.
        if (i && s.cfg.early_shed) prune();
        if (!s.dispatch()) break;
        progress = true;
    }
    if (s.signal) {
        auto ready = std::move(s.publications);
        guard.unlock();
        if (!ready.empty()) s.publish(std::move(ready));
        if (progress) s.signal->notify();
    }
    return s.workers.run_one() || progress;
}

void HybridScheduler::drain() {
    while (outstanding()) if (!poll()) std::this_thread::sleep_for(Microseconds(state_->cfg.poll_us));
    state_->workers.drain();
    state_->drain_gpu();
}

std::size_t HybridScheduler::outstanding() const {
    auto guard = state_->lock();
    auto input = state_->lock_ingress();
    return state_->size() + state_->cpu_fallback.size() + state_->inbox.size();
}

std::size_t HybridScheduler::queued() const {
    auto guard = state_->lock();
    if (state_->signal) return state_->pending_count.load(std::memory_order_relaxed);
    return state_->queue.size() + state_->cpu_fallback.size();
}

SchedulerStats HybridScheduler::stats() const {
    auto guard = state_->lock();
    auto stats = state_->accounting;
    auto input = state_->lock_ingress();
    stats.peak_queue = std::max(stats.peak_queue, state_->ingress_peak);
    stats.rejected_overload += state_->ingress_rejected;
    stats.discarded_bytes += state_->ingress_discarded;
    return stats;
}

std::shared_ptr<WorkSignal> HybridScheduler::work_signal() const { return state_->signal; }

SchedulerTime HybridScheduler::next_wake() const {
    const auto& s = *state_;
    auto guard = s.lock();
    {
        auto input = s.lock_ingress();
        if (!s.inbox.empty()) return SchedulerClock::now();
    }
    auto wake = SchedulerTime::max();
    for (const auto& job : s.queue) wake = std::min(wake, job->planned + Microseconds(s.cfg.p99_sla_us) - s.shed_margin);
    for (const auto& job : s.cpu_fallback) wake = std::min(wake, job->planned + Microseconds(s.cfg.p99_sla_us) - s.shed_margin);
    if ((s.mb8() || (s.fixed_queue() && s.gpu_available())) && !s.queue.empty()) {
        wake = std::min(wake, s.queue.front()->planned + Microseconds(s.cfg.max_wait_us));
    }
    return wake;
}

}  // namespace hykem
