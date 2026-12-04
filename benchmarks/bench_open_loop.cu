#include "hykem/scheduler.hpp"

#include <oqs/oqs.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

namespace {

using namespace hykem;
using Clock = SchedulerClock;
using Us = std::chrono::microseconds;
constexpr auto group = Group::x25519_mlkem768;
constexpr std::array policies{SchedulingPolicy::cpu_avx2_mt, SchedulingPolicy::fixed_batch_gpu,
                              SchedulingPolicy::sla_hybrid};
constexpr std::array full_policies{SchedulingPolicy::cpu_avx2_mt, SchedulingPolicy::sla_hybrid,
                                   SchedulingPolicy::sla_full_gpu};
constexpr std::array scenario_names{"Steady", "Burst", "Load-Shift"};

struct Config {
    std::string affinity;
    std::vector<unsigned> rates, slas;
    SchedulerOptions scheduler{};
    unsigned duration, rounds, seed, key_pool, burst_period, burst_on, sample_interval;
    double burst_peak, shift_low, shift_high_fraction, growth_limit, min_success, max_timeout;
};

class Fields {
public:
    explicit Fields(const std::string& path) {
        std::ifstream input(path);
        if (!input) throw std::runtime_error("cannot read benchmark config " + path);
        std::string line;
        while (std::getline(input, line)) {
            std::istringstream row(line.substr(0, line.find('#')));
            std::string key;
            if (!(row >> key)) continue;
            if (!data_.emplace(key, std::vector<std::string>{std::istream_iterator<std::string>(row), {}}).second) {
                throw std::invalid_argument("duplicate benchmark field " + key);
            }
        }
    }

    std::string word(const char* key) {
        auto values = take(key);
        if (values.size() != 1) throw std::invalid_argument(std::string("expected one value for ") + key);
        return values.front();
    }

    double number(const char* key) {
        const auto text = word(key);
        std::size_t end;
        const auto n = std::stod(text, &end);
        if (end != text.size() || !std::isfinite(n) || n < 0) throw std::invalid_argument(std::string("invalid ") + key);
        return n;
    }

    unsigned integer(const char* key) { return parse_uint(word(key)); }

    std::vector<unsigned> integers(const char* key) {
        std::vector<unsigned> out;
        for (const auto& text : take(key)) out.push_back(parse_uint(text));
        if (out.empty() || !std::is_sorted(out.begin(), out.end()) ||
            std::adjacent_find(out.begin(), out.end()) != out.end()) {
            throw std::invalid_argument("rates and SLAs must be nonempty and strictly increasing");
        }
        return out;
    }

    void assert_consumed() const {
        if (!data_.empty()) throw std::invalid_argument("unknown benchmark field " + data_.begin()->first);
    }

private:
    static unsigned parse_uint(const std::string& text) {
        if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("expected an unsigned integer");
        }
        const auto n = std::stoul(text);
        if (n > 1000000000) throw std::invalid_argument("numeric option exceeds limit");
        return static_cast<unsigned>(n);
    }

    std::vector<std::string> take(const char* key) {
        const auto at = data_.find(key);
        if (at == data_.end()) throw std::invalid_argument(std::string("missing benchmark field ") + key);
        auto values = std::move(at->second);
        data_.erase(at);
        return values;
    }

    std::unordered_map<std::string, std::vector<std::string>> data_;
};

Config load_config(const std::string& path) {
    Fields f(path);
    Config c{};
    c.affinity = f.word("cpu_affinity");
    c.rates = f.integers("rates");
    c.slas = f.integers("sla_us");
    c.duration = f.integer("duration_us");
    c.rounds = f.integer("rounds");
    c.seed = f.integer("seed");
    c.key_pool = f.integer("key_pool");
    c.scheduler.max_wait_us = f.integer("max_wait_us");
    c.scheduler.fixed_batch = f.integer("fixed_batch");
    c.scheduler.min_gpu_batch = f.integer("min_gpu_batch");
    c.scheduler.cpu_batch = f.integer("cpu_batch");
    c.scheduler.cpu_quantum = f.integer("cpu_quantum");
    c.scheduler.max_queued = f.integer("max_queued");
    c.scheduler.max_in_flight = f.integer("max_in_flight");
    c.scheduler.poll_us = f.integer("poll_us");
    c.scheduler.gpu_contention_weight = f.number("gpu_contention_weight");
    c.burst_period = f.integer("burst_period_us");
    c.burst_on = f.integer("burst_on_us");
    c.burst_peak = f.number("burst_peak_multiplier");
    c.shift_low = f.number("shift_low_multiplier");
    c.shift_high_fraction = f.number("shift_high_fraction");
    c.sample_interval = f.integer("backlog_sample_us");
    c.growth_limit = f.number("backlog_growth_limit");
    c.min_success = f.number("min_success_ratio");
    c.max_timeout = f.number("max_timeout_ratio");
    f.assert_consumed();
    if (!c.key_pool || !c.rounds || !c.duration || !c.burst_on || c.burst_on >= c.burst_period ||
        c.burst_peak * c.burst_on >= c.burst_period || c.shift_low >= 1 ||
        c.shift_high_fraction <= 0 || c.shift_high_fraction >= 1 || !c.sample_interval ||
        c.duration / c.sample_interval < 8 || !c.rates.front() || !c.slas.front() ||
        c.min_success > 1 || c.max_timeout > 1) throw std::invalid_argument("invalid open-loop configuration");
    return c;
}

double us(Clock::duration dt) { return std::chrono::duration<double, std::micro>(dt).count(); }

std::vector<Us> arrival_trace(unsigned scenario, unsigned rate, unsigned round, const Config& config) {
    std::seed_seq seed{config.seed, scenario, rate, round};
    std::mt19937_64 random(seed);
    std::exponential_distribution<double> unit(1.0);
    std::vector<Us> trace;
    const auto poisson = [&](double begin, double end, double multiplier) {
        if (multiplier <= 0 || begin >= end) return;
        const double mean_gap_us = 1e6 / (rate * multiplier);
        for (double t = begin + mean_gap_us * unit(random); t < end; t += mean_gap_us * unit(random)) {
            trace.emplace_back(static_cast<Us::rep>(t));
        }
    };
    if (scenario == 0) {
        poisson(0,config.duration,1);
    } else if (scenario == 1) {
        const double off = (config.burst_period - config.burst_peak * config.burst_on) /
                           (config.burst_period - config.burst_on);
        for (std::uint64_t start = 0; start < config.duration; start += config.burst_period) {
            const auto end = std::min<std::uint64_t>(start + config.burst_period, config.duration);
            const auto pulse = std::min<std::uint64_t>(start + config.burst_on, end);
            poisson(start,pulse,config.burst_peak);
            poisson(pulse,end,off);
        }
    } else {
        const double after_low = config.duration * (1-config.shift_high_fraction)/2;
        const double after_high = config.duration - after_low;
        const double high = (1-(1-config.shift_high_fraction)*config.shift_low)/config.shift_high_fraction;
        poisson(0,after_low,config.shift_low);
        poisson(after_low,after_high,high);
        poisson(after_high,config.duration,config.shift_low);
    }
    if (trace.empty()) throw std::runtime_error("empty arrival trace");
    return trace;
}

double quantile(const std::vector<double>& sorted, double p) {
    const double rank = (sorted.size() - 1) * p;
    const auto i = static_cast<std::size_t>(rank);
    return sorted[i] + (rank-i) * (sorted[std::min(i+1,sorted.size()-1)]-sorted[i]);
}

struct Sample {
    Clock::time_point planned, accepted, dispatched, completed;
    CompletionStatus status = CompletionStatus::failed;
    bool gpu = false;
};

void run(CpuWorkers& workers, GpuBackend& gpu, const CostModel& cost, Config const& cfg,
         const std::vector<Bytes>& keys, const std::vector<Us>& trace,
         unsigned scenario, unsigned rate, unsigned sla, unsigned round, SchedulingPolicy policy,
         std::ostream& output, std::ostream* raw) {
    auto opts = cfg.scheduler;
    opts.policy = policy;
    opts.p99_sla_us = sla;
    std::vector<Sample> samples(trace.size());
    HybridScheduler scheduler(workers, policy == SchedulingPolicy::cpu_avx2_mt ? nullptr : &gpu, cost, opts);
    std::size_t next = 0, complete = 0;
    const auto invalid_cpu = workers.background_cpu_ns();
    const auto cpu_start = current_thread_cpu_ns();
    const auto start = Clock::now(), end = start + Us(cfg.duration);
    auto next_sample = start;
    std::vector<double> backlog;
    backlog.reserve(cfg.duration/cfg.sample_interval + 1);
    while (next < trace.size() || scheduler.outstanding() || Clock::now() < end) {
        const auto now = Clock::now();
        // The immutable trace carries arrivals that occurred while the
        // coordinator was occupied. All latencies start at their planned time.
        while (next < trace.size() && start + trace[next] <= now) {
            const auto index = next++;
            scheduler.submit(group, keys[index % keys.size()], start + trace[index], [&,index](ScheduledResult result) {
                samples[index] = {result.planned,result.accepted,result.dispatched,result.completed,
                                  result.status,result.token.has_value()};
                ++complete;
            });
        }
        const bool progress = scheduler.poll();
        const auto advanced = Clock::now();
        if (advanced >= next_sample && next_sample < end) {
            // Each sampling point includes arrivals due but still unpublished.
            const auto due = std::upper_bound(trace.begin(), trace.end(),
                std::chrono::duration_cast<Us>(advanced-start));
            backlog.push_back(scheduler.outstanding() +
                              static_cast<std::size_t>(due-trace.begin()) - next);
            next_sample += Us(cfg.sample_interval);
            if (next_sample < advanced) next_sample = advanced + Us(cfg.sample_interval);
        }
        if (!progress) {
            auto wake = advanced + Us(cfg.scheduler.poll_us);
            if (next < trace.size()) wake = std::min(wake,start+trace[next]);
            if (advanced < end) wake = std::min(wake,end);
            std::this_thread::sleep_until(wake);
        }
    }
    scheduler.drain();
    const auto stop = Clock::now();
    const auto cpu_ns = current_thread_cpu_ns() - cpu_start + workers.background_cpu_ns() - invalid_cpu;
    if (complete != trace.size() || backlog.size()<4) throw std::runtime_error("incomplete arrival run");

    std::vector<double> latency, submitted_lag, queue_age;
    latency.reserve(samples.size());
    submitted_lag.reserve(samples.size());
    queue_age.reserve(samples.size());
    std::size_t ok=0, timeout=0, overloaded=0, invalid=0, gpu_ok=0;
    for (std::size_t i=0; i<samples.size(); ++i) {
        const auto& s = samples[i];
        ok += s.status == CompletionStatus::success;
        timeout += s.status == CompletionStatus::timed_out;
        overloaded += s.status == CompletionStatus::overloaded;
        invalid += s.status == CompletionStatus::failed || s.status == CompletionStatus::cancelled;
        gpu_ok += s.gpu && s.status == CompletionStatus::success;
        latency.push_back(us(s.completed-s.planned));
        submitted_lag.push_back(us(s.accepted-s.planned));
        if (s.dispatched != Clock::time_point{}) queue_age.push_back(us(s.dispatched-s.planned));
        if (raw) {
            *raw << scenario_names[scenario] << ',' << policy_name(policy) << ',' << rate << ',' << sla << ','
                 << round << ',' << i+1 << ',' << us(s.planned-start) << ',' << us(s.accepted-start) << ','
                 << us(s.accepted-s.planned) << ','
                 << (s.dispatched == Clock::time_point{} ? -1 : us(s.dispatched-start)) << ','
                 << us(s.completed-start) << ',' << (int)s.status << ',' << s.gpu << '\n';
        }
    }
    std::sort(latency.begin(),latency.end());
    std::sort(submitted_lag.begin(),submitted_lag.end());
    std::sort(queue_age.begin(),queue_age.end());
    const auto average = [&](std::size_t first,std::size_t last) {
        return std::accumulate(backlog.begin()+first,backlog.begin()+last,0.0)/(last-first);
    };
    const auto n = backlog.size(), quarter = n/4;
    const double late_growth = average(n-quarter,n) - average(n-2*quarter,n-quarter);
    const double ok_ratio = double(ok)/trace.size(), timeout_ratio=double(timeout)/trace.size();
    const auto p99 = quantile(latency,.99);
    const bool stable = late_growth <= cfg.growth_limit && ok_ratio >= cfg.min_success;
    const bool sustainable = stable && p99 <= sla && timeout_ratio <= cfg.max_timeout;
    const auto& s = scheduler.stats();
    output << cost.arch << ',' << scenario_names[scenario] << ',' << policy_name(policy) << ',' << sla << ','
           << rate << ',' << round << ',' << trace.size() << ',' << cfg.duration << ',' << us(stop-start)
           << ',' << trace.size()/(cfg.duration/1e6) << ',' << ok << ',' << ok/(us(stop-start)/1e6)
           << ',' << quantile(latency,.5) << ',' << quantile(latency,.95) << ',' << p99
           << ',' << timeout_ratio << ',' << double(overloaded)/trace.size() << ',' << invalid
           << ',' << cpu_ns/1000.0/trace.size() << ',' << double(s.gpu_requests)/trace.size()
           << ',' << (ok ? double(gpu_ok)/ok : 0) << ',' << s.gpu_batches << ',' << s.peak_in_flight << ',' << s.peak_queue
           << ',' << late_growth << ',' << stable << ',' << sustainable
           << ',' << quantile(submitted_lag,.5) << ',' << quantile(submitted_lag,.99)
           << ',' << submitted_lag.back() << ',' << (queue_age.empty() ? 0 : quantile(queue_age,.99)) << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << "Options: --config FILE --model FILE --full-model FILE --x25519 VARIANT --output CSV --trace CSV\n"
                         "X25519 variants: x25519_v1, x25519_int32, x25519_ladder2, x25519_ladder4_fast\n";
            return 0;
        }
        std::string config = HYKEM_OPEN_CONFIG, model_path = HYKEM_COST_MODEL, full_path, output_path, trace_path;
        std::optional<X25519Implementation> x25519;
        for (int i=1; i<argc; ++i) {
            const std::string arg = argv[i];
            if (++i == argc) throw std::invalid_argument("missing argument for " + arg);
            if (arg=="--config") config=argv[i];
            else if (arg=="--model") model_path=argv[i];
            else if (arg=="--full-model") full_path=argv[i];
            else if (arg=="--x25519") x25519=parse_x25519_implementation(argv[i]);
            else if (arg=="--output") output_path=argv[i];
            else if (arg=="--trace") trace_path=argv[i];
            else throw std::invalid_argument("unknown option " + arg);
        }
        if (x25519 && full_path.empty()) throw std::invalid_argument("--x25519 requires --full-model");
        auto cfg = load_config(config);
        const auto model = CostModel::load(model_path);
        const auto cpus = cpu_affinity();
        std::ostringstream affinity;
        for (const auto c : cpus) affinity << (affinity.tellp() ? "," : "") << c;
        if (cpus.size()!=4 || affinity.str()!=cfg.affinity) {
            throw std::invalid_argument("run with taskset -c " + cfg.affinity);
        }
#ifndef OQS_ENABLE_KEM_ml_kem_768_x86_64
        throw std::runtime_error("liboqs AVX2 implementation unavailable");
#else
        if (!OQS_CPU_has_extension(OQS_CPU_EXT_AVX2) || !OQS_CPU_has_extension(OQS_CPU_EXT_BMI2) ||
            !OQS_CPU_has_extension(OQS_CPU_EXT_POPCNT)) throw std::runtime_error("expected liboqs AVX2 dispatch");
#endif
        int device = 0;
        cudaDeviceProp property{};
        if (cudaGetDevice(&device)!=cudaSuccess || cudaGetDeviceProperties(&property,device)!=cudaSuccess) {
            throw std::runtime_error("read CUDA device for cost model");
        }
        if (model.arch != "sm_" + std::to_string(property.major) + std::to_string(property.minor)) {
            throw std::invalid_argument("cost model architecture does not match the CUDA device");
        }
        std::vector<Bytes> keys;
        keys.reserve(cfg.key_pool);
        for (unsigned i=0; i<cfg.key_pool; ++i) keys.push_back(generate_client(group,Backend::liboqs).share);
        GpuBackend gpu(GpuImplementation::cuda_v2, model.buckets());
        std::optional<CostModel> full_model;
        std::optional<GpuBackend> full_gpu;
        if (!full_path.empty()) {
            full_model = CostModel::load(full_path);
            if (full_model->arch != model.arch || full_model->buckets() != model.buckets()) {
                throw std::invalid_argument("full and split cost models must have the same architecture and buckets");
            }
            full_gpu.emplace(GpuImplementation::cuda_v2, full_model->buckets(), false,
                             GpuOffloadMode::full_hybrid, false, x25519.value_or(default_x25519_implementation));
        }
        const auto& routes = full_model ? full_policies : policies;
        CpuWorkers workers(cpus);
        std::ofstream file, trace_file;
        if (!output_path.empty()) file.open(output_path);
        if (!trace_path.empty()) trace_file.open(trace_path);
        if ((!output_path.empty() && !file) || (!trace_path.empty() && !trace_file)) {
            throw std::runtime_error("open output CSV");
        }
        auto& output = output_path.empty() ? std::cout : file;
        output << "arch,scenario,policy,sla_us,target_rate,round,arrivals,arrival_window_us,total_wall_us,offered_rate,"
                  "successes,goodput,p50_us,p95_us,p99_us,timeout_ratio,overload_ratio,failed,cpu_core_us_per_request,"
                  "gpu_offload_ratio,gpu_success_ratio,gpu_batches,peak_gpu_in_flight,peak_queue,late_backlog_growth,"
                  "stable,sustainable,submit_lag_p50_us,submit_lag_p99_us,submit_lag_max_us,queue_p99_us\n";
        if (trace_file.is_open()) trace_file << "scenario,policy,target_rate,sla_us,round,sequence,planned_us,"
                                               "accepted_us,submit_lag_us,dispatched_us,completed_us,status,gpu\n";
        for (unsigned scenario=0; scenario<scenario_names.size(); ++scenario) {
            for (const auto rate : cfg.rates) {
                for (unsigned round=1; round<=cfg.rounds; ++round) {
                    const auto trace=arrival_trace(scenario,rate,round,cfg);
                    for (const auto sla : cfg.slas) {
                        for (unsigned i=0; i<routes.size(); ++i) {
                            const auto p=routes[(i+round-1)%routes.size()];
                            const bool full = p == SchedulingPolicy::sla_full_gpu;
                            run(workers,full ? *full_gpu : gpu, full ? *full_model : model,
                                cfg,keys,trace,scenario,rate,sla,round,p,output,
                                trace_file.is_open() ? &trace_file : nullptr);
                        }
                    }
                }
                output.flush();
            }
        }
        if (!output) throw std::runtime_error("write open-loop results");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
