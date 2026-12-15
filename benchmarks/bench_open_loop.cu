#include "hykem/scheduler.hpp"
#include "hykem/reverse_split.hpp"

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
#include <string_view>
#include <thread>
#include <unordered_map>

namespace {

using namespace hykem;
using Clock = SchedulerClock;
using Us = std::chrono::microseconds;
constexpr std::array scenario_names{"Steady", "Burst", "Load-Shift"};

struct Config {
    bool budget_suite = false;
    std::string affinity;
    std::vector<unsigned> rates, slas;
    SchedulerOptions scheduler{};
    unsigned p256_two_core_2ms_gpu_reserve_us, reverse_min_gpu_batch, reverse_gpu_reserve_us;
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

    double number(const char* key, double fallback) { return data_.count(key) ? number(key) : fallback; }
    bool flag(const char* key) {
        const auto value = integer(key,0);
        if (value > 1) throw std::invalid_argument(std::string("expected 0 or 1 for ") + key);
        return value != 0;
    }
    unsigned integer(const char* key) { return parse_uint(word(key)); }
    unsigned integer(const char* key, unsigned fallback) { return data_.count(key) ? integer(key) : fallback; }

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

    static unsigned parse_uint(const std::string& text) {
        if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("expected an unsigned integer");
        }
        const auto n = std::stoul(text);
        if (n > 1000000000) throw std::invalid_argument("numeric option exceeds limit");
        return static_cast<unsigned>(n);
    }

private:
    std::vector<std::string> take(const char* key) {
        const auto at = data_.find(key);
        if (at == data_.end()) throw std::invalid_argument(std::string("missing benchmark field ") + key);
        auto values = std::move(at->second);
        data_.erase(at);
        return values;
    }

    std::unordered_map<std::string, std::vector<std::string>> data_;
};

Config load_config(const std::string& path, Group group) {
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
    c.reverse_min_gpu_batch = f.integer("reverse_min_gpu_batch", reverse_min_gpu_batch);
    if (c.reverse_min_gpu_batch < 32) throw std::invalid_argument("reverse_min_gpu_batch must be at least 32");
    c.scheduler.early_shed = f.flag("early_shed");
    c.scheduler.slack_routing = f.flag("slack_routing");
    c.scheduler.shed_cpu_factor = f.number("shed_cpu_factor",1.);
    c.scheduler.cpu_batch = f.integer("cpu_batch");
    c.scheduler.cpu_quantum = f.integer("cpu_quantum");
    c.scheduler.max_queued = f.integer("max_queued");
    c.scheduler.max_in_flight = f.integer("max_in_flight");
    c.scheduler.poll_us = f.integer("poll_us");
    c.scheduler.gpu_contention_weight = f.number("gpu_contention_weight");
    c.scheduler.gpu_reserve_us = f.integer("gpu_reserve_us", 1000);
    c.reverse_gpu_reserve_us = f.integer("reverse_gpu_reserve_us", reverse_gpu_reserve_us);
    c.p256_two_core_2ms_gpu_reserve_us = f.integer("p256_two_core_2ms_gpu_reserve_us", c.scheduler.gpu_reserve_us);
    c.scheduler.planning_sla_us = f.integer("planning_sla_us", 0);
    const auto p256_planning_sla = f.integer("p256_planning_sla_us", c.scheduler.planning_sla_us);
    if (group == Group::p256_mlkem768) {
        c.scheduler.planning_sla_us = p256_planning_sla;
        c.scheduler.allow_late_ready_gpu_batch = p256_planning_sla != 0;
    }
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

struct Treatment {
    SchedulingPolicy policy;
    const char* name;
    const CostModel& cost;
    GpuImplementation implementation = GpuImplementation::cuda_v2;
    bool reverse = false;
    unsigned fixed_slots = 0;
    bool eager = false;
    const CostModel* alternate = nullptr;
    bool fifo_control = false;
};

void run(CpuWorkers& workers, GpuBackend& gpu, ReverseSplitBackend* reverse, const Treatment& treatment,
         Config const& cfg,
         const std::vector<Bytes>& keys, const std::vector<Us>& trace,
         unsigned scenario, unsigned rate, unsigned sla, unsigned round,
         std::ostream& output, std::ostream* raw, bool record_group, bool record_affinity, bool diagnostics = false, bool route_counts = false) {
    const auto group = gpu.group();
    const auto group_name = spec(group).name;
    auto opts = cfg.scheduler;
    opts.policy = treatment.policy;
    const bool extended = cfg.budget_suite || opts.early_shed || opts.slack_routing;
    if (treatment.fifo_control || opts.policy == SchedulingPolicy::fixed_batch_gpu ||
        opts.policy == SchedulingPolicy::raw_cupqc_fixed)
        opts.early_shed = opts.slack_routing = false;
    const bool host = opts.policy == SchedulingPolicy::cpu_avx2_mt || opts.policy == SchedulingPolicy::cpu_ifma_mb8;
    if (host) opts.slack_routing = false;
    opts.p99_sla_us = sla;
    if (treatment.reverse) {
        opts.min_gpu_batch = cfg.reverse_min_gpu_batch;
        opts.gpu_reserve_us = std::max(opts.gpu_reserve_us, cfg.reverse_gpu_reserve_us);
    }
    if (treatment.fixed_slots) opts.max_in_flight = treatment.fixed_slots;
    opts.fixed_eager = treatment.eager;
    if (opts.policy == SchedulingPolicy::raw_cupqc_fixed) opts.max_in_flight = 1;
    if (group == Group::p256_mlkem768 && workers.size() == 2 && sla == 2000 &&
        opts.policy == SchedulingPolicy::sla_hybrid) {
        opts.gpu_reserve_us = cfg.p256_two_core_2ms_gpu_reserve_us;
    }
    std::vector<Sample> samples(trace.size());
    std::optional<AdaptiveRoutes> routes;
    if (treatment.alternate)
        routes = AdaptiveRoutes{*treatment.alternate, cfg.reverse_min_gpu_batch, cfg.reverse_gpu_reserve_us};
    HybridScheduler scheduler(workers, host || treatment.reverse ? nullptr : &gpu,
                              treatment.cost, opts, (treatment.reverse || routes) ? reverse : nullptr, std::move(routes));
    std::size_t next = 0, complete = 0;
    const auto invalid_cpu = workers.background_cpu_ns();
    const auto cpu_start = current_thread_cpu_ns();
    const auto start = Clock::now(), end = start + Us(cfg.duration);
    auto next_sample = start;
    std::vector<double> backlog, sample_sec;
    backlog.reserve(cfg.duration/cfg.sample_interval + 1);
    sample_sec.reserve(backlog.capacity());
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
            sample_sec.push_back(us(advanced-start)/1e6);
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
    std::size_t ok=0, timeout=0, overloaded=0, invalid=0, gpu_ok=0, shed=0;
    for (std::size_t i=0; i<samples.size(); ++i) {
        const auto& s = samples[i];
        ok += s.status == CompletionStatus::success;
        shed += s.status == CompletionStatus::shed_early;
        timeout += s.status == CompletionStatus::timed_out;
        overloaded += s.status == CompletionStatus::overloaded;
        invalid += s.status == CompletionStatus::failed || s.status == CompletionStatus::cancelled;
        gpu_ok += s.gpu && s.status == CompletionStatus::success;
        latency.push_back(us(s.completed-s.planned));
        submitted_lag.push_back(us(s.accepted-s.planned));
        if (s.dispatched != Clock::time_point{}) queue_age.push_back(us(s.dispatched-s.planned));
        if (raw) {
            *raw << scenario_names[scenario] << ',' << treatment.name << ',' << rate << ',' << sla << ','
                 << round << ',' << i+1 << ',' << us(s.planned-start) << ',' << us(s.accepted-start) << ','
                 << us(s.accepted-s.planned) << ','
                 << (s.dispatched == Clock::time_point{} ? -1 : us(s.dispatched-start)) << ','
                 << us(s.completed-start) << ',' << (int)s.status << ',' << s.gpu;
            if (record_group) *raw << ',' << group_name;
            if (record_affinity) *raw << ",\"" << cfg.affinity << '"';
            *raw << '\n';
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
    if (s.shed_early!=shed || overloaded!=s.rejected_overload ||
        s.expired_queued+s.expired_running!=timeout || ok+timeout+shed+invalid+overloaded!=trace.size())
        throw std::logic_error("terminal status accounting mismatch");
    output << treatment.cost.arch << ',' << scenario_names[scenario] << ',' << treatment.name << ',' << sla << ','
           << rate << ',' << round << ',' << trace.size() << ',' << cfg.duration << ',' << us(stop-start)
           << ',' << trace.size()/(cfg.duration/1e6) << ',' << ok << ',' << ok/(us(stop-start)/1e6)
           << ',' << quantile(latency,.5) << ',' << quantile(latency,.95) << ',' << p99
           << ',' << timeout_ratio << ',' << double(overloaded)/trace.size() << ',' << invalid
           << ',' << cpu_ns/1000.0/trace.size() << ',' << double(s.gpu_requests)/trace.size()
           << ',' << (ok ? double(gpu_ok)/ok : 0) << ',' << s.gpu_batches << ',' << s.peak_in_flight << ',' << s.peak_queue
           << ',' << late_growth << ',' << stable << ',' << sustainable
           << ',' << quantile(submitted_lag,.5) << ',' << quantile(submitted_lag,.99)
           << ',' << submitted_lag.back() << ',' << (queue_age.empty() ? 0 : quantile(queue_age,.99));
    if (record_group) output << ',' << group_name;
    if (record_affinity) output << ",\"" << cfg.affinity << '"';
    if (diagnostics) {
        // Final quarter only: the low-high-low trace must not be fitted across the switch.
        const auto first = n-quarter;
        const auto center = std::accumulate(sample_sec.begin()+first,sample_sec.end(),0.0)/quarter;
        double cov=0, var=0;
        for (auto i=first; i<n; ++i) {
            const auto dt=sample_sec[i]-center;
            cov+=dt*backlog[i];
            var+=dt*dt;
        }
        output << ',' << (var ? cov/var : 0.0);
    }
    if (extended) {
        output << ',' << opts.early_shed << ',' << opts.slack_routing << ',' << opts.shed_cpu_factor
               << ',' << shed << ',' << overloaded << ',' << s.expired_queued << ',' << s.expired_running
               << ',' << double(ok)/trace.size() << ',' << double(shed)/trace.size() << ',';
        if (ok) output << cpu_ns/1000.0/ok;
    }
    if (cfg.budget_suite) output << ',' << s.mb8_batches;
    if (route_counts) {
        output << ',' << s.cpu_requests << ',' << (s.gpu_requests-s.reverse_requests) << ',' << s.reverse_requests;
        // Attribute by planned arrival, after stopping the measurement. Use
        // the same boundaries as the generator, including requests that expire.
        if (scenario == 2) {
            const double low = cfg.duration * (1-cfg.shift_high_fraction)/2;
            std::size_t i = 0;
            for (double until : {low, cfg.duration-low, double(cfg.duration)}) {
                const auto first = i;
                std::size_t success = 0, expired = 0, sent = 0, offloaded = 0, late = 0, pruned = 0;
                while (i < trace.size() && trace[i].count() < until) {
                    const auto& sample = samples[i++];
                    success += sample.status == CompletionStatus::success;
                    pruned += sample.status == CompletionStatus::shed_early;
                    expired += sample.status == CompletionStatus::timed_out;
                    if (sample.dispatched != Clock::time_point{}) {
                        ++sent;
                        offloaded += sample.gpu;
                        late += us(sample.dispatched-sample.planned) >= double(sla)-cfg.scheduler.gpu_reserve_us;
                    }
                }
                output << ',' << (i-first) << ',' << success << ',' << expired << ',' << sent
                       << ',' << offloaded << ',' << late;
                if (extended) output << ',' << pruned;
            }
        } else {
            for (int i=0; i<(extended?21:18); ++i) output << ',';
        }
    }
    output << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Options: --config FILE --model FILE [--reuse-model FILE | --cupqc-model FILE | --reverse-model FILE] --output CSV --trace CSV\n"
                         "         --group X25519MLKEM768|SecP256r1MLKEM768|SecP384r1MLKEM1024\n"
                         "         --budget-suite --core-budget 1|2|4|8 --scenario Steady|Burst|Load-Shift\n"
                         "         --early-shed --slack-routing [--hol-pairs for six rotating FIFO/guarded treatments]\n"
                         "         --adaptive (requires --reverse-model, adds dual-direction scheduling)\n"
                         "         --ablation | --system-stack [--warm-us N] (requires --cupqc-model and four cores, seven paired rounds)\n";
            return 0;
        }
        std::string config = HYKEM_OPEN_CONFIG, output_path, trace_path;
        std::optional<std::string> model_path, reuse_path, cupqc_path, reverse_path;
        std::optional<Group> selected_group;
        std::optional<unsigned> selected_scenario;
        bool system_stack = false, ablation = false, adaptive = false;
        bool early=false, slack=false, pairs=false, budget=false;
        unsigned warm_us = 0;
        unsigned core_budget = 4;
        for (int i=1; i<argc; ++i) {
            const std::string arg = argv[i];
            if (arg=="--budget-suite") { budget=adaptive=true; continue; }
            if (arg=="--early-shed") { early=true; continue; }
            if (arg=="--slack-routing") { slack=true; continue; }
            if (arg=="--hol-pairs") { pairs=early=slack=adaptive=true; continue; }
            if (arg=="--adaptive") { adaptive = true; continue; }
            if (arg=="--ablation") { ablation = system_stack = true; continue; }
            if (arg=="--system-stack") {
                system_stack = true;
                continue;
            }
            if (++i == argc) throw std::invalid_argument("missing argument for " + arg);
            if (arg=="--warm-us") warm_us=Fields::parse_uint(argv[i]);
            else if (arg=="--config") config=argv[i];
            else if (arg=="--model") model_path=argv[i];
            else if (arg=="--reuse-model") reuse_path=argv[i];
            else if (arg=="--cupqc-model") cupqc_path=argv[i];
            else if (arg=="--reverse-model") reverse_path=argv[i];
            else if (arg=="--group") selected_group=parse_group(argv[i]);
            else if (arg=="--output") output_path=argv[i];
            else if (arg=="--trace") trace_path=argv[i];
            else if (arg=="--core-budget") {
                const std::string_view value = argv[i];
                if (value != "1" && value != "2" && value != "4" && value != "8")
                    throw std::invalid_argument("--core-budget must be 1, 2, 4 or 8");
                core_budget = value.front() - '0';
            } else if (arg=="--scenario") {
                const auto it = std::find(scenario_names.begin(), scenario_names.end(), std::string_view(argv[i]));
                if (it == scenario_names.end()) throw std::invalid_argument("unknown --scenario");
                selected_scenario = static_cast<unsigned>(it - scenario_names.begin());
            }
            else throw std::invalid_argument("unknown option " + arg);
        }
        if (adaptive && !reverse_path) throw std::invalid_argument("--adaptive requires --reverse-model");
        if (reuse_path && !model_path) throw std::invalid_argument("--reuse-model requires --model");
        if (cupqc_path && (!model_path || reuse_path)) {
            throw std::invalid_argument("--cupqc-model requires --model and excludes --reuse-model");
        }
        if (system_stack && (!cupqc_path || core_budget != 4)) {
            throw std::invalid_argument("--system-stack requires --cupqc-model and four CPU cores");
        }
        const auto group = selected_group.value_or(Group::x25519_mlkem768);
        // Preserve the historical CSV schema when using the original options.
        const bool record_group = selected_group.has_value() || reuse_path.has_value() || cupqc_path.has_value();
        auto cfg = load_config(config, group);
        cfg.scheduler.early_shed |= early;
        cfg.scheduler.slack_routing |= slack;
        if (pairs && budget) throw std::invalid_argument("choose either --hol-pairs or --budget-suite");
        cfg.budget_suite = budget;
        const bool extended = budget || cfg.scheduler.early_shed || cfg.scheduler.slack_routing;
        if (warm_us && warm_us / cfg.sample_interval < 8) throw std::invalid_argument("warmup too short");
        const auto model = CostModel::load(model_path.value_or(HYKEM_COST_MODEL));
        std::optional<CostModel> reverse_model;
        if (reverse_path) {
            if (group != Group::x25519_mlkem768 || reuse_path || cupqc_path || system_stack) {
                throw std::invalid_argument("--reverse-model is exclusive to the Group A comparison");
            }
            reverse_model = CostModel::load(*reverse_path);
            if (reverse_model->arch != model.arch || reverse_model->buckets() != model.buckets()) {
                throw std::invalid_argument("reverse model must share the architecture and buckets");
            }
        }
        const auto buckets = model.buckets();
        std::optional<CostModel> reuse_model;
        if (reuse_path) {
            reuse_model = CostModel::load(*reuse_path);
            if (reuse_model->arch != model.arch || reuse_model->buckets() != buckets) {
                throw std::invalid_argument("--model and --reuse-model must have the same architecture and buckets");
            }
        }
        std::optional<CostModel> cupqc_model;
        if (cupqc_path) {
            cupqc_model = CostModel::load(*cupqc_path);
            if (cupqc_model->arch != model.arch || cupqc_model->buckets() != buckets) {
                throw std::invalid_argument("--model and --cupqc-model must have the same architecture and buckets");
            }
        }
        const auto cpu = SchedulingPolicy::cpu_avx2_mt;
        const auto fixed = SchedulingPolicy::fixed_batch_gpu;
        const auto raw_fixed = SchedulingPolicy::raw_cupqc_fixed;
        const auto sla_hybrid = SchedulingPolicy::sla_hybrid;
        const auto treatments = [&]() -> std::vector<Treatment> {
            const Treatment baseline{cpu, policy_name(cpu), model};
            if (reverse_model) {
                std::vector<Treatment> trials{
                    baseline,
                    Treatment{sla_hybrid, "sla_hybrid", model},
                    Treatment{sla_hybrid, "reverse_split_sla", *reverse_model, GpuImplementation::cuda_v2, true},
                };
                if (adaptive) trials.push_back({sla_hybrid, "adaptive_hybrid", model, GpuImplementation::cuda_v2,
                                                false, 0, false, &*reverse_model});
                if (budget) return {baseline,
                    Treatment{SchedulingPolicy::cpu_ifma_mb8,"cpu_ifma_mb8",model},trials[1],trials[2],trials[3]};
                if (pairs) {
                    auto cpu_shed = baseline;
                    auto rev = trials[2], both = trials[3];
                    cpu_shed.name = "cpu_early";
                    rev.name = "reverse_slack";
                    both.name = "adaptive_slack";
                    trials[0].fifo_control = trials[2].fifo_control = trials[3].fifo_control = true;
                    return {trials[0],cpu_shed,trials[2],rev,trials[3],both};
                }
                return trials;
            }
            if (ablation) {
                const auto impl = GpuImplementation::cupqc_async;
                return {baseline,
                        {raw_fixed, policy_name(raw_fixed), *cupqc_model, impl},
                        {fixed, "async_eager_fixed", *cupqc_model, impl, false, 1, true},
                        {fixed, "graph_fixed", *cupqc_model, impl, false, 1},
                        {fixed, "pipeline_fixed", *cupqc_model, impl, false, 2},
                        {sla_hybrid, "hykem_sla_cupqc", *cupqc_model, impl}};
            }
            if (system_stack) return {
                baseline,
                Treatment{raw_fixed, policy_name(raw_fixed), *cupqc_model, GpuImplementation::cupqc_async},
                Treatment{sla_hybrid, "hykem_sla_cupqc", *cupqc_model, GpuImplementation::cupqc_async},
                Treatment{sla_hybrid, "hykem_sla_cuda_v2", model},
            };
            if (cupqc_model) return {
                baseline,
                Treatment{sla_hybrid, "sla_hybrid_cuda_v2", model},
                Treatment{sla_hybrid, "sla_hybrid_cupqc", *cupqc_model, GpuImplementation::cupqc_async},
            };
            if (reuse_model) return {
                baseline,
                Treatment{sla_hybrid, "sla_hybrid_reuse_a", *reuse_model},
                Treatment{sla_hybrid, "sla_hybrid_calibrated", model},
            };
            return {
                baseline,
                Treatment{fixed, policy_name(fixed), model},
                Treatment{sla_hybrid, policy_name(sla_hybrid), model},
            };
        }();
        const auto cpus = cpu_affinity();
        std::ostringstream affinity;
        for (const auto c : cpus) affinity << (affinity.tellp() ? "," : "") << c;
        if (cpus.size()!=core_budget || affinity.str()!=cfg.affinity) {
            throw std::invalid_argument("run with taskset -c " + cfg.affinity);
        }
#ifndef OQS_ENABLE_KEM_ml_kem_768_x86_64
        if (group != Group::p384_mlkem1024) throw std::runtime_error("liboqs ML-KEM-768 AVX2 implementation unavailable");
#endif
#ifndef OQS_ENABLE_KEM_ml_kem_1024_x86_64
        if (group == Group::p384_mlkem1024) throw std::runtime_error("liboqs ML-KEM-1024 AVX2 implementation unavailable");
#endif
        if (!OQS_CPU_has_extension(OQS_CPU_EXT_AVX2) || !OQS_CPU_has_extension(OQS_CPU_EXT_BMI2) ||
            !OQS_CPU_has_extension(OQS_CPU_EXT_POPCNT)) throw std::runtime_error("expected liboqs AVX2 dispatch");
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
        GpuBackend gpu(GpuImplementation::cuda_v2, buckets, false, group);
        std::optional<ReverseSplitBackend> reverse;
        if (reverse_model) reverse.emplace(buckets);
        std::optional<GpuBackend> cupqc, raw_cupqc;
        if (cupqc_model) cupqc.emplace(GpuImplementation::cupqc_async, buckets, false, group);
        if (system_stack) raw_cupqc.emplace(GpuImplementation::cupqc_async, buckets, false, group, true);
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
                  "stable,sustainable,submit_lag_p50_us,submit_lag_p99_us,submit_lag_max_us,queue_p99_us";
        if (record_group) output << ",group";
        if (cupqc_model || reverse_model) output << ",cpu_affinity";
        if (warm_us) output << ",last_quarter_slope_per_s";
        if (extended) output << ",early_shed,slack_routing,shed_cpu_factor,shed_early,rejected_overload,"
                                "expired_queued,expired_running,on_time_ratio,shed_ratio,cpu_us_per_success";
        if (budget) output << ",mb8_batches";
        if (adaptive) {
            output << ",cpu_requests,forward_requests,reverse_requests";
            for (auto phase : {"low1", "high", "low2"}) {
                for (auto field : {"arrivals", "success", "timeout", "dispatched", "gpu", "inside_reserve"})
                    output << ',' << phase << '_' << field;
                if (extended) output << ',' << phase << "_shed";
            }
        }
        output << '\n';
        if (trace_file.is_open()) {
            trace_file << "scenario,policy,target_rate,sla_us,round,sequence,planned_us,"
                          "accepted_us,submit_lag_us,dispatched_us,completed_us,status,gpu";
            if (record_group) trace_file << ",group";
            if (cupqc_model || reverse_model) trace_file << ",cpu_affinity";
            trace_file << '\n';
        }
        const auto round_count = system_stack ? 7u : cfg.rounds;
        for (unsigned scenario=0; scenario<scenario_names.size(); ++scenario) {
            if (selected_scenario && *selected_scenario != scenario) continue;
            if (system_stack && !selected_scenario && std::string_view(scenario_names[scenario]) == "Load-Shift") continue;
            for (const auto rate : cfg.rates) {
                for (unsigned round=warm_us ? 0 : 1; round<=round_count; ++round) {
                    if (!round) {
                        auto warm = cfg;
                        warm.duration = warm_us;
                        const auto prelude = arrival_trace(scenario, rate, 0, warm);
                        std::ostringstream ignored;
                        for (const auto& t : treatments) {
                            auto& dev = (t.policy==raw_fixed || t.eager) ? *raw_cupqc :
                                        t.implementation==GpuImplementation::cupqc_async ? *cupqc : gpu;
                            run(workers,dev,reverse ? &*reverse : nullptr,t,warm,keys,prelude,scenario,rate,cfg.slas.front(),0,
                                ignored,nullptr,false,false);
                        }
                        continue;
                    }
                    const auto trace=arrival_trace(scenario,rate,round,cfg);
                    for (const auto sla : cfg.slas) {
                        for (unsigned i=0; i<treatments.size(); ++i) {
                            const auto& treatment = treatments[(i+round-1)%treatments.size()];
                            auto& backend = (treatment.policy == raw_fixed || treatment.eager) ? *raw_cupqc :
                                (treatment.implementation == GpuImplementation::cupqc_async ? *cupqc : gpu);
                            run(workers,backend,reverse ? &*reverse : nullptr,treatment,cfg,keys,trace,scenario,rate,sla,round,output,
                                trace_file.is_open() ? &trace_file : nullptr,record_group,cupqc_model.has_value() || reverse_model.has_value(),warm_us!=0,adaptive);
                            if (extended) output.flush();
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
