#include "hykem/reverse_split.hpp"
#include "hykem/scheduler.hpp"
#include "hykem/tls_bio.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace hykem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;


constexpr auto deadline = 10s;


struct Options {
    bool budget_suite = false;
    unsigned worker_count = 4;
    std::string group, model, cupqc_model, reverse_model, output;
    std::string certs = HYKEM_CERT_DIR;
    std::string cpus = "0,2,4,6";
    unsigned connections = 512;
    std::vector<unsigned> concurrency;
    unsigned rounds = 5;
    unsigned batch = 16;
    unsigned max_wait_us = 250;
    unsigned planning_sla_us = 5'000;
    std::optional<unsigned> rtt_ms;
    bool system_stack = false, ablation = false;
    bool prototype_hkdf_control = false, route_profile = false;
};

unsigned positive(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected a positive integer");
    }
    const auto n = std::stoul(value);
    if (n == 0 || n > 1'000'000) throw std::invalid_argument("expected an integer in [1, 1000000]");
    return static_cast<unsigned>(n);
}

std::vector<unsigned> concurrency_levels(std::string value) {
    std::vector<unsigned> levels;
    while (true) {
        const auto comma = value.find(',');
        levels.push_back(positive(value.substr(0, comma)));
        if (comma == std::string::npos) break;
        value.erase(0, comma + 1);
    }
    return levels;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--budget-suite") { options.budget_suite = true; continue; }
        if (flag == "--ablation") { options.system_stack = options.ablation = true; continue; }
        if (flag == "--system-stack") {
            options.system_stack = true;
            continue;
        }
        if (flag == "--route-profile") { options.route_profile = true; continue; }
        if (flag == "--prototype-hkdf-control") {
            options.prototype_hkdf_control = true;
            continue;
        }
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value = argv[i];
        if (flag == "--group") options.group = value;
        else if (flag == "--model") options.model = value;
        else if (flag == "--cupqc-model") options.cupqc_model = value;
        else if (flag == "--reverse-model") options.reverse_model = value;
        else if (flag == "--output") options.output = value;
        else if (flag == "--certs") options.certs = value;
        else if (flag == "--cpus") options.cpus = value;
        else if (flag == "--connections") options.connections = positive(value);
        else if (flag == "--concurrency") options.concurrency = concurrency_levels(value);
        else if (flag == "--rounds") options.rounds = positive(value);
        else if (flag == "--batch") options.batch = positive(value);
        else if (flag == "--max-wait-us") options.max_wait_us = positive(value);
        else if (flag == "--planning-sla-us") options.planning_sla_us = positive(value);
        else if (flag == "--rtt-ms") {
            if (value != "0" && value != "1" && value != "10") {
                throw std::invalid_argument("--rtt-ms must be 0, 1, or 10");
            }
            options.rtt_ms = value == "0" ? 0 : positive(value);
        } else throw std::invalid_argument("unknown option " + flag);
    }
    if (options.group.empty() || options.model.empty() || options.max_wait_us > options.planning_sla_us) {
        throw std::invalid_argument("require --group and --model with hold time within the planning SLA");
    }
    const bool reverse = !options.reverse_model.empty();
    if (reverse && (options.group != "X25519MLKEM768" || !options.cupqc_model.empty() || options.system_stack)) {
        throw std::invalid_argument("--reverse-model compares only Group A with cuda_v2 forward split");
    }
    if (options.budget_suite) {
        options.worker_count = 1 + std::count(options.cpus.begin(),options.cpus.end(),',');
        if (!reverse || options.route_profile || options.prototype_hkdf_control ||
            (options.worker_count!=1 && options.worker_count!=2 && options.worker_count!=4))
            throw std::invalid_argument("--budget-suite requires --reverse-model and 1, 2 or 4 CPUs");
    }
    if (options.route_profile && (!reverse || options.prototype_hkdf_control))
        throw std::invalid_argument("--route-profile requires --reverse-model without HKDF controls");
    if (options.prototype_hkdf_control && !reverse) {
        throw std::invalid_argument("--prototype-hkdf-control requires --reverse-model");
    }
    if (!reverse && ((options.system_stack && options.rtt_ms) ||
        ((options.system_stack || options.rtt_ms) && options.cupqc_model.empty()))) {
        throw std::invalid_argument("--system-stack and --rtt-ms are distinct comparisons requiring --cupqc-model");
    }
    if (reverse && !options.rtt_ms) options.rtt_ms = 0;
    if (options.concurrency.empty()) {
        options.concurrency = options.rtt_ms && !reverse ? std::vector<unsigned>{128} : std::vector<unsigned>{64, 128};
        if (options.cupqc_model.empty() && !reverse) options.concurrency.push_back(256);
    }
    for (const auto concurrency : options.concurrency) {
        if (concurrency < options.worker_count || concurrency > options.connections || options.batch > concurrency) {
            throw std::invalid_argument("require workers <= concurrency <= connections and batch <= concurrency");
        }
    }
    return options;
}

std::vector<int> check_affinity(std::string_view list, unsigned worker_count) {
    std::vector<int> expected;
    while (true) {
        const auto comma = list.find(',');
        const auto piece = list.substr(0, comma);
        int cpu = -1;
        const auto* end = piece.data() + piece.size();
        const auto parsed = std::from_chars(piece.data(), end, cpu);
        if (parsed.ec != std::errc{} || parsed.ptr != end || cpu < 0) {
            throw std::invalid_argument("--cpus must list distinct CPU IDs separated by commas");
        }
        expected.push_back(cpu);
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1);
    }
    std::sort(expected.begin(), expected.end());
    if (expected.size() != worker_count || std::adjacent_find(expected.begin(), expected.end()) != expected.end()) {
        throw std::invalid_argument("--cpus must list distinct CPU IDs separated by commas");
    }
    auto cpus = cpu_affinity();
    if (cpus != expected) throw std::invalid_argument("run under taskset with the CPU list in --cpus");
    return cpus;
}

std::string affinity_label(const std::vector<int>& cpus) {
    std::string label;
    for (const auto cpu : cpus) {
        if (!label.empty()) label += ',';
        label += std::to_string(cpu);
    }
    return label;
}

struct Measurement {
    TlsConcurrentStats tls;
    SchedulerStats scheduler;
    double wall_us = 0;
    double cpu_us = 0;
    double process_cpu_us = 0;
};

std::uint64_t worker_cpu_ns(const CpuWorkers& workers) {
    return current_thread_cpu_ns() + workers.background_cpu_ns();
}

enum class Mode { cpu, mb8, adaptive, native, fixed, sla, sla_cuda_v2, sla_cupqc, raw_cupqc, reverse, reverse_prototype, rev16, rev32, rev64, forced, async_fixed, graph_fixed, pipeline_fixed };

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::cpu: return "cpu_avx2_mt";
        case Mode::mb8: return "cpu_ifma_mb8";
        case Mode::adaptive: return "adaptive_hybrid";
        case Mode::async_fixed: return "async_eager_fixed";
        case Mode::graph_fixed: return "graph_fixed";
        case Mode::pipeline_fixed: return "pipeline_fixed";
        case Mode::rev16: return "reverse_min16";
        case Mode::rev32: return "reverse_min32";
        case Mode::rev64: return "reverse_min64";
        case Mode::forced: return "reverse_fixed64";
        case Mode::native: return "native_openssl_tls";
        case Mode::fixed: return "hykem_async_tls_fixed";
        case Mode::sla: return "hykem_async_tls_sla";
        case Mode::sla_cuda_v2: return "hykem_async_tls_sla_cuda_v2";
        case Mode::sla_cupqc: return "hykem_async_tls_sla_cupqc";
        case Mode::raw_cupqc: return "raw_cupqc_tls";
        case Mode::reverse: return "hykem_async_tls_reverse_split";
        case Mode::reverse_prototype: return "hykem_async_tls_reverse_prototype_hkdf";
    }
    throw std::invalid_argument("unknown TLS measurement mode");
}

SchedulingPolicy scheduler_policy(Mode mode) {
    if (mode == Mode::cpu) return SchedulingPolicy::cpu_avx2_mt;
    if (mode == Mode::mb8) return SchedulingPolicy::cpu_ifma_mb8;
    if (mode == Mode::raw_cupqc) return SchedulingPolicy::raw_cupqc_fixed;
    if (mode == Mode::fixed || mode == Mode::forced || mode == Mode::async_fixed || mode == Mode::graph_fixed || mode == Mode::pipeline_fixed) return SchedulingPolicy::fixed_batch_gpu;
    return SchedulingPolicy::sla_hybrid;
}

Measurement native_round(const TlsBioContexts& contexts, CpuWorkers& workers,
                         unsigned connections, unsigned concurrency, std::chrono::milliseconds rtt) {
    const auto process_start = std::clock();
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    auto tls = contexts.handshake_parallel(workers, connections, concurrency, deadline, true, {}, {}, {}, rtt);
    const auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto cpu = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    return {std::move(tls), {}, wall, cpu, (std::clock() - process_start) * 1e6 / CLOCKS_PER_SEC};
}

Measurement async_round(const TlsBioContexts& contexts, CpuWorkers& workers, GpuBackend* gpu,
                        const CostModel& model, Group group, const Options& options, unsigned connections,
                        unsigned concurrency, Mode mode, ReverseSplitBackend* reverse = nullptr,
                        const CostModel* alternate = nullptr) {
    const auto policy = scheduler_policy(mode);
    const bool raw = policy == SchedulingPolicy::raw_cupqc_fixed;
    const bool prototype = (!options.ablation && options.reverse_model.empty()) || mode == Mode::reverse_prototype;
    SchedulerOptions settings{
        policy, 10'000'000u, options.max_wait_us, options.batch, reverse ? reverse_min_gpu_batch : 4u, options.batch,
        2u, concurrency, raw ? 1u : 2u, 10u, 0.20, true, raw ? 0u : options.planning_sla_us,
        reverse ? reverse_gpu_reserve_us : 1'000u, false,
        prototype ? HybridOutput::prototype_key : HybridOutput::raw_secret
    };
    if (mode == Mode::async_fixed || mode == Mode::graph_fixed) settings.max_in_flight = 1;
    settings.fixed_eager = mode == Mode::async_fixed;
    settings.profile_routes = options.route_profile;
    if (mode == Mode::rev16) settings.min_gpu_batch = 16;
    if (mode == Mode::rev32) settings.min_gpu_batch = 32;
    if (mode == Mode::rev64) settings.min_gpu_batch = 64;
    if (mode == Mode::forced) settings.fixed_batch = 64;
    std::optional<AdaptiveRoutes> routes;
    if (alternate) {
        settings.min_gpu_batch=4;
        settings.gpu_reserve_us=1000;
        routes=AdaptiveRoutes{*alternate,reverse_min_gpu_batch,reverse_gpu_reserve_us};
    }
    HybridScheduler scheduler(workers, gpu, model, settings, reverse, std::move(routes));
    const auto process_start = std::clock();
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    auto tls = contexts.handshake_parallel(workers, connections, concurrency, deadline, true,
        [&](Bytes share, TlsKemCompletion completion) {
            scheduler.submit(group, std::move(share), SchedulerClock::now(),
                [completion = std::move(completion), prototype](ScheduledResult result) {
                    if (result.status != CompletionStatus::success || !result.result ||
                        (result.result->derived_key.size() != 0) != prototype) {
                        completion(std::nullopt);
                        return;
                    }
                    auto& response = *result.result;
                    completion(TlsKemResult{std::move(response.share), std::move(response.shared_secret)});
                });
        }, [&] { return scheduler.poll(); }, {scheduler.work_signal(), [&] { return scheduler.next_wake(); }},
        std::chrono::milliseconds(options.rtt_ms.value_or(0)));
    scheduler.drain();
    const auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto cpu = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    const auto stats = scheduler.stats();
    if (tls.provider_submissions != connections || tls.async_pauses != tls.async_resumes ||
        ((policy == SchedulingPolicy::fixed_batch_gpu || raw) && stats.gpu_requests != connections) ||
        (raw && stats.peak_in_flight != 1) ||
        stats.gpu_requests + stats.cpu_requests != connections) {
        throw std::runtime_error("TLS async run did not finish its scheduled KEM requests");
    }
    return {std::move(tls), stats, wall, cpu, (std::clock() - process_start) * 1e6 / CLOCKS_PER_SEC};
}

double percentile(const std::vector<double>& sorted, double fraction) {
    const double rank = (sorted.size() - 1) * fraction;
    const auto low = static_cast<std::size_t>(rank);
    const auto high = std::min(low + 1, sorted.size() - 1);
    return sorted[low] + (rank - low) * (sorted[high] - sorted[low]);
}

double percentiles(std::ostream& out, const std::vector<TlsHandshakeSample>& samples,
                   double TlsHandshakeSample::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*field);
    std::sort(values.begin(), values.end());
    for (const double fraction : {0.50, 0.95, 0.99}) out << ',' << percentile(values, fraction);
    return percentile(values, 0.50);
}

void write_round(std::ostream& out, const Options& options, Mode mode, unsigned concurrency,
                 unsigned round, const Measurement& result) {
    if (result.tls.completed != options.connections || result.tls.samples.size() != result.tls.completed) {
        throw std::runtime_error("missing verified TLS handshake measurements");
    }
    const auto policy = mode == Mode::native ? "none" : policy_name(scheduler_policy(mode));
    out << options.group << ',' << mode_name(mode) << ',' << policy << ',' << round << ','
        << result.tls.completed << ',' << concurrency << ',' << (mode == Mode::native ? 0 : mode == Mode::forced ? 64 : options.batch) << ','
        << result.wall_us << ',' << result.tls.completed * 1e6 / result.wall_us;
    percentiles(out, result.tls.samples, &TlsHandshakeSample::wall_us);
    out << ',' << result.cpu_us / result.tls.completed;
    percentiles(out, result.tls.samples, &TlsHandshakeSample::cert_verify_us);
    percentiles(out, result.tls.samples, &TlsHandshakeSample::negotiation_us);
    out << ',' << result.tls.provider_submissions << ',' << result.tls.async_pauses
        << ',' << result.scheduler.gpu_requests << ',' << result.scheduler.gpu_batches
        << ',' << result.scheduler.gpu_tail_batches << ',' << result.scheduler.peak_in_flight
        << ",\"" << options.cpus << "\"," << result.tls.async_resumes << ',' << result.tls.idle_waits
        << ',' << result.tls.progress_cpu_ns / (1000.0 * result.tls.completed) << ',' << result.scheduler.cpu_requests
        << ',' << options.worker_count << ',' << (mode == Mode::native ? 0 : options.max_wait_us)
        << ',' << (mode == Mode::native || scheduler_policy(mode) != SchedulingPolicy::sla_hybrid ? 0 : options.planning_sla_us)
        << ',' << result.process_cpu_us / result.tls.completed;
    if (options.rtt_ms) {
        out << ',' << *options.rtt_ms;
        const double median_server = percentiles(out, result.tls.samples, &TlsHandshakeSample::server_negotiation_us);
        std::vector<double> shares;
        shares.reserve(result.tls.samples.size());
        for (const auto& sample : result.tls.samples) {
            shares.push_back(100.0 * sample.server_negotiation_us / sample.wall_us);
        }
        std::sort(shares.begin(), shares.end());
        out << ',' << percentile(shares, 0.50) << ',';
        if (*options.rtt_ms != 0) out << 100.0 * median_server / (*options.rtt_ms * 1000.0);
        percentiles(out, result.tls.samples, &TlsHandshakeSample::injected_link_us);
    }
    if (!options.reverse_model.empty()) {
        out << ',' << 100.0 * result.scheduler.gpu_requests / result.tls.completed;
    }
    if (options.budget_suite)
        out << ',' << result.scheduler.mb8_batches << ',' << result.scheduler.reverse_requests;
    if (options.route_profile) {
        const auto& a=result.scheduler;
        for (auto value:a.eligible) out << ',' << value;
        out << ',' << a.short_prefix << ',' << a.deadline_limited << ',' << a.busy << ',' << a.cost_limited
            << ',' << a.wait_sum_us / result.tls.completed << ',' << a.peak_queue
            << ',' << (a.gpu_batches ? double(a.gpu_requests)/a.gpu_batches : 0.);
    }
    out << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: taskset -c 0,2,4,6 bench_tls_handshake --group GROUP --model YAML [--cupqc-model YAML] "
                         "[--reverse-model YAML [--prototype-hkdf-control | --route-profile]] [--ablation | --system-stack | --rtt-ms 0|1|10] "
                         "[--output CSV] [--budget-suite] [--cpus 0,2,4,6] [--certs DIR] [--connections 512] [--concurrency 64,128,256] "
                         "[--rounds 5] [--batch 16] [--max-wait-us 250] [--planning-sla-us 5000]\n";
            return 0;
        }
        auto options = parse_options(argc, argv);
        const auto group = parse_group(options.group);
        const auto model = CostModel::load(options.model);
        model.covering(options.batch);
        std::optional<CostModel> cupqc_model;
        if (!options.cupqc_model.empty()) {
            cupqc_model = CostModel::load(options.cupqc_model);
            if (cupqc_model->arch != model.arch || cupqc_model->buckets() != model.buckets()) {
                throw std::invalid_argument("--model and --cupqc-model must have the same architecture and buckets");
            }
        }
        std::optional<CostModel> reverse_model;
        if (!options.reverse_model.empty()) {
            reverse_model = CostModel::load(options.reverse_model);
            if (reverse_model->arch != model.arch || reverse_model->buckets() != model.buckets()) {
                throw std::invalid_argument("--model and --reverse-model must have the same architecture and buckets");
            }
        }
        const auto cpus = check_affinity(options.cpus,options.worker_count);
        options.cpus = affinity_label(cpus);
        int device = 0;
        cudaDeviceProp properties{};
        if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
            throw std::runtime_error("read CUDA device for TLS cost model");
        }
        if (model.arch != "sm_" + std::to_string(properties.major) + std::to_string(properties.minor)) {
            throw std::invalid_argument("cost model architecture does not match the CUDA device");
        }
        const TlsBioContexts contexts(options.group, options.certs);
        CpuWorkers workers(cpus);
        GpuBackend gpu(GpuImplementation::cuda_v2, model.buckets(), false, group);
        std::optional<GpuBackend> cupqc;
        if (cupqc_model) cupqc.emplace(GpuImplementation::cupqc_async, model.buckets(), false, group);
        std::optional<GpuBackend> raw;
        if (options.system_stack) raw.emplace(GpuImplementation::cupqc_async, model.buckets(), false, group, true);
        std::optional<ReverseSplitBackend> reverse;
        if (reverse_model) reverse.emplace(reverse_model->buckets());

        std::ofstream file;
        if (!options.output.empty()) {
            file.open(options.output);
            if (!file) throw std::runtime_error("open TLS handshake CSV");
        }
        auto& out = options.output.empty() ? std::cout : file;
        out << "group,mode,policy,round,connections,concurrency,gpu_batch,wall_us,handshakes_per_s,"
               "p50_us,p95_us,p99_us,cpu_us_per_handshake,"
               "cert_verify_p50_us,cert_verify_p95_us,cert_verify_p99_us,"
               "negotiation_p50_us,negotiation_p95_us,negotiation_p99_us,"
               "provider_submissions,async_pauses,gpu_requests,gpu_batches,gpu_tail_batches,peak_gpu_in_flight,cpu_affinity,"
               "async_resumes,idle_waits,scheduler_cpu_us_per_handshake,cpu_kem_requests,workers,max_wait_us,planning_sla_us,process_cpu_us_per_handshake";
        if (options.rtt_ms) {
            out << ",rtt_ms,server_negotiation_p50_us,server_negotiation_p95_us,server_negotiation_p99_us,"
                   "server_negotiation_share_p50_pct,server_negotiation_rtt_p50_pct,"
                   "injected_link_p50_us,injected_link_p95_us,injected_link_p99_us";
        }
        if (reverse_model) out << ",gpu_share_pct";
        if (options.budget_suite) out << ",mb8_batches,reverse_requests";
        if (options.route_profile)
            out << ",ready_1_3,ready_4_7,ready_8_15,ready_16_31,ready_32_47,ready_48_63,ready_64_plus,"
                   "cpu_short,cpu_budget,cpu_busy,cpu_cost_or_slack,mean_dispatch_wait_us,peak_queue,mean_gpu_batch";
        out << '\n';

        const auto measure = [&](Mode mode, unsigned connections, unsigned concurrency) {
            if (mode == Mode::native) {
                return native_round(contexts, workers, connections, concurrency, std::chrono::milliseconds(options.rtt_ms.value_or(0)));
            }
            if (mode == Mode::cpu || mode == Mode::mb8)
                return async_round(contexts, workers, nullptr, model, group, options, connections, concurrency, mode);
            if (mode == Mode::adaptive)
                return async_round(contexts, workers, &gpu, model, group, options, connections, concurrency, mode,
                                   &*reverse,&*reverse_model);
            if (mode == Mode::raw_cupqc || mode == Mode::async_fixed) {
                return async_round(contexts, workers, &*raw, *cupqc_model, group, options, connections, concurrency, mode);
            }
            if (mode == Mode::sla_cupqc || mode == Mode::graph_fixed || mode == Mode::pipeline_fixed) {
                return async_round(contexts, workers, &*cupqc, *cupqc_model, group, options, connections, concurrency, mode);
            }
            if (mode == Mode::reverse || mode == Mode::reverse_prototype || mode == Mode::rev16 ||
                mode == Mode::rev32 || mode == Mode::rev64 || mode == Mode::forced) {
                return async_round(contexts, workers, nullptr, *reverse_model, group, options, connections,
                                   concurrency, mode, &*reverse);
            }
            return async_round(contexts, workers, &gpu, model, group, options, connections, concurrency, mode);
        };
        auto modes = cupqc_model ? std::vector{Mode::native, Mode::sla_cuda_v2, Mode::sla_cupqc}
                                 : std::vector{Mode::native, Mode::fixed, Mode::sla};
        if (options.system_stack) modes.insert(modes.begin() + 1, Mode::raw_cupqc);
        if (options.ablation) modes = {Mode::native,Mode::raw_cupqc,Mode::async_fixed,Mode::graph_fixed,
                                        Mode::pipeline_fixed,Mode::sla_cupqc};
        if (reverse_model) modes = {Mode::native, Mode::sla_cuda_v2, Mode::reverse};
        if (options.budget_suite) modes = {Mode::native,Mode::cpu,Mode::mb8,Mode::sla_cuda_v2,Mode::reverse,Mode::adaptive};
        if (options.route_profile) modes = {Mode::native,Mode::sla_cuda_v2,Mode::rev16,Mode::rev32,
                                            Mode::reverse,Mode::rev64,Mode::forced};
        if (options.prototype_hkdf_control) modes = {Mode::reverse, Mode::reverse_prototype};
        for (const auto concurrency : options.concurrency) {
            for (const auto mode : modes) measure(mode, concurrency, concurrency);
            for (unsigned round = 1; round <= options.rounds; ++round) {
                for (unsigned i = 0; i < modes.size(); ++i) {
                    const auto mode = modes[(i + round - 1) % modes.size()];
                    const auto result = measure(mode, options.connections, concurrency);
                    write_round(out, options, mode, concurrency, round, result);
                }
                out.flush();
            }
        }
        if (!out) throw std::runtime_error("write TLS handshake CSV");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
