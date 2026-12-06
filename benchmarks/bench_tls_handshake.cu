#include "hykem/scheduler.hpp"
#include "hykem/tls_bio.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <ctime>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {

using namespace hykem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr unsigned worker_count = 4;
constexpr auto deadline = 10s;


struct Options {
    std::string group, model, cupqc_model, output;
    std::string certs = HYKEM_CERT_DIR;
    std::string cpus = "0,2,4,6";
    unsigned connections = 512;
    std::vector<unsigned> concurrency;
    unsigned rounds = 5;
    unsigned batch = 16;
    unsigned max_wait_us = 250;
    unsigned planning_sla_us = 5'000;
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
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value = argv[i];
        if (flag == "--group") options.group = value;
        else if (flag == "--model") options.model = value;
        else if (flag == "--cupqc-model") options.cupqc_model = value;
        else if (flag == "--output") options.output = value;
        else if (flag == "--certs") options.certs = value;
        else if (flag == "--cpus") options.cpus = value;
        else if (flag == "--connections") options.connections = positive(value);
        else if (flag == "--concurrency") options.concurrency = concurrency_levels(value);
        else if (flag == "--rounds") options.rounds = positive(value);
        else if (flag == "--batch") options.batch = positive(value);
        else if (flag == "--max-wait-us") options.max_wait_us = positive(value);
        else if (flag == "--planning-sla-us") options.planning_sla_us = positive(value);
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (options.group.empty() || options.model.empty() || options.max_wait_us > options.planning_sla_us) {
        throw std::invalid_argument("require --group and --model with hold time within the planning SLA");
    }
    if (options.concurrency.empty()) {
        options.concurrency = {64, 128};
        if (options.cupqc_model.empty()) options.concurrency.push_back(256);
    }
    for (const auto concurrency : options.concurrency) {
        if (concurrency < worker_count || concurrency > options.connections || options.batch > concurrency) {
            throw std::invalid_argument("require 4 <= concurrency <= connections and batch <= concurrency");
        }
    }
    return options;
}

std::vector<int> check_affinity(std::string_view list) {
    std::vector<int> expected;
    while (true) {
        const auto comma = list.find(',');
        const auto piece = list.substr(0, comma);
        int cpu = -1;
        const auto* end = piece.data() + piece.size();
        const auto parsed = std::from_chars(piece.data(), end, cpu);
        if (parsed.ec != std::errc{} || parsed.ptr != end || cpu < 0) {
            throw std::invalid_argument("--cpus must list four distinct CPU IDs separated by commas");
        }
        expected.push_back(cpu);
        if (comma == std::string_view::npos) break;
        list.remove_prefix(comma + 1);
    }
    std::sort(expected.begin(), expected.end());
    if (expected.size() != worker_count || std::adjacent_find(expected.begin(), expected.end()) != expected.end()) {
        throw std::invalid_argument("--cpus must list four distinct CPU IDs separated by commas");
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

enum class Mode { native, fixed, sla, sla_cuda_v2, sla_cupqc };

const char* mode_name(Mode mode) {
    switch (mode) {
        case Mode::native: return "native_openssl_tls";
        case Mode::fixed: return "hykem_async_tls_fixed";
        case Mode::sla: return "hykem_async_tls_sla";
        case Mode::sla_cuda_v2: return "hykem_async_tls_sla_cuda_v2";
        case Mode::sla_cupqc: return "hykem_async_tls_sla_cupqc";
    }
    throw std::invalid_argument("unknown TLS measurement mode");
}

Measurement native_round(const TlsBioContexts& contexts, CpuWorkers& workers,
                         unsigned connections, unsigned concurrency) {
    const auto process_start = std::clock();
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    auto tls = contexts.handshake_parallel(workers, connections, concurrency, deadline, true);
    const auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto cpu = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    return {std::move(tls), {}, wall, cpu, (std::clock() - process_start) * 1e6 / CLOCKS_PER_SEC};
}

Measurement async_round(const TlsBioContexts& contexts, CpuWorkers& workers, GpuBackend& gpu,
                        const CostModel& model, Group group, const Options& options, unsigned connections,
                        unsigned concurrency, SchedulingPolicy policy) {
    const SchedulerOptions settings{
        policy, 10'000'000u, options.max_wait_us, options.batch, 4u, options.batch,
        2u, concurrency, 2u, 10u, 0.20, true, options.planning_sla_us, 1'000u
    };
    HybridScheduler scheduler(workers, &gpu, model, settings);
    const auto process_start = std::clock();
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    auto tls = contexts.handshake_parallel(workers, connections, concurrency, deadline, true,
        [&](Bytes share, TlsKemCompletion completion) {
            scheduler.submit(group, std::move(share), SchedulerClock::now(),
                [completion = std::move(completion)](ScheduledResult result) {
                    if (result.status != CompletionStatus::success || !result.result) {
                        completion(std::nullopt);
                        return;
                    }
                    auto& response = *result.result;
                    completion(TlsKemResult{std::move(response.share), std::move(response.shared_secret)});
                });
        }, [&] { return scheduler.poll(); }, {scheduler.work_signal(), [&] { return scheduler.next_wake(); }});
    scheduler.drain();
    const auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto cpu = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    const auto stats = scheduler.stats();
    if (tls.provider_submissions != connections || tls.async_pauses != tls.async_resumes ||
        (policy == SchedulingPolicy::fixed_batch_gpu && stats.gpu_requests != connections) ||
        stats.gpu_requests + stats.cpu_requests != connections) {
        throw std::runtime_error("TLS async run did not finish its scheduled KEM requests");
    }
    return {std::move(tls), stats, wall, cpu, (std::clock() - process_start) * 1e6 / CLOCKS_PER_SEC};
}

void percentiles(std::ostream& out, const std::vector<TlsHandshakeSample>& samples,
                 double TlsHandshakeSample::*field) {
    std::vector<double> values;
    values.reserve(samples.size());
    for (const auto& sample : samples) values.push_back(sample.*field);
    std::sort(values.begin(), values.end());
    for (const double fraction : {0.50, 0.95, 0.99}) {
        const double rank = (values.size() - 1) * fraction;
        const auto low = static_cast<std::size_t>(rank);
        const auto high = std::min(low + 1, values.size() - 1);
        out << ',' << values[low] + (rank - low) * (values[high] - values[low]);
    }
}

void write_round(std::ostream& out, const Options& options, Mode mode, unsigned concurrency,
                 unsigned round, const Measurement& result) {
    if (result.tls.completed != options.connections || result.tls.samples.size() != result.tls.completed) {
        throw std::runtime_error("missing verified TLS handshake measurements");
    }
    const auto policy = mode == Mode::native ? "none" : policy_name(
        mode == Mode::fixed ? SchedulingPolicy::fixed_batch_gpu : SchedulingPolicy::sla_hybrid);
    out << options.group << ',' << mode_name(mode) << ',' << policy << ',' << round << ','
        << result.tls.completed << ',' << concurrency << ',' << (mode == Mode::native ? 0 : options.batch) << ','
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
        << ',' << worker_count << ',' << (mode == Mode::native ? 0 : options.max_wait_us)
        << ',' << (mode == Mode::native || mode == Mode::fixed ? 0 : options.planning_sla_us)
        << ',' << result.process_cpu_us / result.tls.completed << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: taskset -c 0,2,4,6 bench_tls_handshake --group GROUP --model YAML [--cupqc-model YAML] "
                         "[--output CSV] [--cpus 0,2,4,6] [--certs DIR] [--connections 512] [--concurrency 64,128,256] "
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
        const auto cpus = check_affinity(options.cpus);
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
               "async_resumes,idle_waits,scheduler_cpu_us_per_handshake,cpu_kem_requests,workers,max_wait_us,planning_sla_us,process_cpu_us_per_handshake\n";

        const auto measure = [&](Mode mode, unsigned connections, unsigned concurrency) {
            if (mode == Mode::native) return native_round(contexts, workers, connections, concurrency);
            const auto policy = mode == Mode::fixed ? SchedulingPolicy::fixed_batch_gpu : SchedulingPolicy::sla_hybrid;
            if (mode == Mode::sla_cupqc) {
                return async_round(contexts, workers, *cupqc, *cupqc_model, group, options, connections, concurrency, policy);
            }
            return async_round(contexts, workers, gpu, model, group, options, connections, concurrency, policy);
        };
        const auto modes = cupqc_model ? std::array{Mode::native, Mode::sla_cuda_v2, Mode::sla_cupqc}
                                       : std::array{Mode::native, Mode::fixed, Mode::sla};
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
