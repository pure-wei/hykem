#include "hykem/scheduler.hpp"
#include "hykem/tls_bio.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using namespace hykem;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

constexpr unsigned worker_count = 4;
constexpr auto deadline = 10s;
constexpr auto poll_interval = 10us;

struct Options {
    std::string group, model, output;
    std::string certs = HYKEM_CERT_DIR;
    std::string cpus = "0,2,4,6";
    unsigned connections = 512;
    unsigned concurrency = 64;
    unsigned rounds = 5;
    unsigned batch = 16;
};

unsigned positive(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected a positive integer");
    }
    const auto n = std::stoul(value);
    if (n == 0 || n > 1'000'000) throw std::invalid_argument("expected an integer in [1, 1000000]");
    return static_cast<unsigned>(n);
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value = argv[i];
        if (flag == "--group") options.group = value;
        else if (flag == "--model") options.model = value;
        else if (flag == "--output") options.output = value;
        else if (flag == "--certs") options.certs = value;
        else if (flag == "--cpus") options.cpus = value;
        else if (flag == "--connections") options.connections = positive(value);
        else if (flag == "--concurrency") options.concurrency = positive(value);
        else if (flag == "--rounds") options.rounds = positive(value);
        else if (flag == "--batch") options.batch = positive(value);
        else throw std::invalid_argument("unknown option " + flag);
    }
    if (options.group.empty() || options.model.empty() || options.concurrency < worker_count ||
        options.connections < options.concurrency || options.batch > options.concurrency) {
        throw std::invalid_argument("require --group and --model with 4 <= concurrency <= connections and batch <= concurrency");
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
};

std::uint64_t worker_cpu_ns(const CpuWorkers& workers) {
    return current_thread_cpu_ns() + workers.background_cpu_ns();
}

unsigned lane_share(unsigned total, unsigned lanes, unsigned lane) {
    return total / lanes + (lane < total % lanes ? 1 : 0);
}

Measurement native_round(const TlsBioContexts& contexts, CpuWorkers& workers,
                         unsigned connections, unsigned concurrency) {
    Measurement result;
    std::array<TlsConcurrentStats, worker_count> lanes;
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    workers.run(lanes.size(), [&](std::size_t lane) {
        lanes[lane] = contexts.handshake_concurrent(
            lane_share(connections, lanes.size(), lane), deadline, poll_interval, {}, {},
            lane_share(concurrency, lanes.size(), lane), true);
    });
    result.wall_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    result.cpu_us = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    result.tls.samples.reserve(connections);
    for (const auto& lane : lanes) {
        result.tls.completed += lane.completed;
        result.tls.samples.insert(result.tls.samples.end(), lane.samples.begin(), lane.samples.end());
    }
    return result;
}

Measurement async_round(const TlsBioContexts& contexts, CpuWorkers& workers, GpuBackend& gpu,
                        const CostModel& model, Group group, const Options& options, unsigned connections) {
    constexpr unsigned max_wait_us = 250;
    const SchedulerOptions settings{
        SchedulingPolicy::fixed_batch_gpu, 5'000'000u, max_wait_us, options.batch, 1u, options.batch,
        2u, options.concurrency, 2u, static_cast<unsigned>(poll_interval.count()), 0.0
    };
    HybridScheduler scheduler(workers, &gpu, model, settings);
    const auto cpu_start = worker_cpu_ns(workers);
    const auto start = Clock::now();
    auto tls = contexts.handshake_concurrent(connections, deadline, poll_interval,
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
        }, [&] { return scheduler.poll(); }, options.concurrency, true);
    scheduler.drain();
    const auto wall = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    const auto cpu = (worker_cpu_ns(workers) - cpu_start) / 1000.0;
    if (tls.provider_submissions != connections || scheduler.stats().gpu_requests != connections ||
        tls.async_pauses == 0) {
        throw std::runtime_error("TLS async run did not use the GPU for every handshake");
    }
    return {std::move(tls), scheduler.stats(), wall, cpu};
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

void write_round(std::ostream& out, const Options& options, bool async, unsigned round, const Measurement& result) {
    if (result.tls.completed != options.connections || result.tls.samples.size() != result.tls.completed) {
        throw std::runtime_error("missing verified TLS handshake measurements");
    }
    out << options.group << ',' << (async ? "hykem_async_tls" : "native_openssl_tls") << ','
        << (async ? policy_name(SchedulingPolicy::fixed_batch_gpu) : "none") << ',' << round << ','
        << result.tls.completed << ',' << options.concurrency << ',' << (async ? options.batch : 0) << ','
        << result.wall_us << ',' << result.tls.completed * 1e6 / result.wall_us;
    percentiles(out, result.tls.samples, &TlsHandshakeSample::wall_us);
    out << ',' << result.cpu_us / result.tls.completed;
    percentiles(out, result.tls.samples, &TlsHandshakeSample::cert_verify_us);
    percentiles(out, result.tls.samples, &TlsHandshakeSample::negotiation_us);
    out << ',' << result.tls.provider_submissions << ',' << result.tls.async_pauses
        << ',' << result.scheduler.gpu_requests << ',' << result.scheduler.gpu_batches
        << ',' << result.scheduler.gpu_tail_batches << ',' << result.scheduler.peak_in_flight
        << ",\"" << options.cpus << "\"\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Usage: taskset -c 0,2,4,6 bench_tls_handshake --group GROUP --model YAML [--output CSV] "
                         "[--cpus 0,2,4,6] [--certs DIR] [--connections 512] [--concurrency 64] [--rounds 5] [--batch 16]\n";
            return 0;
        }
        auto options = parse_options(argc, argv);
        const auto group = parse_group(options.group);
        const auto model = CostModel::load(options.model);
        model.covering(options.batch);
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
               "provider_submissions,async_pauses,gpu_requests,gpu_batches,gpu_tail_batches,peak_gpu_in_flight,cpu_affinity\n";

        native_round(contexts, workers, options.concurrency, options.concurrency);
        async_round(contexts, workers, gpu, model, group, options, options.concurrency);
        // Reverse the order each round while retaining the same batch and sample count.
        for (unsigned round = 1; round <= options.rounds; ++round) {
            for (const bool async : {round % 2 == 0, round % 2 != 0}) {
                const auto result = async
                    ? async_round(contexts, workers, gpu, model, group, options, options.connections)
                    : native_round(contexts, workers, options.connections, options.concurrency);
                write_round(out, options, async, round, result);
            }
            out.flush();
        }
        if (!out) throw std::runtime_error("write TLS handshake CSV");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
