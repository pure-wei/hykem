#pragma once

#include <hykem/hybrid_cpu.hpp>
#include <hykem/timer.hpp>

#include <openssl/crypto.h>

#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <time.h>
#include <type_traits>
#include <utility>
#include <vector>

namespace hykem::bench {

struct Options {
    Group group = Group::x25519_mlkem768;
    Backend backend = Backend::openssl;
    std::size_t threads = 1;
    std::size_t batch = 1;
    std::size_t requests = 100;
    std::size_t warmup_batches = 1;
    std::string cert_dir = "configs/certs";
};

inline std::size_t parse_count(std::string_view value, bool allow_zero = false) {
    std::size_t count = 0;
    const auto end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, count);
    if (result.ec != std::errc{} || result.ptr != end || (!allow_zero && count == 0)) {
        throw std::invalid_argument("invalid request count or worker option: " + std::string(value));
    }
    return count;
}

inline Options parse_options(int argc, char** argv) {
    Options opts;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view arg(argv[i]);
        if (i + 1 >= argc) {
            throw std::invalid_argument("missing value for " + std::string(arg));
        }
        const std::string_view value(argv[i + 1]);
        if (arg == "--group") {
            opts.group = parse_group(value);
        } else if (arg == "--backend" && value == "openssl") {
            opts.backend = Backend::openssl;
        } else if (arg == "--backend" && value == "liboqs") {
            opts.backend = Backend::liboqs;
        } else if (arg == "--threads") {
            opts.threads = parse_count(value);
        } else if (arg == "--batch") {
            opts.batch = parse_count(value);
        } else if (arg == "--requests") {
            opts.requests = parse_count(value);
        } else if (arg == "--warmup-batches") {
            opts.warmup_batches = parse_count(value, true);
        } else if (arg == "--cert-dir") {
            opts.cert_dir = value;
        } else {
            throw std::invalid_argument("unknown benchmark option or value: " + std::string(arg));
        }
    }
    return opts;
}

inline std::uint64_t thread_cpu_ns() {
    timespec timestamp{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &timestamp) != 0) {
        throw std::runtime_error("could not read worker CPU time");
    }
    return static_cast<std::uint64_t>(timestamp.tv_sec) * 1'000'000'000 + timestamp.tv_nsec;
}

inline std::vector<int> allowed_cpus(std::size_t threads) {
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) {
        throw std::runtime_error("cannot read process CPU affinity");
    }
    std::vector<int> cpus;
    for (int cpu = 0; cpu < CPU_SETSIZE && cpus.size() < threads; ++cpu) {
        if (CPU_ISSET(cpu, &affinity)) {
            cpus.push_back(cpu);
        }
    }
    if (cpus.size() != threads) {
        throw std::invalid_argument("worker count exceeds available CPU affinity");
    }
    return cpus;
}

inline void pin_worker(int cpu) {
    cpu_set_t affinity;
    CPU_ZERO(&affinity);
    CPU_SET(cpu, &affinity);
    if (sched_setaffinity(0, sizeof(affinity), &affinity) != 0) {
        throw std::runtime_error("cannot pin benchmark worker");
    }
}

struct Sample {
    std::uint64_t latency_ns;
    StageTimes stages;
};

inline void print_header() {
    std::cout << "group,backend,threads,batch,timing_scope,include_rng,wall_ns,cpu_ns,latency_ns,"
                 "t_pre_ns,t_x_ns,t_kem_ns,t_k_ns,t_post_ns,openssl_cpu_settings\n";
}

// Prepare inputs and warm workers before timing; workers then claim batches
// from the same queue. Each prepared input is moved into its only operation.
// Execute returns stage measurements or an empty StageTimes for untimed stages.
template <typename Prepare, typename Execute>
void run(const Options& opts, std::string_view scope, bool include_rng,
         Prepare prepare, Execute execute) {
    const auto cpus = allowed_cpus(opts.threads);
    const auto max = std::numeric_limits<std::size_t>::max();
    if (opts.batch > max / opts.threads || opts.warmup_batches > max / opts.batch) {
        throw std::invalid_argument("worker or warmup batch size overflows");
    }
    const auto wave = opts.batch * opts.threads;
    const auto waves = 1 + (opts.requests - 1) / wave;
    if (waves > max / wave) {
        throw std::invalid_argument("padded request count overflows");
    }
    const auto total = waves * wave;
    const auto per_worker = total / opts.threads;

    using Input = std::invoke_result_t<Prepare&>;
    std::vector<std::vector<Input>> inputs(opts.threads);
    std::vector<Sample> samples(total);
    std::vector<std::uint64_t> cpu_ns(opts.threads);
    std::vector<std::exception_ptr> errors(opts.threads);
    std::atomic<std::size_t> next_batch{0};
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t ready = 0;
    std::size_t finished = 0;
    bool start = false;
    bool cancelled = false;

    auto worker = [&](std::size_t worker_id) {
        try {
            pin_worker(cpus[worker_id]);
            inputs[worker_id].reserve(per_worker);
            for (std::size_t i = 0; i < per_worker; ++i) {
                inputs[worker_id].push_back(prepare());
            }
            for (std::size_t i = 0; i < opts.warmup_batches * opts.batch; ++i) {
                execute(prepare(), worker_id);
            }
        } catch (...) {
            errors[worker_id] = std::current_exception();
        }
        {
            std::unique_lock<std::mutex> lock(mutex);
            ++ready;
            cv.notify_all();
            cv.wait(lock, [&] { return start; });
            if (cancelled) {
                return;
            }
        }
        try {
            const auto cpu_start = thread_cpu_ns();
            while (true) {
                const auto batch = next_batch.fetch_add(1, std::memory_order_relaxed);
                if (batch >= total / opts.batch) {
                    break;
                }
                auto& chunk = inputs[batch % opts.threads];
                const auto offset = (batch / opts.threads) * opts.batch;
                for (std::size_t i = 0; i < opts.batch; ++i) {
                    const Timer request_timer;
                    const auto stages = execute(std::move(chunk[offset + i]), worker_id);
                    samples[batch * opts.batch + i] = {request_timer.elapsed_ns(), stages};
                }
            }
            cpu_ns[worker_id] = thread_cpu_ns() - cpu_start;
        } catch (...) {
            errors[worker_id] = std::current_exception();
        }
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++finished;
            cv.notify_all();
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(opts.threads);
    try {
        for (std::size_t i = 0; i < opts.threads; ++i) {
            threads.emplace_back(worker, i);
        }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            cancelled = true;
            start = true;
            cv.notify_all();
        }
        for (auto& thread : threads) {
            thread.join();
        }
        throw;
    }

    std::uint64_t wall_ns = 0;
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return ready == opts.threads; });
        for (const auto& error : errors) {
            cancelled = cancelled || static_cast<bool>(error);
        }
        const Timer wall_timer;
        start = true;
        cv.notify_all();
        if (!cancelled) {
            cv.wait(lock, [&] { return finished == opts.threads; });
            wall_ns = wall_timer.elapsed_ns();
        }
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }

    std::uint64_t total_cpu_ns = 0;
    for (auto duration : cpu_ns) {
        total_cpu_ns += duration;
    }
    const auto* caps = OpenSSL_version(OPENSSL_CPU_INFO);
    const auto group = spec(opts.group).name;
    const auto backend = opts.backend == Backend::liboqs ? "liboqs" : "openssl";
    for (const auto& sample : samples) {
        const auto& stage = sample.stages;
        std::cout << group << ',' << backend << ',' << opts.threads << ',' << opts.batch
                  << ',' << scope << ',' << include_rng << ',' << wall_ns << ',' << total_cpu_ns << ','
                  << sample.latency_ns << ',' << stage.pre_ns << ',' << stage.x_ns << ','
                  << stage.kem_ns << ',' << stage.k_ns << ',' << stage.post_ns << ",\""
                  << caps << "\"\n";
    }
}

template <typename Benchmark>
int main_entry(int argc, char** argv, Benchmark benchmark) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << "Options: --group NAME --backend openssl|liboqs --threads N --batch N "
                     "--requests N --warmup-batches N --cert-dir DIRECTORY\n";
        return 0;
    }
    try {
        const auto options = parse_options(argc, argv);
        print_header();
        benchmark(options);
        if (!std::cout) {
            throw std::runtime_error("cannot write benchmark CSV");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

}  // namespace hykem::bench
