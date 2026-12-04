#include "bench_common.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/cpu_workers.hpp"

#include <cuda_profiler_api.h>
#include <oqs/oqs.h>

#include <cmath>
#include <fstream>
#include <functional>
#include <optional>
#include <cstring>
#include <set>
#include <sstream>

namespace {

using namespace hykem;
constexpr auto group = Group::x25519_mlkem768;
constexpr std::array<unsigned, 7> frozen{1, 4, 8, 16, 32, 64, 128};

struct Config {
    std::vector<unsigned> buckets;
    unsigned rounds = 0, warmup = 0, batches = 0, diagnostic_batches = 0;
    std::string cpus;
};

unsigned positive(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("expected a positive integer");
    }
    const auto n = std::stoul(value);
    if (n == 0 || n > 100000) throw std::invalid_argument("integer outside 1..100000");
    return static_cast<unsigned>(n);
}

Config load_config(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::invalid_argument("cannot read benchmark config: " + path);
    Config config;
    std::set<std::string> seen;
    std::string line, key, value;
    while (std::getline(file, line)) {
        std::istringstream row(line.substr(0, line.find('#')));
        if (!(row >> key)) continue;
        if (!seen.insert(key).second) throw std::invalid_argument("duplicate config key: " + key);
        if (key == "buckets") {
            while (row >> value) config.buckets.push_back(positive(value));
            continue;
        }
        if (!(row >> value)) throw std::invalid_argument("missing config value: " + key);
        if (key == "rounds") config.rounds = positive(value);
        else if (key == "warmup_batches") config.warmup = positive(value);
        else if (key == "batches_per_round") config.batches = positive(value);
        else if (key == "diagnostic_batches") config.diagnostic_batches = positive(value);
        else if (key == "cpu_affinity") config.cpus = value;
        else throw std::invalid_argument("unknown config key: " + key);
        if (row >> value) throw std::invalid_argument("unexpected config value: " + key);
    }
    if (!std::equal(config.buckets.begin(), config.buckets.end(), frozen.begin(), frozen.end()) ||
        config.rounds != 7 || config.warmup == 0 || config.batches == 0 ||
        config.diagnostic_batches == 0 || config.cpus.empty()) {
        throw std::invalid_argument("config requires the frozen matrix, seven rounds, and nonzero sample counts");
    }
    return config;
}

std::vector<int> cpu_affinity(const std::string& list) {
    std::istringstream stream(list);
    std::vector<int> cpus;
    std::string id;
    while (std::getline(stream, id, ',')) {
        if (id.empty() || id.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("cpu_affinity must list individual CPU IDs");
        }
        const auto cpu = std::stoul(id);
        if (cpu >= CPU_SETSIZE) throw std::invalid_argument("CPU ID outside cpu_set_t");
        cpus.push_back(static_cast<int>(cpu));
    }
    std::sort(cpus.begin(), cpus.end());
    cpu_set_t mask;
    if (sched_getaffinity(0, sizeof(mask), &mask) != 0) throw std::runtime_error("read CPU affinity");
    if (static_cast<std::size_t>(CPU_COUNT(&mask)) != cpus.size() || bench::allowed_cpus(cpus.size()) != cpus) {
        throw std::invalid_argument("run with taskset -c " + list + " to match cpu_affinity");
    }
    return cpus;
}

enum class Path { cpu, sync, eager, graph, full };

constexpr std::array paths{Path::cpu, Path::sync, Path::eager, Path::graph};
constexpr std::array path_names{"cpu_avx2_mt", "gpu_sync", "gpu_overlap_eager", "gpu_overlap_graph", "gpu_full_graph"};

struct Route {
    Path path;
    GpuImplementation implementation;
    GpuBackend* backend;
    std::optional<X25519Implementation> x25519 = std::nullopt;
};

GpuImplementation parse_backend(const std::string& name) {
    for (const auto implementation : {GpuImplementation::cuda_baseline, GpuImplementation::cupqc_async,
                                      GpuImplementation::cuda_v2_transport, GpuImplementation::cuda_v2_validate,
                                      GpuImplementation::cuda_v2_hash, GpuImplementation::cuda_v2_sampling, GpuImplementation::cuda_v2_ntt,
                                      GpuImplementation::cuda_v2_soa, GpuImplementation::cuda_v2_aosoa,
                                      GpuImplementation::cuda_v2}) {
        if (name == gpu_implementation_name(implementation)) return implementation;
    }
    throw std::invalid_argument("unknown GPU backend: " + name);
}

struct Options {
    std::string config = HYKEM_V1_CONFIG;
    std::string workers_config = HYKEM_V3_WORKERS;
    bool phase_events = false, full_offload = false, branch_events = false;
    std::string output;
    std::optional<unsigned> batch;
    GpuImplementation implementation = GpuImplementation::cuda_baseline;
    std::optional<GpuImplementation> compare;
    std::optional<X25519Implementation> x25519, compare_x25519;
    bool diagnose = false, profile = false, verify = false;
};

Options options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--full-offload") result.full_offload = true;
        else if (flag == "--branch-events") result.branch_events = true;
        else if (flag == "--phase-events") result.phase_events = true;
        else if (flag == "--diagnose") result.diagnose = true;
        else if (flag == "--profile") result.profile = true;
        else if (flag == "--verify") result.verify = true;
        else {
            if (++i == argc) throw std::invalid_argument("missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--config") result.config = value;
            else if (flag == "--output") result.output = value;
            else if (flag == "--workers-config") result.workers_config = value;
            else if (flag == "--batch") result.batch = positive(value);
            else if (flag == "--backend") result.implementation = parse_backend(value);
            else if (flag == "--compare") result.compare = parse_backend(value);
            else if (flag == "--x25519") result.x25519 = parse_x25519_implementation(value);
            else if (flag == "--compare-x25519") result.compare_x25519 = parse_x25519_implementation(value);
            else throw std::invalid_argument("unknown option: " + flag);
        }
    }
    if (result.branch_events && (!result.full_offload || result.verify)) {
        throw std::invalid_argument("--branch-events requires a timed --full-offload run");
    }
    if (result.full_offload && (result.compare || result.diagnose || result.profile ||
                                result.implementation != GpuImplementation::cuda_v2)) {
        throw std::invalid_argument("--full-offload requires --backend cuda_v2 and no --compare/--diagnose/--profile");
    }
    if ((result.x25519 || result.compare_x25519) && !result.full_offload) {
        throw std::invalid_argument("--x25519 and --compare-x25519 require --full-offload");
    }
    if (result.compare_x25519 &&
        (result.verify || *result.compare_x25519 == result.x25519.value_or(default_x25519_implementation))) {
        throw std::invalid_argument("--compare-x25519 requires a timed run and distinct implementations");
    }
    if (result.batch && std::find(frozen.begin(), frozen.end(), *result.batch) == frozen.end()) {
        throw std::invalid_argument("--batch must be in the frozen Group A matrix");
    }
    if ((result.phase_events && (result.diagnose || result.profile || result.verify || result.compare ||
                                result.implementation != GpuImplementation::cuda_v2)) ||
        (result.profile && (!result.batch || result.diagnose || result.verify)) ||
        (result.diagnose && (result.verify || result.implementation == GpuImplementation::cupqc_async)) ||
        (result.compare && (*result.compare == result.implementation || result.profile || result.diagnose || result.verify))) {
        throw std::invalid_argument("incompatible profiling or comparison options");
    }
#ifndef OQS_ENABLE_KEM_ml_kem_768_x86_64
    if (!result.profile && !result.diagnose) throw std::runtime_error("liboqs ML-KEM-768 x86_64 routine unavailable");
#else
    if (!result.profile && !result.diagnose &&
        (!OQS_CPU_has_extension(OQS_CPU_EXT_AVX2) || !OQS_CPU_has_extension(OQS_CPU_EXT_BMI2) ||
         !OQS_CPU_has_extension(OQS_CPU_EXT_POPCNT))) {
        throw std::runtime_error("CPU lacks AVX2/BMI2/POPCNT for the liboqs CPU baseline");
    }
#endif
    return result;
}

using Shares = std::vector<Bytes>;

Shares make_shares(unsigned count) {
    Shares shares;
    shares.reserve(count);
    for (unsigned i = 0; i < count; ++i) shares.push_back(generate_client(group, Backend::liboqs).share);
    return shares;
}

struct Timing {
    double wall = 0, pre = 0, x = 0, cpu_kem = 0, g = 0, h2d = 0, kernel = 0, d2h = 0;
    double kdf = 0, post = 0, submit = 0, wait = 0, cleanse = 0;
    double validation = 0, pack = 0, reuse_wait = 0, clean_fence = 0;
    std::array<double, 4> stages{};
    double mlkem = 0, x25519 = 0, branch_overlap = 0;
    double x_service = 0, x_dispatch = 0, kernel_outer = 0, graph_front = 0, graph_tail = 0;
};

double us(std::uint64_t ns) { return static_cast<double>(ns) / 1000; }

void record_gpu(Timing& timing, const GpuBatchTimes& dev, bool compact) {
    timing.h2d = dev.h2d_us;
    timing.kernel = dev.launch_us;
    timing.d2h = dev.d2h_us;
    timing.g = dev.h2d_us + dev.launch_outer_us + dev.d2h_us;
    timing.kernel_outer = dev.launch_outer_us;
    timing.graph_front = dev.graph_front_us;
    timing.graph_tail = dev.graph_tail_us;
    timing.mlkem = dev.mlkem_us;
    timing.x25519 = dev.x25519_us;
    timing.branch_overlap = dev.branch_overlap_us;
    std::copy_n(dev.stages_us.begin(), timing.stages.size(), timing.stages.begin());
    timing.cleanse = dev.cleanse_us;
    timing.validation = dev.validation_us;
    timing.pack = dev.pack_us + (compact ? timing.pre : 0);
    timing.reuse_wait = dev.reuse_wait_us;
}

Timing run_full_batch(GpuBackend& gpu, std::uint64_t id, const Bytes* shares, unsigned count,
                      std::vector<ServerResult>* verified) {
    const Timer wall;
    Timing t;
    if (verified) verified->resize(count);
    std::optional<Timer> finalize;
    {
        const auto stride = spec(group).client_share_bytes;
        Bytes wire(count * stride);
        FullGpuOutputs results(count);
        for (unsigned i = 0; i < count; ++i) {
            if (shares[i].size() != stride) throw std::invalid_argument("incorrect RFC 10024 share length");
            std::memcpy(wire.data() + i * stride, shares[i].data(), stride);
        }
        t.pre = us(wall.elapsed_ns());
        const Timer submit;
        const auto request = gpu.submit_full_batch(id, wire.data(), wire.size(), count);
        t.submit = us(submit.elapsed_ns());
        const Timer wait;
        const auto dev = gpu.wait_full_batch(request, results);
        t.wait = us(wait.elapsed_ns());
        record_gpu(t, dev, true);
        finalize.emplace();
        for (unsigned i = 0; i < count; ++i) {
            const auto& r = results[i];
            if (!r.ecdhe_ok) throw std::invalid_argument("X25519 rejected all-zero shared secret");
            const Timer kdf;
            SecretBytes x(x25519_bytes), k(mlkem768_secret_bytes);
            std::memcpy(x.data(), r.ecdhe_secret.data(), x.size());
            std::memcpy(k.data(), r.kem_secret.data(), k.size());
            results.cleanse_secrets(i);
            auto shared = combine_shared_secret(group, x, k);
            auto derived = derive_hybrid_key(shared);
            t.kdf += us(kdf.elapsed_ns());
            auto share = encode_share(group, ShareRole::server,
                Bytes(r.server_ecdhe_pub.begin(), r.server_ecdhe_pub.end()),
                Bytes(r.kem_ciphertext.begin(), r.kem_ciphertext.end()));
            if (verified) (*verified)[i] = {std::move(share), std::move(shared), std::move(derived)};
        }
    }
    const auto finalize_us = us(finalize->elapsed_ns());
    const Timer fence;
    gpu.drain_cleanup();
    t.clean_fence = us(fence.elapsed_ns());
    t.post = finalize_us - t.kdf + t.cleanse + t.clean_fence;
    t.wall = us(wall.elapsed_ns());
    return t;
}

Timing run_batch(Path path, CpuWorkers& workers, GpuBackend& gpu, std::uint64_t id,
                 const Bytes* shares, unsigned count, GpuImplementation implementation,
                 std::vector<ServerResult>* verified = nullptr) {
    if (path == Path::full) return run_full_batch(gpu, id, shares, count, verified);
    const Timer wall;
    Timing timing;
    if (verified != nullptr) verified->resize(count);
    if (path == Path::cpu) {
        std::vector<StageTimes> phases(count);
        workers.run(count, [&](std::size_t i) {
            const Timer request;
            {
                auto result = respond(group, Backend::liboqs, shares[i], &phases[i]);
                if (verified != nullptr) (*verified)[i] = std::move(result);
            }
            auto& t = phases[i];
            t.post_ns = request.elapsed_ns() - t.pre_ns - t.x_ns - t.kem_ns - t.k_ns;
        });
        timing.wall = us(wall.elapsed_ns());
        // Report stage service time per active worker. The real wall clock
        // above includes wakeup, scheduling imbalance and the final join.
        const auto concurrency = workers.parallelism(count);
        for (const auto& t : phases) {
            timing.pre += us(t.pre_ns) / concurrency;
            timing.x += us(t.x_ns) / concurrency;
            timing.x_service += us(t.x_ns) / concurrency;
            timing.cpu_kem += us(t.kem_ns) / concurrency;
            timing.kdf += us(t.k_ns) / concurrency;
            timing.post += us(t.post_ns) / concurrency;
        }
        return timing;
    }

    struct Item {
        ShareParts peer;
        Bytes server_ec;
        SecretBytes ec;
    };
    std::vector<Item> items(count);
    Bytes ek(count * mlkem768_ek_bytes), ct(count * mlkem768_ct_bytes);
    SecretBytes ss(count * mlkem768_secret_bytes);
    const bool compact = uses_compact_transport(implementation);
    if (compact) {
        // Group A uses EK first. Pack while checking wire length, without
        // dispatching workers or allocating a second copy of each EK.
        const auto& definition = spec(group);
        for (unsigned i = 0; i < count; ++i) {
            const auto& share = shares[i];
            if (share.size() != definition.client_share_bytes) {
                throw std::invalid_argument("incorrect RFC 10024 share length");
            }
            const auto* split = share.data() + mlkem768_ek_bytes;
            std::copy(share.data(), split, ek.data() + i * mlkem768_ek_bytes);
            items[i].peer.ecdhe.assign(split, share.data() + share.size());
        }
    } else {
        workers.run(count, [&](std::size_t i) {
            items[i].peer = decode_share(group, ShareRole::client, shares[i]);
            std::copy(items[i].peer.kem.begin(), items[i].peer.kem.end(), ek.data() + i * mlkem768_ek_bytes);
        });
    }
    timing.pre = us(wall.elapsed_ns());

    std::vector<double> x_samples(count);
    const auto x25519 = [&] {
        const Timer phase;
        workers.run(count, [&](std::size_t i) {
            const Timer active;
            auto& item = items[i];
            auto ecdhe = ecdhe_keygen(group);
            item.ec = ecdhe_derive(group, ecdhe, item.peer.ecdhe);
            item.server_ec = std::move(ecdhe.public_key);
            x_samples[i] = us(active.elapsed_ns());
        });
        timing.x = us(phase.elapsed_ns());
        for (const auto sample : x_samples) timing.x_service += sample / workers.parallelism(count);
        timing.x_dispatch = timing.x - timing.x_service;
    };
    if (path == Path::sync) x25519();
    const Timer submission;
    const auto execution = path == Path::graph ? GpuExecution::graph : GpuExecution::eager;
    const auto request = gpu.submit_batch(id, ek.data(), ek.size(), count, execution);
    timing.submit = us(submission.elapsed_ns());
    if (path != Path::sync) x25519();
    const Timer wait;
    const auto dev = gpu.wait_batch(request, ct.data(), ct.size(), ss.data(), ss.size());
    timing.wait = us(wait.elapsed_ns());
    record_gpu(timing, dev, compact);

    // Each worker can encode its completed response immediately after HKDF.
    std::vector<double> kdf(count);
    const Timer finalize;
    const auto finish_item = [&](std::size_t i) {
        const Timer phase;
        const auto& item = items[i];
        SecretBytes kem_secret(mlkem768_secret_bytes);
        std::memcpy(kem_secret.data(), ss.data() + i * mlkem768_secret_bytes, mlkem768_secret_bytes);
        auto shared = combine_shared_secret(group, item.ec, kem_secret);
        auto derived = derive_hybrid_key(shared);
        kdf[i] = us(phase.elapsed_ns());
        const auto* first = ct.data() + i * mlkem768_ct_bytes;
        auto share = encode_share(group, ShareRole::server, item.server_ec, Bytes(first, first + mlkem768_ct_bytes));
        if (verified != nullptr) (*verified)[i] = {std::move(share), std::move(shared), std::move(derived)};
    };
    // The default V2 route also finalizes the largest bucket on the caller thread.
    const bool inline_finalize = compact && (count <= 64 || implementation == GpuImplementation::cuda_v2);
    if (inline_finalize) {
        for (unsigned i = 0; i < count; ++i) finish_item(i);
    } else {
        workers.run(count, finish_item);
    }
    std::vector<Item>().swap(items);
    Bytes().swap(ek);
    Bytes().swap(ct);
    ss = SecretBytes();
    const auto finalize_us = us(finalize.elapsed_ns());
    if (compact) {
        // The ABI itself returns without waiting for device cleanup. Charge
        // any remainder to the same measured batch after host work overlaps it.
        const Timer fence;
        gpu.drain_cleanup();
        timing.clean_fence = us(fence.elapsed_ns());
    }
    timing.wall = us(wall.elapsed_ns());
    const auto final_workers = inline_finalize ? 1 : workers.parallelism(count);
    for (const auto phase : kdf) timing.kdf += phase / final_workers;
    timing.post = finalize_us - timing.kdf + timing.cleanse + timing.clean_fence;
    return timing;
}

double quantile(const std::vector<double>& sorted, double probability) {
    const auto rank = (sorted.size() - 1) * probability;
    const auto lo = static_cast<std::size_t>(rank);
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
}

void summarize(std::ostream& out, const Route& route, unsigned batch,
               unsigned round, unsigned order, const std::string& cpus, double round_wall,
               const std::vector<Timing>& samples, bool branch_events, bool full_offload) {
    const auto mean = [&](double Timing::*field) {
        double sum = 0;
        for (const auto& t : samples) sum += t.*field;
        return sum / samples.size();
    };
    const auto stage = [&](std::size_t i) {
        double total = 0;
        for (const auto& t : samples) total += t.stages[i];
        return total / samples.size();
    };
    std::vector<double> latencies;
    for (const auto& t : samples) latencies.push_back(t.wall);
    std::sort(latencies.begin(), latencies.end());
    out << spec(group).name << ',' << path_names[static_cast<unsigned>(route.path)] << ','
        << (route.path == Path::cpu ? "liboqs_avx2" : gpu_implementation_name(route.implementation))
        << ',' << batch << ",\"" << cpus << "\"," << round << ',' << order << ',' << samples.size() << ','
        << round_wall << ',' << mean(&Timing::wall)
        << ',' << quantile(latencies, .50) << ',' << quantile(latencies, .95) << ',' << quantile(latencies, .99)
        << ',' << (samples.size() * batch) / (round_wall / 1e6)
        << ',' << mean(&Timing::pre) << ',' << mean(&Timing::x) << ',' << mean(&Timing::cpu_kem)
        << ',' << mean(&Timing::g) << ',' << mean(&Timing::h2d) << ',' << mean(&Timing::kernel)
        << ',' << mean(&Timing::d2h) << ',' << mean(&Timing::kdf) << ',' << mean(&Timing::post)
        << ',' << mean(&Timing::submit) << ',' << mean(&Timing::wait) << ',' << mean(&Timing::cleanse)
        << ',' << mean(&Timing::validation) << ',' << mean(&Timing::pack) << ',' << mean(&Timing::reuse_wait)
        << ',' << mean(&Timing::clean_fence) << ',' << mean(&Timing::x_service)
        << ',' << mean(&Timing::x_dispatch) << ',' << mean(&Timing::kernel_outer)
        << ',' << mean(&Timing::graph_front) << ',' << mean(&Timing::graph_tail)
        << ',' << stage(0) << ',' << stage(1) << ',' << stage(2) << ',' << stage(3);
    if (branch_events) {
        out << ',' << mean(&Timing::x25519) << ',' << mean(&Timing::mlkem) << ',' << mean(&Timing::branch_overlap);
    }
    if (full_offload) out << ',' << (route.x25519 ? x25519_implementation_name(*route.x25519) : "");
    out << '\n';
}

void measure(const Options& opts, const Config& config, CpuWorkers& workers, std::ostream& out) {
    std::optional<GpuBackend> base, candidate;
    std::vector<Route> routes;
    const auto add_full = [&](std::optional<GpuBackend>& backend, X25519Implementation x25519) {
        auto& gpu = backend.emplace(opts.implementation, config.buckets, opts.phase_events,
                                    GpuOffloadMode::full_hybrid, opts.branch_events, x25519);
        routes.push_back({Path::full, opts.implementation, &gpu, x25519});
    };
    const auto x25519 = opts.x25519.value_or(default_x25519_implementation);
    if (opts.compare_x25519) {
        add_full(base, x25519);
        add_full(candidate, *opts.compare_x25519);
    } else {
        base.emplace(opts.implementation, config.buckets, opts.phase_events);
        if (opts.compare) candidate.emplace(*opts.compare, config.buckets);
        for (const auto path : paths) {
            if (opts.full_offload && path != Path::cpu && path != Path::graph) continue;
            routes.push_back({path, opts.implementation, &*base});
            if (opts.compare && path != Path::cpu) routes.push_back({path, *opts.compare, &*candidate});
        }
        if (opts.full_offload) add_full(candidate, x25519);
    }
    out << "group,path,implementation,batch,cpu_affinity,round,order,batches,round_wall_us,wall_mean_us,"
           "p50_us,p95_us,p99_us,requests_per_s,t_pre_us,t_x_us,t_cpu_kem_us,t_g_us,h2d_us,"
           "kernel_us,d2h_us,t_k_us,t_post_us,gpu_submit_us,gpu_wait_us,cleanse_us,validation_us,layout_pack_us,reuse_wait_us,clean_fence_us,x_service_us,x_dispatch_us,kernel_outer_us,graph_front_us,graph_tail_us,hash_us,matrix_gen_us,noise_us,ntt_fused_us";
    const bool branch_events = opts.full_offload && (opts.branch_events || opts.phase_events);
    if (branch_events) out << ",x25519_gpu_us,mlkem_gpu_us,branch_overlap_us";
    if (opts.full_offload) out << ",x25519_implementation";
    out << '\n';
    std::uint64_t id = 0;
    for (const auto batch : config.buckets) {
        if (opts.batch && batch != *opts.batch) continue;
        const auto warm = make_shares(batch * config.warmup);
        for (const auto& route : routes) {
            for (unsigned b = 0; b < config.warmup; ++b) {
                run_batch(route.path, workers, *route.backend, ++id, warm.data() + b * batch, batch, route.implementation);
            }
        }
        for (unsigned round = 1; round <= config.rounds; ++round) {
            const auto input = make_shares(batch * config.batches);
            // Reverse every pair's order between adjacent rounds. Inputs
            // shared by treatments here contain only public values.
            if (round > 1) std::reverse(routes.begin(), routes.end());
            unsigned order = 0;
            for (const auto& route : routes) {
                std::vector<Timing> samples(config.batches);
                const Timer timer;
                for (unsigned b = 0; b < config.batches; ++b) {
                    samples[b] = run_batch(route.path, workers, *route.backend, ++id,
                                           input.data() + b * batch, batch, route.implementation);
                }
                const auto elapsed = us(timer.elapsed_ns());
                summarize(out, route, batch, round, ++order, config.cpus, elapsed, samples,
                          branch_events, opts.full_offload);
            }
        }
    }
}

void verify(const Options& opts, const Config& config, CpuWorkers& workers) {
    GpuBackend gpu(opts.implementation, config.buckets, false,
                   opts.full_offload ? GpuOffloadMode::full_hybrid : GpuOffloadMode::split_mlkem,
                   false, opts.x25519.value_or(default_x25519_implementation));
    const auto routes = opts.full_offload ? std::vector<Path>{Path::full} : std::vector<Path>(paths.begin(), paths.end());
    for (const auto path : routes) {
        for (const unsigned batch : {1u, 17u, 128u}) {
            std::vector<ClientState> clients;
            Shares shares;
            std::vector<ServerResult> server;
            for (unsigned i = 0; i < batch; ++i) {
                clients.push_back(generate_client(group, Backend::liboqs));
                shares.push_back(clients.back().share);
            }
            run_batch(path, workers, gpu, static_cast<unsigned>(path), shares.data(), batch, opts.implementation, &server);
            for (unsigned i = 0; i < batch; ++i) {
                const auto client = finish(group, Backend::liboqs, std::move(clients[i]), server[i].share);
                if (!(client.shared_secret == server[i].shared_secret) || !(client.derived_key == server[i].derived_key)) {
                    throw std::runtime_error("hybrid overlap round trip failed");
                }
            }
        }
    }
    std::cout << (opts.full_offload ? "Full GPU Graph" : "Four hybrid paths")
              << " passed client/server round trips at B=1, B=17 and B=128\n";
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void diagnose(const Options& opts, const Config& config, std::ostream& out) {
    GpuBackend gpu(opts.implementation, config.buckets, opts.diagnose);
    if (opts.diagnose) {
        out << "batch,replay,h2d_us,kernel_us,d2h_us,wall_to_wipe_us,cleanse_us,device_clean_us";
        for (std::size_t i = 0; i < gpu_stage_count(opts.implementation); ++i) {
            out << ',' << gpu_stage_name(opts.implementation, i) << "_us";
        }
        out << '\n';
    }
    std::uint64_t id = 0;
    for (const auto batch : config.buckets) {
        if (opts.batch && batch != *opts.batch) continue;
        Bytes ek;
        ek.reserve(batch * mlkem768_ek_bytes);
        for (unsigned i = 0; i < batch; ++i) {
            const auto key = kem_keygen(group, Backend::liboqs);
            ek.insert(ek.end(), key.public_key.begin(), key.public_key.end());
        }
        Bytes ct(batch * mlkem768_ct_bytes);
        SecretBytes ss(batch * mlkem768_secret_bytes);
        const auto run = [&] {
            const auto token = gpu.submit_batch(++id, ek.data(), ek.size(), batch,
                                               opts.diagnose ? GpuExecution::graph : GpuExecution::eager);
            const auto times = gpu.wait_batch(token, ct.data(), ct.size(), ss.data(), ss.size());
            return std::make_pair(times, opts.diagnose ? gpu.device_cleanup_us(token) : 0);
        };
        for (unsigned i = 0; i < config.warmup; ++i) run();
        if (opts.profile) {
            check_cuda(cudaProfilerStart());
            run();
            check_cuda(cudaProfilerStop());
        } else {
            for (unsigned i = 0; i < config.diagnostic_batches; ++i) {
                const auto [t, device_clean] = run();
                out << batch << ',' << i + 1 << ',' << t.h2d_us << ',' << t.launch_us << ','
                    << t.d2h_us << ',' << t.wall_us << ',' << t.cleanse_us << ',' << device_clean;
                for (std::size_t phase = 0; phase < gpu_stage_count(opts.implementation); ++phase) {
                    out << ',' << t.stages_us[phase];
                }
                out << '\n';
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << "Options: --config FILE --output CSV --batch N --backend cuda_baseline|cuda_v2|cupqc_async "
                         "--compare BACKEND --full-offload --x25519 VARIANT --compare-x25519 VARIANT "
                         "--branch-events --verify --diagnose --profile --phase-events --workers-config FILE\n"
                         "X25519 variants: x25519_v1, x25519_int32, x25519_ladder2, x25519_ladder4_fast\n";
            return 0;
        }
        const auto opts = options(argc, argv);
        const auto config = load_config(opts.config);
        // CTest checks end-to-end correctness independent of the host's performance CPU list.
        cpu_set_t available;
        if (sched_getaffinity(0, sizeof(available), &available) != 0) throw std::runtime_error("read CPU affinity");
        const auto cpus = opts.verify ? bench::allowed_cpus(std::min(4, CPU_COUNT(&available)))
                                      : cpu_affinity(config.cpus);
        std::ofstream file;
        if (!opts.output.empty()) {
            file.open(opts.output);
            if (!file) throw std::runtime_error("cannot open output CSV");
        }
        auto& out = opts.output.empty() ? std::cout : file;
        if (opts.diagnose || opts.profile) diagnose(opts, config, out);
        else {
            std::ifstream work_config(opts.workers_config);
            std::string line, field, extra;
            unsigned chunk = 0;
            bool found = false;
            while (std::getline(work_config, line)) {
                std::istringstream row(line.substr(0, line.find('#')));
                if (!(row >> field)) continue;
                if (found || field != "cpu_work_chunk" || !(row >> chunk) || chunk > 128 || (row >> extra)) {
                    throw std::invalid_argument("invalid V3 worker configuration");
                }
                found = true;
            }
            if (!found) throw std::invalid_argument("missing cpu_work_chunk");
            CpuWorkers workers(cpus, chunk);
            if (opts.verify) verify(opts, config, workers);
            else measure(opts, config, workers, out);
        }
        out.flush();
        if (!out) throw std::runtime_error("cannot write output CSV");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
