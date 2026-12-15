#include "bench_common.hpp"
#include "ifma_x25519.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/cpu_workers.hpp"
#include "hykem/reverse_split.hpp"

#include <cuda_profiler_api.h>
#include <oqs/oqs.h>
#include <openssl/crypto.h>

#include <cmath>
#include <thread>
#include <sys/resource.h>
#include <fstream>
#include <functional>
#include <optional>
#include <cstring>
#include <set>
#include <sstream>

namespace {

using namespace hykem;
constexpr std::size_t kem_secret_bytes = 32;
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

enum class Path { cpu, sync, eager, graph, reverse, reverse_parallel, ifma_cpu, ifma_graph };
bool reverse_path(Path path) { return path == Path::reverse || path == Path::reverse_parallel; }

constexpr std::array paths{Path::cpu, Path::sync, Path::eager, Path::graph};
constexpr std::array path_names{"cpu_avx2_mt", "gpu_sync", "gpu_overlap_eager", "gpu_overlap_graph",
                                "reverse_split_graph", "reverse_parallel_hkdf", "cpu_ifma_mb8", "forward_ifma_mb8"};
constexpr const char* cpu_implementation(Group group) {
#ifdef OQS_ENABLE_KEM_ml_kem_768_x86_64
    if (group != Group::p384_mlkem1024) return "liboqs_avx2";
#endif
#ifdef OQS_ENABLE_KEM_ml_kem_1024_x86_64
    if (group == Group::p384_mlkem1024) return "liboqs_avx2";
#endif
    (void)group;
    return "liboqs_scalar";
}

GpuImplementation parse_backend(const std::string& name) {
    for (const auto implementation : {GpuImplementation::cuda_baseline, GpuImplementation::cupqc_async,
                                      GpuImplementation::cuda_v2_transport, GpuImplementation::cuda_v2_validate,
                                      GpuImplementation::cuda_v2_hash, GpuImplementation::cuda_v2_sampling, GpuImplementation::cuda_v2_ntt,
                                      GpuImplementation::cuda_v2_soa, GpuImplementation::cuda_v2_aosoa,
                                      GpuImplementation::cuda_v2, GpuImplementation::cuda_v2_legacy}) {
        if (name == gpu_implementation_name(implementation)) return implementation;
    }
    throw std::invalid_argument("unknown GPU backend: " + name);
}

struct Options {
    std::string config = HYKEM_V1_CONFIG;
    std::string workers_config = HYKEM_V3_WORKERS;
    bool phase_events = false;
    std::string output;
    std::optional<unsigned> batch;
    Group group = Group::x25519_mlkem768;
    GpuImplementation implementation = GpuImplementation::cuda_baseline;
    std::optional<GpuImplementation> compare;
    bool diagnose = false, profile = false, verify = false, graph_only = false, compare_events = false;
    bool workspace_comparison = false, cpu_only = false, reverse_split = false, reverse_events = false;
    std::optional<ReverseLayout> reverse_layout;
    bool compare_hkdf = false, ifma = false;
    unsigned warmup_iters = 0, jitter_idle_ms = 0;
};

Options options(int argc, char** argv) {
    Options result;
    std::optional<GpuImplementation> backend;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--phase-events") result.phase_events = true;
        else if (flag == "--diagnose") result.diagnose = true;
        else if (flag == "--profile") result.profile = true;
        else if (flag == "--verify") result.verify = true;
        else if (flag == "--graph-only") result.graph_only = true;
        else if (flag == "--ifma") result.ifma = true;
        else if (flag == "--cpu-only") result.cpu_only = true;
        else if (flag == "--reverse-split") result.reverse_split = true;
        else if (flag == "--reverse-events") result.reverse_events = true;
        else if (flag == "--compare-reverse-hkdf") result.compare_hkdf = true;
        else if (flag == "--compare-events") result.compare_events = true;
        else if (flag == "--workspace-comparison") {
            result.compare_events = true;
            result.workspace_comparison = true;
        }
        else {
            if (++i == argc) throw std::invalid_argument("missing value for " + flag);
            const std::string value = argv[i];
            if (flag == "--config") result.config = value;
            else if (flag == "--warmup-iters") result.warmup_iters = positive(value);
            else if (flag == "--jitter-idle-ms") result.jitter_idle_ms = positive(value);
            else if (flag == "--output") result.output = value;
            else if (flag == "--workers-config") result.workers_config = value;
            else if (flag == "--reverse-layout") {
                if (value == "packed") result.reverse_layout = ReverseLayout::packed;
                else if (value == "spread") result.reverse_layout = ReverseLayout::spread;
                else throw std::invalid_argument("unknown reverse X25519 layout");
            }
            else if (flag == "--batch") result.batch = positive(value);
            else if (flag == "--group") result.group = parse_group(value);
            else if (flag == "--backend") backend = parse_backend(value);
            else if (flag == "--compare") result.compare = parse_backend(value);
            else throw std::invalid_argument("unknown option: " + flag);
        }
    }
    result.implementation = backend.value_or(result.group == Group::x25519_mlkem768
                                                ? GpuImplementation::cuda_baseline
                                                : GpuImplementation::cuda_v2);
    if (result.batch && std::find(frozen.begin(), frozen.end(), *result.batch) == frozen.end()) {
        throw std::invalid_argument("--batch must be in the frozen batch matrix");
    }
    if ((result.phase_events && (result.diagnose || result.profile || result.verify || result.compare ||
                                result.implementation != GpuImplementation::cuda_v2)) ||
        (result.profile && (!result.batch || result.diagnose || result.verify)) ||
        (result.diagnose && (result.verify || result.implementation == GpuImplementation::cupqc_async)) ||
        (result.compare && (*result.compare == result.implementation || result.profile || result.diagnose || result.verify)) ||
        (result.graph_only && (result.profile || result.diagnose || result.verify || result.compare_events)) ||
        (result.compare_events && !result.compare) ||
        (result.workspace_comparison && (result.implementation != GpuImplementation::cuda_v2 ||
                                          result.compare != GpuImplementation::cupqc_async))) {
        throw std::invalid_argument("incompatible profiling or comparison options");
    }
    if ((result.cpu_only || result.reverse_split) &&
        (result.graph_only || (result.verify && result.cpu_only) || result.compare || result.profile || result.diagnose ||
         result.compare_events || result.phase_events || (result.cpu_only && result.reverse_split))) {
        throw std::invalid_argument("incompatible closed comparison options");
    }
    if ((result.compare_hkdf && (!result.reverse_split || result.verify ||
                                 (result.batch && *result.batch != 64 && *result.batch != 128))) ||
        (result.reverse_layout && !result.reverse_split) ||
        (result.reverse_events && (result.group != Group::x25519_mlkem768 || result.cpu_only ||
                                  result.reverse_split || result.verify || result.diagnose ||
                                  result.profile || result.graph_only || result.compare || result.compare_events ||
                                  result.phase_events))) {
        throw std::invalid_argument("incompatible reverse X25519 measurement options");
    }
    if ((result.jitter_idle_ms && (!result.warmup_iters || result.batch != 128 || result.ifma ||
                                   result.reverse_layout || result.compare_hkdf)) ||
        (result.warmup_iters && (!result.reverse_split || result.verify)))
        throw std::invalid_argument("use --reverse-split --warmup-iters N with --batch 128 for idle diagnostics");
    if (result.ifma) {
#ifdef HYKEM_BENCH_IFMA
        if (!result.reverse_split || result.compare_hkdf) throw std::invalid_argument("--ifma requires --reverse-split");
        bench::check_ifma_cpu();
#else
        throw std::invalid_argument("build with HYKEM_MBX_ARCHIVE and HYKEM_MBX_INCLUDE");
#endif
    }
    if (result.reverse_split && (result.group != Group::x25519_mlkem768 ||
                                 result.implementation != GpuImplementation::cuda_v2)) {
        throw std::invalid_argument("--reverse-split requires Group A and --backend cuda_v2");
    }
    if (!result.verify && !result.profile && !result.diagnose && !result.compare_events && !result.reverse_events &&
        std::string_view(cpu_implementation(result.group)) == "liboqs_avx2") {
        if (!OQS_CPU_has_extension(OQS_CPU_EXT_AVX2) || !OQS_CPU_has_extension(OQS_CPU_EXT_BMI2) ||
            !OQS_CPU_has_extension(OQS_CPU_EXT_POPCNT)) {
            throw std::runtime_error("CPU lacks AVX2/BMI2/POPCNT for the liboqs CPU baseline");
        }
    }
    if (!result.verify && !result.cpu_only && !result.profile && !result.diagnose && !result.compare_events &&
        !result.reverse_events &&
        std::string_view(cpu_implementation(result.group)) != "liboqs_avx2") {
        throw std::invalid_argument("use --cpu-only for the scalar liboqs build");
    }
    return result;
}

using Shares = std::vector<Bytes>;

Shares make_shares(Group group, unsigned count) {
    Shares shares;
    shares.reserve(count);
    for (unsigned i = 0; i < count; ++i) shares.push_back(generate_client(group, Backend::liboqs).share);
    return shares;
}

struct Timing {
    double wall = 0, pre = 0, x = 0, cpu_kem = 0, g = 0, h2d = 0, kernel = 0, d2h = 0;
    double kdf = 0, post = 0, submit = 0, wait = 0, cleanse = 0;
    double validation = 0, pack = 0, reuse_wait = 0, clean_fence = 0;
    double cpu_kem_wall = 0, cpu_kem_dispatch = 0, finalize_wall = 0;
    std::array<double, 4> stages{};
    double x_service = 0, x_dispatch = 0, kernel_outer = 0, graph_front = 0, graph_tail = 0;
};

double us(std::uint64_t ns) { return static_cast<double>(ns) / 1000; }

Timing run_batch(Path path, CpuWorkers& workers, GpuBackend* backend, Group group, std::uint64_t id,
                 const Bytes* shares, unsigned count, GpuImplementation implementation,
                 std::vector<ServerResult>* verified = nullptr) {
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
    const auto& definition = spec(group);
    const auto ek_bytes = definition.kem_public_bytes;
    const auto ct_bytes = definition.kem_ciphertext_bytes;
    std::vector<Item> items(count);
#ifdef HYKEM_BENCH_IFMA
    const auto vector_x = [&] {
        const Timer phase;
        const unsigned packs = (count+7)/8;
        std::vector<double> times(packs);
        workers.run(packs, [&](std::size_t pack) {
            const Timer active;
            const Bytes* peers[8]{};
            Bytes* pubs[8]{};
            SecretBytes* secrets[8]{};
            const auto n = std::min<std::size_t>(8, count-8*pack);
            for (unsigned j=0; j<n; ++j) {
                auto& item = items[8*pack+j];
                peers[j] = &item.peer.ecdhe;
                pubs[j] = &item.server_ec;
                secrets[j] = &item.ec;
            }
            bench::ifma_x25519(peers,pubs,secrets,n);
            times[pack] = us(active.elapsed_ns());
        }, 1);
        timing.x = us(phase.elapsed_ns());
        for (const auto t : times) timing.x_service += t/workers.parallelism(packs);
        timing.x_dispatch = timing.x-timing.x_service;
    };
    if (path == Path::ifma_cpu) {
        for (unsigned i=0; i<count; ++i) items[i].peer = decode_share(group,ShareRole::client,shares[i]);
        timing.pre = us(wall.elapsed_ns());
        vector_x();
        std::vector<double> kem(count), kdf(count);
        workers.run(count, [&](std::size_t i) {
            const Timer phase;
            auto& item = items[i];
            auto k = kem_encaps(group,Backend::liboqs,item.peer.kem);
            kem[i] = us(phase.elapsed_ns());
            auto ss = combine_shared_secret(group,item.ec,k.shared_secret);
            auto key = derive_hybrid_key(ss);
            kdf[i] = us(phase.elapsed_ns())-kem[i];
            auto encoded = encode_share(group,ShareRole::server,item.server_ec,k.ciphertext);
            if (verified) (*verified)[i] = {std::move(encoded),std::move(ss),std::move(key)};
        });
        items.clear();
        timing.wall = us(wall.elapsed_ns());
        for (unsigned i=0; i<count; ++i) {
            timing.cpu_kem += kem[i]/workers.parallelism(count);
            timing.kdf += kdf[i]/workers.parallelism(count);
        }
        timing.post = timing.wall-timing.pre-timing.x-timing.cpu_kem-timing.kdf;
        return timing;
    }
#endif
    auto& gpu = *backend;
    Bytes ek(count * ek_bytes), ct(count * ct_bytes);
    SecretBytes ss(count * kem_secret_bytes);
    const bool compact = uses_compact_transport(implementation);
    if (compact) {
        // Pack directly from the group's wire order while checking length.
        const auto ec_offset = definition.kem_first ? ek_bytes : 0;
        const auto ek_offset = definition.kem_first ? 0 : definition.ecdhe_share_bytes;
        for (unsigned i = 0; i < count; ++i) {
            const auto& share = shares[i];
            if (share.size() != definition.client_share_bytes) {
                throw std::invalid_argument("incorrect RFC 10024 share length");
            }
            std::copy_n(share.data() + ek_offset, ek_bytes, ek.data() + i * ek_bytes);
            const auto* ec = share.data() + ec_offset;
            items[i].peer.ecdhe.assign(ec, ec + definition.ecdhe_share_bytes);
        }
    } else {
        workers.run(count, [&](std::size_t i) {
            items[i].peer = decode_share(group, ShareRole::client, shares[i]);
            std::copy(items[i].peer.kem.begin(), items[i].peer.kem.end(), ek.data() + i * ek_bytes);
        });
    }
    timing.pre = us(wall.elapsed_ns());

    std::vector<double> x_samples(count);
    const auto derive_ecdhe = [&] {
#ifdef HYKEM_BENCH_IFMA
        if (path == Path::ifma_graph) { vector_x(); return; }
#endif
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
    if (path == Path::sync) derive_ecdhe();
    const Timer submission;
    const auto execution = (path == Path::graph || path == Path::ifma_graph) ? GpuExecution::graph : GpuExecution::eager;
    const auto request = gpu.submit_batch(id, ek.data(), ek.size(), count, execution);
    timing.submit = us(submission.elapsed_ns());
    try {
        if (path != Path::sync) derive_ecdhe();
    } catch (...) {
        // Low-order peers can fail after the independent KEM has launched.
        // Retire the generation and discard its secrets before propagating.
        gpu.wait_batch(request, ct.data(), ct.size(), ss.data(), ss.size());
        ss = SecretBytes();
        gpu.drain_cleanup();
        throw;
    }
    const Timer wait;
    const auto dev = gpu.wait_batch(request, ct.data(), ct.size(), ss.data(), ss.size());
    timing.wait = us(wait.elapsed_ns());
    timing.h2d = dev.h2d_us;
    timing.kernel = dev.launch_us;
    timing.d2h = dev.d2h_us;
    timing.g = dev.h2d_us + dev.launch_outer_us + dev.d2h_us;
    timing.kernel_outer = dev.launch_outer_us;
    timing.graph_front = dev.graph_front_us;
    timing.graph_tail = dev.graph_tail_us;
    std::copy_n(dev.stages_us.begin(), timing.stages.size(), timing.stages.begin());
    timing.cleanse = dev.cleanse_us;
    timing.validation = dev.validation_us;
    timing.pack = dev.pack_us + (compact ? timing.pre : 0);
    timing.reuse_wait = dev.reuse_wait_us;

    // Each worker can encode its completed response immediately after HKDF.
    std::vector<double> kdf(count);
    const Timer finalize;
    const auto finish_item = [&](std::size_t i) {
        const Timer phase;
        const auto& item = items[i];
        SecretBytes kem_secret(kem_secret_bytes);
        std::memcpy(kem_secret.data(), ss.data() + i * kem_secret_bytes, kem_secret_bytes);
        auto shared = combine_shared_secret(group, item.ec, kem_secret);
        auto derived = derive_hybrid_key(shared);
        kdf[i] = us(phase.elapsed_ns());
        const auto* first = ct.data() + i * ct_bytes;
        auto share = encode_share(group, ShareRole::server, item.server_ec, Bytes(first, first + ct_bytes));
        if (verified != nullptr) (*verified)[i] = {std::move(share), std::move(shared), std::move(derived)};
    };
    // Both production GPU backends use the same finalization for every bucket.
    const bool inline_finalize = compact && (count <= 64 || implementation == GpuImplementation::cuda_v2 ||
                                              implementation == GpuImplementation::cupqc_async);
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

Timing run_reverse(CpuWorkers& workers, ReverseSplitBackend& gpu, std::uint64_t id,
                   const Bytes* shares, unsigned count, bool parallel, std::vector<ServerResult>* verified = nullptr) {
    if (verified) verified->resize(count);
    constexpr auto group = Group::x25519_mlkem768;
    const Timer wall;
    Timing timing;
    {
        X25519BatchOutput x(count);
        std::vector<KemEncapsulation> kem(count);
        std::vector<double> kem_samples(count);
        Bytes peers(count * x25519_bytes);
        for (unsigned i = 0; i < count; ++i) {
            if (shares[i].size() != spec(group).client_share_bytes) {
                throw std::invalid_argument("wrong Group A client share length");
            }
            std::copy_n(shares[i].data() + mlkem768_ek_bytes, x25519_bytes, peers.data() + i * x25519_bytes);
        }
        timing.pre = us(wall.elapsed_ns());
        const Timer submit;
        const auto token = gpu.submit(id, peers);
        timing.submit = us(submit.elapsed_ns());
        const Timer kem_clock;
        try {
            workers.run(count, [&](std::size_t i) {
                const Timer stage;
                const auto& share = shares[i];
                // The CPU backend validates the modulus and generates fresh coins.
                kem[i] = kem_encaps(group, Backend::liboqs, Bytes(share.begin(), share.begin() + mlkem768_ek_bytes));
                kem_samples[i] = us(stage.elapsed_ns());
            });
        } catch (...) {
            gpu.drain();
            throw;
        }
        timing.cpu_kem_wall = us(kem_clock.elapsed_ns());
        for (const auto sample : kem_samples) timing.cpu_kem += sample / workers.parallelism(count);
        timing.cpu_kem_dispatch = timing.cpu_kem_wall - timing.cpu_kem;
        const Timer wait;
        const auto dev = gpu.wait(token, x);
        timing.wait = us(wait.elapsed_ns());
        timing.h2d = dev.h2d_us;
        timing.kernel = dev.launch_us;
        timing.d2h = dev.d2h_us;
        timing.g = dev.wall_us;
        timing.cleanse = dev.cleanse_us;
        const Timer finalize;
        const auto finish_item = [&](std::size_t i) {
            if (!x.accepted(i)) throw std::invalid_argument("low-order X25519 input");
            const Timer kdf;
            SecretBytes secret(x25519_bytes);
            std::copy_n(x.secrets.data() + i * x25519_bytes, x25519_bytes, secret.data());
            auto shared = combine_shared_secret(group, secret, kem[i].shared_secret);
            auto derived = derive_hybrid_key(shared);
            kem_samples[i] = us(kdf.elapsed_ns());
            const auto first = x.public_keys.begin() + i * x25519_bytes;
            auto encoded = encode_share(group, ShareRole::server, Bytes(first, first + x25519_bytes), kem[i].ciphertext);
            if (verified) (*verified)[i] = {std::move(encoded), std::move(shared), std::move(derived)};
        };
        if (parallel) workers.run(count, finish_item);
        else for (unsigned i = 0; i < count; ++i) finish_item(i);
        timing.finalize_wall = us(finalize.elapsed_ns());
        const auto final_workers = parallel ? workers.parallelism(count) : 1;
        for (const auto sample : kem_samples) timing.kdf += sample / final_workers;
        timing.post = timing.finalize_wall - timing.kdf + timing.cleanse;
    }
    const Timer fence;
    gpu.drain();
    timing.clean_fence = us(fence.elapsed_ns());
    timing.post += timing.clean_fence;
    timing.wall = us(wall.elapsed_ns());
    return timing;
}

double quantile(const std::vector<double>& sorted, double probability) {
    const auto rank = (sorted.size() - 1) * probability;
    const auto lo = static_cast<std::size_t>(rank);
    const auto hi = std::min(lo + 1, sorted.size() - 1);
    return sorted[lo] + (rank - lo) * (sorted[hi] - sorted[lo]);
}

void summarize(std::ostream& out, Group group, Path path, GpuImplementation implementation, unsigned batch,
               unsigned round, unsigned order, const std::string& cpus, double round_wall,
               const std::vector<Timing>& samples, ReverseLayout reverse_layout = ReverseLayout::packed) {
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
    const bool scalar = path == Path::cpu && std::string_view(cpu_implementation(group)) == "liboqs_scalar";
    out << spec(group).name << ',' << (scalar ? "cpu_scalar_mt" : path_names[static_cast<unsigned>(path)]) << ','
        << (path == Path::ifma_cpu ? "mbx_k1_liboqs_avx2" : path == Path::ifma_graph ? "mbx_k1_cuda_v2" : path == Path::cpu ? cpu_implementation(group) :
            (reverse_path(path) ? (reverse_layout == ReverseLayout::spread ? "x25519_ladder4_spread" : "x25519_ladder4_fast")
                                : gpu_implementation_name(implementation)))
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
        << ',' << stage(0) << ',' << stage(1) << ',' << stage(2) << ',' << stage(3)
        << ',' << mean(&Timing::cpu_kem_wall) << ',' << mean(&Timing::cpu_kem_dispatch)
        << ',' << mean(&Timing::finalize_wall) << '\n';
}

// Diagnostic only. Keep the cryptographic work and waits of run_reverse,
// and buffer all probes until the paired trials have finished.
void jitter(const Options& opts, const Config& cfg, CpuWorkers& pool, std::ostream& out) {
    constexpr unsigned batch=128;
    ReverseSplitBackend gpu(cfg.buckets);
    struct Record {
        unsigned round, order, warm, rep;
        std::uint64_t id;
        std::int64_t begin, end;
        long minor, major, voluntary, involuntary;
        Timing t;
    };
    std::vector<Record> records;
    records.reserve(cfg.rounds*(opts.warmup_iters+2*cfg.batches));
    const auto stamp=[] {
        return std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    };
    std::uint64_t id=0;
    for (unsigned round=1;round<=cfg.rounds;++round) {
        const auto inputs=make_shares(opts.group,batch*cfg.batches);
        for (unsigned pos=0;pos<2;++pos) {
            const auto warm=(round+pos)%2==0 ? opts.warmup_iters : 0;
            std::this_thread::sleep_for(std::chrono::milliseconds(opts.jitter_idle_ms));
            for (unsigned i=0;i<warm+cfg.batches;++i) {
                const auto rep=i<warm ? 0 : i-warm+1;
                const auto* in=inputs.data()+batch*(rep ? rep-1 : i%cfg.batches);
                rusage a{},b{};
                if (getrusage(RUSAGE_SELF,&a)) throw std::runtime_error("read host counters");
                const auto begin=stamp();
                auto t=run_reverse(pool,gpu,++id,in,batch,false);
                const auto end=stamp();
                if (getrusage(RUSAGE_SELF,&b)) throw std::runtime_error("read host counters");
                records.push_back({round,pos+1,warm,rep,id,begin,end,b.ru_minflt-a.ru_minflt,b.ru_majflt-a.ru_majflt,
                                   b.ru_nvcsw-a.ru_nvcsw,b.ru_nivcsw-a.ru_nivcsw,t});
            }
        }
    }
    out<<"round,order,warmup_iters,repetition,graph_replay,begin_us,end_us,minor_faults,major_faults,voluntary_switches,"
         "involuntary_switches,kernel_us,submit_us,wait_us,h2d_us,d2h_us,graph_front_us,wall_us,idle_ms,cpu_affinity\n";
    for (const auto& r:records) {
        const auto& t=r.t;
        out<<r.round<<','<<r.order<<','<<r.warm<<','<<r.rep<<','<<r.id<<','<<r.begin<<','<<r.end<<','
           <<r.minor<<','<<r.major<<','<<r.voluntary<<','<<r.involuntary<<','<<t.kernel<<','<<t.submit<<','
           <<t.wait<<','<<t.h2d<<','<<t.d2h<<','<<t.g-t.h2d-t.kernel-t.d2h<<','<<t.wall<<','
           <<opts.jitter_idle_ms<<",\""<<cfg.cpus<<"\"\n";
    }
}

void measure(const Options& opts, const Config& config, CpuWorkers& workers, std::ostream& out) {
    std::optional<GpuBackend> base;
    if (!opts.cpu_only && !opts.compare_hkdf) base.emplace(opts.implementation, config.buckets, opts.phase_events, opts.group);
    std::optional<ReverseSplitBackend> reverse;
    const auto reverse_layout = opts.reverse_layout.value_or(ReverseLayout::packed);
    if (opts.reverse_split) {
        reverse.emplace(config.buckets, reverse_layout);
    }
    std::unique_ptr<GpuBackend> candidate;
    if (opts.compare) candidate = std::make_unique<GpuBackend>(*opts.compare, config.buckets, false, opts.group);
    struct Route { Path path; GpuImplementation implementation; GpuBackend* backend; };
    std::vector<Route> routes;
    for (const auto path : paths) {
        if (opts.compare_hkdf) break;
        if (opts.cpu_only && path != Path::cpu) continue;
        if ((opts.graph_only || opts.reverse_split) && path != Path::cpu && path != Path::graph) continue;
        routes.push_back({path, opts.implementation, base ? &*base : nullptr});
        if (candidate && path != Path::cpu) routes.push_back({path, *opts.compare, candidate.get()});
    }
    if (opts.ifma) {
        routes.push_back({Path::ifma_cpu, opts.implementation, nullptr});
        routes.push_back({Path::ifma_graph, opts.implementation, &*base});
    }
    if (reverse) routes.push_back({Path::reverse, opts.implementation, nullptr});
    if (opts.compare_hkdf) routes.push_back({Path::reverse_parallel, opts.implementation, nullptr});
    const auto execute = [&](const Route& route, std::uint64_t id, const Bytes* input, unsigned batch) {
        if (reverse_path(route.path)) {
            return run_reverse(workers, *reverse, id, input, batch, route.path == Path::reverse_parallel);
        }
        return run_batch(route.path, workers, route.backend, opts.group, id, input, batch, route.implementation);
    };
    out << "group,path,implementation,batch,cpu_affinity,round,order,batches,round_wall_us,wall_mean_us,"
           "p50_us,p95_us,p99_us,requests_per_s,t_pre_us,t_x_us,t_cpu_kem_us,t_g_us,h2d_us,"
           "kernel_us,d2h_us,t_k_us,t_post_us,gpu_submit_us,gpu_wait_us,cleanse_us,validation_us,layout_pack_us,reuse_wait_us,clean_fence_us,x_service_us,x_dispatch_us,kernel_outer_us,graph_front_us,graph_tail_us,hash_us,matrix_gen_us,noise_us,ntt_fused_us,cpu_kem_wall_us,cpu_kem_dispatch_us,finalize_wall_us\n";
    std::uint64_t id = 0;
    for (const auto batch : config.buckets) {
        if (opts.batch && batch != *opts.batch) continue;
        if (opts.compare_hkdf && batch != 64 && batch != 128) continue;
        const auto warm = make_shares(opts.group, batch * config.warmup);
        for (const auto& route : routes) {
            for (unsigned b = 0; b < config.warmup; ++b) {
                execute(route, ++id, warm.data() + b * batch, batch);
            }
        }
        for (unsigned round = 1; round <= config.rounds; ++round) {
            const auto input = make_shares(opts.group, batch * config.batches);
            // Rotate the graph-only comparison so each route runs in every
            // position. Retain the established reverse order for the full matrix.
            if (round > 1) {
                if (opts.graph_only || opts.reverse_split) std::rotate(routes.begin(), routes.begin() + 1, routes.end());
                else std::reverse(routes.begin(), routes.end());
            }
            unsigned order = 0;
            for (const auto& route : routes) {
                // Optional per-route warmup after input generation and CPU-only
                // intervals. Never reuse coins or private keys across replays.
                if ((route.path != Path::cpu && route.backend) || reverse_path(route.path)) {
                    for (unsigned i=0;i<opts.warmup_iters;++i)
                        execute(route,++id,warm.data()+batch*(i%config.warmup),batch);
                }
                std::vector<Timing> samples(config.batches);
                const Timer timer;
                for (unsigned b = 0; b < config.batches; ++b) {
                    samples[b] = execute(route, ++id, input.data() + b * batch, batch);
                }
                const auto elapsed = us(timer.elapsed_ns());
                summarize(out, opts.group, route.path, route.implementation, batch, round, ++order,
                          config.cpus, elapsed, samples, reverse_layout);
            }
        }
    }
}

void reverse_events(const Options& opts, const Config& config, std::ostream& out) {
    ReverseSplitBackend packed(config.buckets, ReverseLayout::packed), spread(config.buckets, ReverseLayout::spread);
    const std::array<ReverseSplitBackend*, 2> backends{&packed, &spread};
    const std::array<const char*, 2> names{"packed", "spread"};
    std::uint64_t id = 0;
    out << "batch,layout,round,repetition,order,kernel_us,t_g_us,h2d_us,d2h_us,cpu_affinity\n";
    for (const unsigned batch : {16u, 32u, 64u, 128u}) {
        if (opts.batch && batch != *opts.batch) continue;
        auto shares = make_shares(Group::x25519_mlkem768, batch);
        Bytes peers(batch * x25519_bytes);
        for (unsigned i = 0; i < batch; ++i) {
            std::copy_n(shares[i].data() + mlkem768_ek_bytes, x25519_bytes, peers.data() + i * x25519_bytes);
        }
        X25519BatchOutput output(batch);
        const auto run = [&](unsigned index) {
            auto& gpu = *backends[index];
            const auto token = gpu.submit(++id, peers);
            auto times = gpu.wait(token, output);
            gpu.drain();
            return times;
        };
        for (unsigned warm = 0; warm < config.warmup; ++warm) {
            run(0);
            run(1);
        }
        for (unsigned round = 1; round <= config.rounds; ++round) {
            for (unsigned i = 0; i < config.batches; ++i) {
                for (unsigned pos = 0; pos < backends.size(); ++pos) {
                    const auto index = (round + i + pos) % backends.size();
                    const auto time = run(index);
                    out << batch << ',' << names[index] << ',' << round << ',' << i + 1 << ',' << pos + 1 << ','
                        << time.launch_us << ',' << time.wall_us << ',' << time.h2d_us << ',' << time.d2h_us
                        << ",\"" << config.cpus << "\"\n";
                }
            }
        }
    }
}

void verify(const Options& opts, const Config& config, CpuWorkers& workers) {
    if (opts.ifma) {
        GpuBackend engine(opts.implementation,config.buckets,false,opts.group);
        for (auto route : {Path::ifma_cpu, Path::ifma_graph}) {
            for (unsigned count : {1,3,4,8,16,17,32,64,65,128}) {
                std::vector<ClientState> clients;
                Shares input;
                for (unsigned i=0;i<count;++i) {
                    clients.push_back(generate_client(opts.group,Backend::openssl));
                    input.push_back(clients.back().share);
                }
                std::vector<ServerResult> results;
                run_batch(route,workers,&engine,opts.group,count,input.data(),count,opts.implementation,&results);
                for (unsigned i=0;i<count;++i) {
                    auto check=finish(opts.group,Backend::openssl,std::move(clients[i]),results[i].share);
                    if (!(check.shared_secret==results[i].shared_secret) || !(check.derived_key==results[i].derived_key))
                        throw std::runtime_error("MB8/OpenSSL mismatch");
                }
            }
        }
        auto low = generate_client(opts.group,Backend::openssl).share;
        std::fill(low.end()-32,low.end(),0);
        for (auto route : {Path::ifma_cpu, Path::ifma_graph}) {
            for (unsigned id = 1; id <= 3; ++id) {
                bool rejected = false;
                try { run_batch(route,workers,&engine,opts.group,id,&low,1,opts.implementation); }
                catch (const std::invalid_argument&) { rejected = true; }
                if (!rejected) throw std::runtime_error("accepted low-order X25519 key");
            }
        }
    }
    if (opts.reverse_split) {
        ReverseSplitBackend reverse(config.buckets, opts.reverse_layout.value_or(ReverseLayout::packed));
        constexpr std::array<std::pair<unsigned, bool>, 9> cases{{
            {1, false}, {3, false}, {16, false}, {17, false}, {64, false},
            {65, false}, {128, false}, {64, true}, {128, true}
        }};
        for (const auto& [batch, parallel] : cases) {
            std::vector<ClientState> clients;
            Shares shares;
            for (unsigned i = 0; i < batch; ++i) {
                clients.push_back(generate_client(opts.group, Backend::openssl));
                shares.push_back(clients.back().share);
            }
            std::vector<ServerResult> server;
            run_reverse(workers, reverse, batch, shares.data(), batch, parallel, &server);
            for (unsigned i = 0; i < batch; ++i) {
                const auto client = finish(opts.group, Backend::openssl, std::move(clients[i]), server[i].share);
                if (!(client.shared_secret == server[i].shared_secret) || !(client.derived_key == server[i].derived_key)) {
                    throw std::runtime_error("reverse split closed path disagrees with OpenSSL client");
                }
            }
        }
        return;
    }
    GpuBackend gpu(opts.implementation, config.buckets, false, opts.group);
    for (const auto path : paths) {
        for (const unsigned batch : {1u, 17u, 128u}) {
            std::vector<ClientState> clients;
            Shares shares;
            std::vector<ServerResult> server;
            for (unsigned i = 0; i < batch; ++i) {
                clients.push_back(generate_client(opts.group, Backend::liboqs));
                shares.push_back(clients.back().share);
            }
            run_batch(path, workers, &gpu, opts.group, static_cast<unsigned>(path), shares.data(), batch, opts.implementation, &server);
            for (unsigned i = 0; i < batch; ++i) {
                const auto client = finish(opts.group, Backend::liboqs, std::move(clients[i]), server[i].share);
                if (!(client.shared_secret == server[i].shared_secret) || !(client.derived_key == server[i].derived_key)) {
                    throw std::runtime_error("hybrid overlap round trip failed");
                }
            }
        }
    }
    std::cout << "Four hybrid paths passed client/server round trips at B=1, B=17 and B=128\n";
}

void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

Bytes make_encapsulation_keys(Group group, unsigned batch) {
    Bytes ek;
    ek.reserve(batch * spec(group).kem_public_bytes);
    for (unsigned i = 0; i < batch; ++i) {
        const auto key = kem_keygen(group, Backend::liboqs);
        ek.insert(ek.end(), key.public_key.begin(), key.public_key.end());
    }
    return ek;
}

void compare_events(const Options& opts, const Config& config, std::ostream& out) {
    GpuBackend base(opts.implementation, config.buckets, false, opts.group);
    GpuBackend candidate(*opts.compare, config.buckets, false, opts.group);
    std::vector<std::pair<GpuImplementation, GpuBackend*>> routes{{opts.implementation, &base}, {*opts.compare, &candidate}};
    std::optional<GpuBackend> legacy;
    if (opts.workspace_comparison) {
        const auto impl = GpuImplementation::cuda_v2_legacy;
        legacy.emplace(impl, config.buckets, false, opts.group);
        routes.emplace_back(impl, &*legacy);
    }
    out << "group,implementation,batch,replay,order,h2d_us,kernel_us,d2h_us,wall_to_wipe_us,"
           "cleanse_us,device_clean_us,workspace_bytes_per_request,cpu_affinity";
    if (opts.workspace_comparison) out << ",round";
    out << '\n';
    std::uint64_t id = 0;
    for (const auto batch : config.buckets) {
        if (opts.batch && batch != *opts.batch) continue;
        const auto ek = make_encapsulation_keys(opts.group, batch);
        Bytes ct(batch * spec(opts.group).kem_ciphertext_bytes);
        SecretBytes ss(batch * kem_secret_bytes);
        const auto replay = [&](GpuBackend& gpu) {
            const auto token = gpu.submit_batch(++id, ek.data(), ek.size(), batch, GpuExecution::graph);
            const auto times = gpu.wait_batch(token, ct.data(), ct.size(), ss.data(), ss.size());
            OPENSSL_cleanse(ss.data(), ss.size());
            return std::make_pair(times, gpu.device_cleanup_us(token));
        };
        const auto rounds = opts.workspace_comparison ? config.rounds : 1;
        for (unsigned round = 0; round < rounds; ++round) {
            for (unsigned sample = 0; sample < config.warmup + config.diagnostic_batches; ++sample) {
                for (unsigned order = 0; order < routes.size(); ++order) {
                    const auto [implementation, gpu] = routes[(order + sample + round) % routes.size()];
                    const auto [t, device_clean] = replay(*gpu);
                    if (sample < config.warmup) continue;
                    out << spec(opts.group).name << ',' << gpu_implementation_name(implementation) << ',' << batch
                        << ',' << sample - config.warmup + 1 << ',' << order + 1 << ',' << t.h2d_us << ','
                        << t.launch_us << ',' << t.d2h_us << ',' << t.wall_us << ',' << t.cleanse_us << ','
                        << device_clean << ',' << gpu->workspace_bytes_per_request() << ",\"" << config.cpus << '"';
                    if (opts.workspace_comparison) out << ',' << round + 1;
                    out << '\n';
                }
            }
        }
    }
}

void diagnose(const Options& opts, const Config& config, std::ostream& out) {
    GpuBackend gpu(opts.implementation, config.buckets, opts.diagnose, opts.group);
    const auto& definition = spec(opts.group);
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
        const auto ek = make_encapsulation_keys(opts.group, batch);
        Bytes ct(batch * definition.kem_ciphertext_bytes);
        SecretBytes ss(batch * kem_secret_bytes);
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
                         "--compare BACKEND --verify --diagnose --profile --phase-events --workers-config FILE\n"
                         "         --reverse-split --warmup-iters N [--batch 128 --jitter-idle-ms N]\n"
                         "         --cpu-only --reverse-split [--ifma] [--reverse-layout packed|spread] --reverse-events --compare-reverse-hkdf\n"
                         "         --graph-only (closed CPU/Graph routes) --compare-events (isolated GPU Graph pair)\n"
                         "         --workspace-comparison (isolated cuda_v2 / V7 layout / cuPQC across seven rounds)\n"
                         "         --group X25519MLKEM768|SecP256r1MLKEM768|SecP384r1MLKEM1024\n";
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
        if (opts.reverse_events) reverse_events(opts, config, out);
        else if (opts.compare_events) compare_events(opts, config, out);
        else if (opts.diagnose || opts.profile) diagnose(opts, config, out);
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
            else if (opts.jitter_idle_ms) jitter(opts,config,workers,out);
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
