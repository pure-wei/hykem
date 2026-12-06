#include "hykem/cpu_workers.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

using namespace hykem;
using Clock = std::chrono::steady_clock;
constexpr unsigned rounds = 7, warmup = 12, waves = 64;
constexpr std::array implementations{GpuImplementation::cuda_v2, GpuImplementation::cupqc_async};

struct Lane {
    Lane(Group group, GpuImplementation impl, unsigned batch)
        : gpu(impl, {batch}, false, group, true), ct(batch * spec(group).kem_ciphertext_bytes),
          ss(batch * mlkem_secret_bytes) {}

    GpuBackend gpu;
    Bytes ct;
    SecretBytes ss;
    GpuRequest token{};
    Clock::time_point submitted;
};

double quantile(const std::vector<double>& sorted, double quantile) {
    // Nearest rank over the empirical per-batch latency distribution.
    const auto index = static_cast<std::size_t>(std::ceil(quantile * sorted.size())) - 1;
    return sorted[index];
}

void measure(Group group, unsigned streams, unsigned batch, const std::string& affinity, std::ostream& out) {
    const auto& parameters = spec(group);
    const auto batch_key_bytes = batch * parameters.kem_public_bytes;
    Bytes keys;
    keys.reserve(streams * batch_key_bytes);
    for (unsigned item = 0; item < batch * streams; ++item) {
        const auto key = kem_keygen(group, Backend::liboqs);
        keys.insert(keys.end(), key.public_key.begin(), key.public_key.end());
    }
    using Lanes = std::vector<std::unique_ptr<Lane>>;
    std::array<Lanes, implementations.size()> systems;
    for (std::size_t route = 0; route < implementations.size(); ++route) {
        for (unsigned i = 0; i < streams; ++i) {
            systems[route].emplace_back(std::make_unique<Lane>(group, implementations[route], batch));
        }
    }
    std::uint64_t id = 0;
    const auto replay = [&](const Lanes& lanes, unsigned offset, std::vector<double>* latency) {
        for (unsigned i = 0; i < streams; ++i) {
            const auto j = (offset + i) % streams;
            auto& lane = *lanes[j];
            lane.submitted = Clock::now();
            lane.token = lane.gpu.submit_batch(++id, keys.data() + j * batch_key_bytes, batch_key_bytes,
                                               batch, GpuExecution::eager);
        }
        // Queue a whole wave before waiting. Rotate the host's observation
        // order across waves so a particular stream never gets priority.
        for (unsigned i = 0; i < streams; ++i) {
            auto& lane = *lanes[(offset + i) % streams];
            lane.gpu.wait_batch(lane.token, lane.ct.data(), lane.ct.size(), lane.ss.data(), lane.ss.size());
            OPENSSL_cleanse(lane.ss.data(), lane.ss.size());
            lane.gpu.drain_cleanup();
            if (latency) latency->push_back(std::chrono::duration<double, std::micro>(Clock::now() - lane.submitted).count());
        }
    };

    for (unsigned round = 0; round < rounds; ++round) {
        for (unsigned order = 0; order < systems.size(); ++order) {
            const unsigned route = (round + order) % systems.size();
            const auto& lanes = systems[route];
            for (unsigned wave = 0; wave < warmup; ++wave) replay(lanes, wave + round, nullptr);
            std::vector<double> latency;
            latency.reserve(streams * waves);
            const auto start = Clock::now();
            for (unsigned wave = 0; wave < waves; ++wave) replay(lanes, wave + round, &latency);
            const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
            std::sort(latency.begin(), latency.end());
            out << parameters.name << ',' << gpu_implementation_name(implementations[route]) << ',' << streams
                << ',' << batch << ',' << round + 1 << ',' << order + 1 << ',' << latency.size() << ','
                << latency.size() * batch / seconds << ',' << quantile(latency, .50) << ','
                << quantile(latency, .95) << ',' << quantile(latency, .99) << ','
                << lanes.front()->gpu.workspace_bytes_per_request() << ",\"" << affinity << "\"\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto group = hykem::Group::x25519_mlkem768;
        std::string cpus = "0,2,4,6", filename;
        for (int i = 1; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--help") {
                std::cout << "Usage: bench_gpu_colocation [--group GROUP] [--cpus 0,2,4,6] [--output CSV]\n";
                return 0;
            }
            if (++i == argc) throw std::invalid_argument("missing value for " + flag);
            if (flag == "--group") group = hykem::parse_group(argv[i]);
            else if (flag == "--cpus") cpus = argv[i];
            else if (flag == "--output") filename = argv[i];
            else throw std::invalid_argument("unknown option " + flag);
        }
        const auto mask = hykem::cpu_affinity();
        std::ostringstream actual;
        for (const auto cpu : mask) actual << (actual.tellp() ? "," : "") << cpu;
        if (mask.size() != 4 || actual.str() != cpus) throw std::invalid_argument("run under taskset -c " + cpus);
        if (!hykem::GpuBackend::cupqc_available()) throw std::runtime_error("cuPQC-PK build required");
        std::ofstream file;
        if (!filename.empty()) {
            file.open(filename);
            if (!file) throw std::runtime_error("open output " + filename);
        }
        auto& out = filename.empty() ? std::cout : file;
        out << "group,implementation,streams,batch,round,order,batches,requests_per_s,p50_us,p95_us,p99_us,"
               "workspace_bytes_per_request,cpu_affinity\n";
        for (const auto streams : {1u, 2u, 4u, 8u}) {
            for (const auto batch : {16u, 32u}) measure(group, streams, batch, cpus, out);
        }
        if (!out) throw std::runtime_error("write co-location results");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
