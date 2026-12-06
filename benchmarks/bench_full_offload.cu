// Three-way closed-batch comparison for Group A on one host:
//   cpu_avx2_mt      liboqs + OpenSSL on four pinned workers
//   gpu_overlap_graph split offload: ML-KEM on the GPU, X25519 on the CPU
//   gpu_full_graph    both branches inside one CUDA Graph
//
// The split route uses the production GpuBackend; the full route uses the
// separate FullOffloadBackend so the production engine stays untouched.

#include "../src/gpu/full_offload.hpp"
#include "hykem/cpu_workers.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"
#include "hykem/timer.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace hykem;

struct Options {
    std::string output;
    std::string cpus = "0,2,4,6";
    std::vector<unsigned> batches{1, 4, 8, 16, 32, 64, 128, 256};
    unsigned rounds = 7;
    unsigned per_round = 64;
    unsigned warmup = 12;
    bool verify = false;
};

std::vector<int> cpu_list(const std::string& text) {
    std::vector<int> cpus;
    std::stringstream stream(text);
    std::string field;
    while (std::getline(stream, field, ',')) cpus.push_back(std::stoi(field));
    if (cpus.size() != 4) throw std::invalid_argument("--cpus requires four CPUs");
    return cpus;
}

std::vector<unsigned> batch_list(const std::string& text) {
    std::vector<unsigned> buckets;
    std::stringstream stream(text);
    std::string field;
    while (stream >> field) buckets.push_back(std::stoul(field));
    if (buckets.empty()) throw std::invalid_argument("--batches requires at least one value");
    return buckets;
}

Options options(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--verify") { result.verify = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + flag);
        const std::string value = argv[i];
        if (flag == "--output") result.output = value;
        else if (flag == "--cpus") result.cpus = value;
        else if (flag == "--batches") result.batches = batch_list(value);
        else if (flag == "--rounds") result.rounds = std::stoul(value);
        else if (flag == "--per-round") result.per_round = std::stoul(value);
        else if (flag == "--warmup") result.warmup = std::stoul(value);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (result.rounds == 0 || result.per_round == 0) throw std::invalid_argument("rounds must be positive");
    return result;
}

double percentile(std::vector<double> values, double fraction) {
    if (values.empty()) return 0;
    std::sort(values.begin(), values.end());
    const auto index = std::min(values.size() - 1, static_cast<std::size_t>(fraction * values.size()));
    return values[index];
}

double mean(const std::vector<double>& values) {
    if (values.empty()) return 0;
    double total = 0;
    for (auto value : values) total += value;
    return total / static_cast<double>(values.size());
}

using Clients = std::vector<ClientState>;

Clients make_clients(Group group, unsigned count) {
    Clients clients;
    clients.reserve(count);
    for (unsigned i = 0; i < count; ++i) clients.push_back(generate_client(group, Backend::liboqs));
    return clients;
}

Bytes pack_client_shares(const Clients& clients) {
    Bytes packed;
    for (const auto& client : clients) packed.insert(packed.end(), client.share.begin(), client.share.end());
    return packed;
}

// RFC 10024 Group A server share is ML-KEM ciphertext then the X25519 public key.
Bytes server_share_for(const FullBatchTotals& totals, unsigned index) {
    Bytes share(mlkem768_ct_bytes + 32);
    std::memcpy(share.data(), totals.ciphertext.data() + index * mlkem768_ct_bytes, mlkem768_ct_bytes);
    std::memcpy(share.data() + mlkem768_ct_bytes, totals.server_public.data() + index * 32, 32);
    return share;
}

void verify_full(Group group, const Options& opts) {
    const unsigned count = 8;
    auto clients = make_clients(group, count);
    const auto packed = pack_client_shares(clients);
    FullOffloadBackend full({1, 4, 8});
    FullBatchTotals totals;
    const auto token = full.submit(packed.data(), packed.size(), count);
    full.wait(token, totals);
    if (totals.count != count) throw std::runtime_error("full batch count mismatch");
    for (unsigned i = 0; i < count; ++i) {
        if (totals.ecdhe_ok[i] != 1) throw std::runtime_error("full batch rejected a valid peer");
        const auto share = server_share_for(totals, i);
        auto client = std::move(clients[i]);
        const auto result = finish(group, Backend::liboqs, std::move(client), share);
        SecretBytes combined(64);
        std::memcpy(combined.data(), totals.kem_secret.data() + i * 32, 32);
        std::memcpy(combined.data() + 32, totals.ecdhe_secret.data() + i * 32, 32);
        if (!(derive_hybrid_key(combined) == result.derived_key)) {
            throw std::runtime_error("full offload derived key does not match the client view");
        }
    }
    std::cout << "full offload verified: " << count
              << " client handshakes agree with the GPU-produced ciphertext, X25519 public key and secrets\n";
    (void)opts;
}

struct Sample {
    double wall_us;
};

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto opts = options(argc, argv);
        const auto cpus = cpu_list(opts.cpus);
        const auto group = Group::x25519_mlkem768;
        const auto max_batch = *std::max_element(opts.batches.begin(), opts.batches.end());

        if (opts.verify) verify_full(group, opts);

        CpuWorkers workers(cpus);
        GpuBackend split(GpuImplementation::cuda_v2, opts.batches, false, group);
        FullOffloadBackend full(opts.batches);

        std::ofstream file;
        if (!opts.output.empty()) {
            file.open(opts.output);
            if (!file) throw std::runtime_error("cannot open output CSV");
        }
        auto& out = opts.output.empty() ? std::cout : file;
        out << "group,path,implementation,batch,cpu_affinity,round,order,batches,round_wall_us,wall_mean_us,"
               "p50_us,p95_us,p99_us,requests_per_s\n";

        for (const auto batch : opts.batches) {
            auto clients = make_clients(group, batch);
            const auto packed = pack_client_shares(clients);
            // Split route needs the ML-KEM encapsulation keys only.
            Bytes keys;
            keys.reserve(batch * mlkem768_ek_bytes);
            for (const auto& client : clients) {
                keys.insert(keys.end(), client.share.begin(), client.share.begin() + mlkem768_ek_bytes);
            }
            for (const std::string route : {std::string("cpu_avx2_mt"), std::string("gpu_overlap_graph"),
                                            std::string("gpu_full_graph")}) {
                const auto warm = [&] {
                    if (route == "cpu_avx2_mt") {
                        for (const auto& client : clients) (void)respond(group, Backend::liboqs, client.share);
                    } else if (route == "gpu_overlap_graph") {
                        const auto token = split.submit_batch(1, keys.data(), keys.size(), batch, GpuExecution::graph);
                        Bytes ct(batch * mlkem768_ct_bytes);
                        SecretBytes ss(batch * mlkem768_secret_bytes);
                        split.wait_batch(token, ct.data(), ct.size(), ss.data(), ss.size());
                    } else {
                        const auto token = full.submit(packed.data(), packed.size(), batch);
                        FullBatchTotals totals;
                        full.wait(token, totals);
                    }
                };
                for (unsigned i = 0; i < opts.warmup; ++i) warm();

                for (unsigned round = 1; round <= opts.rounds; ++round) {
                    std::vector<Sample> samples;
                    samples.reserve(opts.per_round);
                    const Timer round_timer;
                    for (unsigned repetition = 0; repetition < opts.per_round; ++repetition) {
                        const Timer batch_timer;
                        if (route == "cpu_avx2_mt") {
                            workers.run(batch, [&](std::size_t i) {
                                (void)respond(group, Backend::liboqs, clients[i].share);
                            });
                        } else if (route == "gpu_overlap_graph") {
                            const auto token = split.submit_batch(round * 1000 + repetition, keys.data(), keys.size(),
                                                                  batch, GpuExecution::graph);
                            Bytes ct(batch * mlkem768_ct_bytes);
                            SecretBytes ss(batch * mlkem768_secret_bytes);
                            split.wait_batch(token, ct.data(), ct.size(), ss.data(), ss.size());
                        } else {
                            const auto token = full.submit(packed.data(), packed.size(), batch);
                            FullBatchTotals totals;
                            full.wait(token, totals);
                        }
                        samples.push_back({batch_timer.elapsed_ns() / 1000.0});
                    }
                    const auto round_wall = round_timer.elapsed_ns() / 1000.0;
                    std::vector<double> walls;
                    walls.reserve(samples.size());
                    for (const auto& sample : samples) walls.push_back(sample.wall_us);
                    out << "X25519MLKEM768," << route << ','
                        << (route == "cpu_avx2_mt" ? "liboqs_avx2" : "cuda_v2") << ',' << batch << ','
                        << '"' << opts.cpus << '"' << ',' << round << ',' << round << ',' << opts.per_round << ','
                        << round_wall << ',' << mean(walls) << ',' << percentile(walls, 0.50) << ','
                        << percentile(walls, 0.95) << ',' << percentile(walls, 0.99) << ','
                        << (batch * opts.per_round * 1e6 / round_wall) << '\n';
                }
                out.flush();
            }
        }
        split.drain_cleanup();
        full.drain();
        if (!opts.output.empty()) std::cout << "wrote " << opts.output << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bench_full_offload: " << error.what() << '\n';
        return 1;
    }
}
