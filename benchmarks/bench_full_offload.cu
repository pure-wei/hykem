// Group A closed-batch comparison. All routes produce a complete server response.
#include "../src/cpu/mlkem_testing.hpp"
#include "../src/gpu/full_offload.hpp"
#include "../src/gpu/gpu_batch_testing.hpp"
#include "hykem/cpu_workers.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"
#include "hykem/timer.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hykem::testing {

struct FullOffloadBatchAccess {
    static std::uint64_t submit(FullOffloadBackend& gpu, const Bytes& shares, unsigned count,
                                const unsigned char* coins, const unsigned char* scalars) {
        return gpu.submit_impl(shares.data(), shares.size(), count, coins, scalars);
    }
};

}  // namespace hykem::testing

namespace {

using namespace hykem;
constexpr auto group = Group::x25519_mlkem768;
constexpr auto client_bytes = mlkem768_ek_bytes + x25519_bytes;

enum class Route { cpu, split, full };
constexpr std::array routes{Route::cpu, Route::split, Route::full};

const char* route_name(Route route) {
    switch (route) {
        case Route::cpu: return "cpu_avx2_mt";
        case Route::split: return "gpu_overlap_graph";
        case Route::full: return "gpu_full_graph";
    }
    throw std::logic_error("unknown benchmark route");
}

struct Options {
    std::string output;
    std::string cpus = "0,2,4,6";
    std::vector<unsigned> batches{1, 4, 8, 16, 32, 64, 128, 256};
    unsigned rounds = 7;
    unsigned per_round = 64;
    unsigned warmup = 12;
    bool verify = false;
    bool cpus_explicit = false;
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
        else if (flag == "--cpus") { result.cpus = value; result.cpus_explicit = true; }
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

std::vector<int> select_cpus(const Options& opts) {
    if (!opts.verify || opts.cpus_explicit) return cpu_list(opts.cpus);
    auto allowed = cpu_affinity();
    allowed.resize(std::min<std::size_t>(allowed.size(), 4));
    return allowed;
}

unsigned worker_chunk() {
    std::ifstream config(HYKEM_V3_WORKERS);
    std::string line;
    while (std::getline(config, line)) {
        std::istringstream row(line.substr(0, line.find('#')));
        std::string key, extra;
        unsigned chunk;
        if (!(row >> key)) continue;
        if (key == "cpu_work_chunk" && row >> chunk && chunk <= 128 && !(row >> extra)) return chunk;
        break;
    }
    throw std::runtime_error("invalid benchmark worker configuration");
}

std::vector<Bytes> make_shares(std::size_t count) {
    std::vector<Bytes> shares;
    shares.reserve(count);
    for (std::size_t i = 0; i < count; ++i) shares.push_back(generate_client(group, Backend::liboqs).share);
    return shares;
}

void check_share(const Bytes& share) {
    if (share.size() != client_bytes) throw std::invalid_argument("incorrect RFC 10024 client share length");
}

SecretBytes copy_secret(const unsigned char* source, std::size_t size) {
    SecretBytes secret(size);
    std::memcpy(secret.data(), source, size);
    return secret;
}

ServerResult finalize(const Bytes& server_public, const SecretBytes& ecdhe, const SecretBytes& kem,
                      const Bytes& ciphertext) {
    auto combined = combine_shared_secret(group, ecdhe, kem);
    auto derived = derive_hybrid_key(combined);
    auto share = encode_share(group, ShareRole::server, server_public, ciphertext);
    return {std::move(share), std::move(combined), std::move(derived)};
}

// Deterministic input is confined to --verify. The timed OpenSSL path uses keygen.
EcdheKey import_x25519(const unsigned char* scalar) {
    Pkey key(EVP_PKEY_new_raw_private_key_ex(nullptr, "X25519", nullptr, scalar, x25519_bytes), EVP_PKEY_free);
    Bytes public_key(x25519_bytes);
    auto bytes = public_key.size();
    if (!key || EVP_PKEY_get_raw_public_key(key.get(), public_key.data(), &bytes) != 1 || bytes != x25519_bytes) {
        throw std::runtime_error("import deterministic X25519 key");
    }
    return {std::move(public_key), group, std::move(key)};
}

struct VerificationSeeds {
    SecretBytes coins;
    SecretBytes scalars;
};

struct EcdheResult {
    Bytes public_key;
    SecretBytes secret;
};

class BatchRunner {
public:
    BatchRunner(const std::vector<int>& cpus, const std::vector<unsigned>& buckets)
        : workers_(cpus, worker_chunk()), split_(GpuImplementation::cuda_v2, buckets, false, group),
          full_(buckets) {}

    double run(Route route, const Bytes* shares, unsigned count,
               std::vector<ServerResult>* captured = nullptr, const VerificationSeeds* seeds = nullptr) {
        if (captured != nullptr) captured->resize(count);
        switch (route) {
            case Route::cpu:
                workers_.run(count, [&](std::size_t i) {
                    auto result = seeds == nullptr ? respond(group, Backend::liboqs, shares[i])
                                                   : deterministic_cpu(shares[i], *seeds, i);
                    if (captured != nullptr) (*captured)[i] = std::move(result);
                });
                return 0;
            case Route::split: {
                const double tx = split_batch(shares, count, captured, seeds);
                split_.drain_cleanup();
                return tx;
            }
            case Route::full:
                full_batch(shares, count, captured, seeds);
                full_.drain();
                return 0;
        }
        throw std::logic_error("unknown benchmark route");
    }

private:
    static ServerResult deterministic_cpu(const Bytes& share, const VerificationSeeds& seeds, std::size_t i) {
        const auto client = decode_share(group, ShareRole::client, share);
        const auto key = import_x25519(seeds.scalars.data() + i * x25519_bytes);
        auto ec = ecdhe_derive(group, key, client.ecdhe);
        auto kem = testing::kem_encaps_derandomized(group, Backend::liboqs, client.kem,
                                                    seeds.coins.data() + i * mlkem_secret_bytes,
                                                    mlkem_secret_bytes);
        return finalize(key.public_key, ec, kem.shared_secret, kem.ciphertext);
    }

    double split_batch(const Bytes* shares, unsigned count, std::vector<ServerResult>* captured,
                       const VerificationSeeds* seeds) {
        Bytes keys(count * mlkem768_ek_bytes), ciphertexts(count * mlkem768_ct_bytes);
        SecretBytes kem_secrets(count * mlkem_secret_bytes);
        std::vector<Bytes> peers(count);
        std::vector<EcdheResult> ecdhe(count);
        for (unsigned i = 0; i < count; ++i) {
            const auto& share = shares[i];
            check_share(share);
            std::copy_n(share.data(), mlkem768_ek_bytes, keys.data() + i * mlkem768_ek_bytes);
            peers[i].assign(share.begin() + mlkem768_ek_bytes, share.end());
        }

        const auto id = ++split_id_;
        const auto request = seeds == nullptr
            ? split_.submit_batch(id, keys.data(), keys.size(), count, GpuExecution::graph)
            : testing::GpuBatchAccess::submit(split_, id, keys.data(), keys.size(), count, GpuExecution::graph,
                                              seeds->coins.data());
        const Timer x_timer;
        std::exception_ptr rejection;
        try {
            workers_.run(count, [&](std::size_t i) {
                auto key = seeds == nullptr ? ecdhe_keygen(group)
                                           : import_x25519(seeds->scalars.data() + i * x25519_bytes);
                auto secret = ecdhe_derive(group, key, peers[i]);
                ecdhe[i] = {std::move(key.public_key), std::move(secret)};
            });
        } catch (...) {
            rejection = std::current_exception();
        }
        const double tx = x_timer.elapsed_ns() / 1000.0;
        split_.wait_batch(request, ciphertexts.data(), ciphertexts.size(), kem_secrets.data(), kem_secrets.size());
        if (rejection) {
            split_.drain_cleanup();
            std::rethrow_exception(rejection);
        }
        for (unsigned i = 0; i < count; ++i) {
            const auto* ct = ciphertexts.data() + i * mlkem768_ct_bytes;
            auto kem = copy_secret(kem_secrets.data() + i * mlkem_secret_bytes, mlkem_secret_bytes);
            auto result = finalize(ecdhe[i].public_key, ecdhe[i].secret, kem, Bytes(ct, ct + mlkem768_ct_bytes));
            if (captured != nullptr) (*captured)[i] = std::move(result);
        }
        return tx;
    }

    void full_batch(const Bytes* shares, unsigned count, std::vector<ServerResult>* captured,
                    const VerificationSeeds* seeds) {
        Bytes packed(count * client_bytes);
        for (unsigned i = 0; i < count; ++i) {
            check_share(shares[i]);
            std::copy(shares[i].begin(), shares[i].end(), packed.data() + i * client_bytes);
        }
        const auto token = seeds == nullptr
            ? full_.submit(packed.data(), packed.size(), count)
            : testing::FullOffloadBatchAccess::submit(full_, packed, count, seeds->coins.data(), seeds->scalars.data());
        FullBatchTotals result;
        full_.wait(token, result);
        if (result.count != count) throw std::runtime_error("full offload output size mismatch");
        for (unsigned i = 0; i < count; ++i) {
            if (result.ecdhe_ok[i] != 1) throw std::invalid_argument("all-zero X25519 shared secret");
            const auto* ct = result.ciphertext.data() + i * mlkem768_ct_bytes;
            const auto* pub = result.server_public.data() + i * x25519_bytes;
            auto kem = copy_secret(result.kem_secret.data() + i * mlkem_secret_bytes, mlkem_secret_bytes);
            auto ec = copy_secret(result.ecdhe_secret.data() + i * x25519_bytes, x25519_bytes);
            auto response = finalize(Bytes(pub, pub + x25519_bytes), ec, kem, Bytes(ct, ct + mlkem768_ct_bytes));
            if (captured != nullptr) (*captured)[i] = std::move(response);
        }
    }

    CpuWorkers workers_;
    GpuBackend split_;
    FullOffloadBackend full_;
    std::uint64_t split_id_ = 0;
};

void verify(BatchRunner& runner, const std::vector<unsigned>& buckets) {
    std::mt19937 random(203);
    const auto byte = [&] { return static_cast<unsigned char>(random()); };
    auto batches = buckets;
    for (unsigned tail : {3u, 17u, 65u}) {
        if (tail < buckets.back() && std::find(buckets.begin(), buckets.end(), tail) == buckets.end()) {
            batches.push_back(tail);
        }
    }
    unsigned total = 0;
    for (unsigned batch : batches) {
        std::vector<ClientState> clients;
        std::vector<Bytes> shares;
        VerificationSeeds seeds{SecretBytes(batch * mlkem_secret_bytes), SecretBytes(batch * x25519_bytes)};
        std::generate_n(seeds.coins.data(), seeds.coins.size(), byte);
        std::generate_n(seeds.scalars.data(), seeds.scalars.size(), byte);
        for (unsigned i = 0; i < batch; ++i) {
            Bytes client_seed(64);
            std::array<unsigned char, x25519_bytes> scalar{};
            std::generate(client_seed.begin(), client_seed.end(), byte);
            std::generate(scalar.begin(), scalar.end(), byte);
            auto key = import_x25519(scalar.data());
            auto kem = testing::kem_keygen_derandomized(group, Backend::liboqs, client_seed);
            auto share = encode_share(group, ShareRole::client, key.public_key, kem.public_key);
            shares.push_back(share);
            clients.push_back({std::move(share), std::move(key), std::move(kem)});
        }

        std::vector<ServerResult> cpu;
        runner.run(Route::cpu, shares.data(), batch, &cpu, &seeds);
        for (auto route : {Route::split, Route::full}) {
            std::vector<ServerResult> actual;
            runner.run(route, shares.data(), batch, &actual, &seeds);
            for (unsigned i = 0; i < batch; ++i) {
                const auto reference = decode_share(group, ShareRole::server, cpu[i].share);
                const auto candidate = decode_share(group, ShareRole::server, actual[i].share);
                if (candidate.kem != reference.kem || candidate.ecdhe != reference.ecdhe ||
                    !(actual[i].shared_secret == cpu[i].shared_secret) ||
                    !(actual[i].derived_key == cpu[i].derived_key)) {
                    throw std::runtime_error(std::string(route_name(route)) +
                                             " differs from CPU at B=" + std::to_string(batch) +
                                             ", item " + std::to_string(i));
                }
            }
        }
        for (unsigned i = 0; i < batch; ++i) {
            const auto client = finish(group, Backend::liboqs, std::move(clients[i]), cpu[i].share);
            if (!(client.shared_secret == cpu[i].shared_secret) || !(client.derived_key == cpu[i].derived_key)) {
                throw std::runtime_error("deterministic server outputs differ from client decapsulation");
            }
        }
        total += batch;
    }

    const auto valid = make_shares(1).front();
    auto invalid_kem = valid;
    invalid_kem[0] = 0x01;  // First 12-bit coefficient = 3329.
    invalid_kem[1] = (invalid_kem[1] & 0xf0) | 0x0d;
    auto low_order = valid;
    std::fill(low_order.begin() + mlkem768_ek_bytes, low_order.end(), 0);
    for (const auto route : routes) {
        for (const auto* invalid : {&invalid_kem, &low_order}) {
            try {
                runner.run(route, invalid, 1);
            } catch (const std::exception&) {
                // A valid flight afterward checks that failure released the slot.
                runner.run(route, &valid, 1);
                continue;
            }
            throw std::runtime_error(std::string(route_name(route)) + " accepted an invalid client share");
        }
    }
    std::cout << "CPU, Split, Full: ciphertext, server public key and HKDF match for " << total
              << " requests in " << batches.size() << " batches; invalid shares rejected\n";
}

void measure(const Options& opts, BatchRunner& runner, std::ostream& out) {
    out << "group,path,implementation,batch,cpu_affinity,round,order,batches,round_wall_us,wall_mean_us,"
           "p50_us,p95_us,p99_us,requests_per_s,split_x_wall_us\n";
    for (const auto batch : opts.batches) {
        const auto warm = make_shares(static_cast<std::size_t>(batch) * opts.warmup);
        for (const auto route : routes) {
            for (unsigned i = 0; i < opts.warmup; ++i) {
                runner.run(route, warm.data() + i * batch, batch);
            }
        }
        auto order = routes;
        for (unsigned round = 1; round <= opts.rounds; ++round) {
            const auto shares = make_shares(static_cast<std::size_t>(batch) * opts.per_round);
            unsigned position = 0;
            for (const auto route : order) {
                std::vector<double> wall(opts.per_round), split_x(opts.per_round);
                const Timer round_timer;
                for (unsigned i = 0; i < opts.per_round; ++i) {
                    const Timer timer;
                    split_x[i] = runner.run(route, shares.data() + i * batch, batch);
                    wall[i] = timer.elapsed_ns() / 1000.0;
                }
                const double elapsed = round_timer.elapsed_ns() / 1000.0;
                out << "X25519MLKEM768," << route_name(route) << ','
                    << (route == Route::cpu ? "liboqs_avx2" : "cuda_v2") << ',' << batch << ','
                    << '"' << opts.cpus << '"' << ',' << round << ',' << ++position << ',' << opts.per_round << ','
                    << elapsed << ',' << mean(wall) << ',' << percentile(wall, 0.50) << ','
                    << percentile(wall, 0.95) << ',' << percentile(wall, 0.99) << ','
                    << batch * opts.per_round * 1e6 / elapsed << ',' << mean(split_x) << '\n';
            }
            std::rotate(order.begin(), order.begin() + 1, order.end());
        }
        out.flush();
        if (!out) throw std::runtime_error("cannot write benchmark CSV");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto opts = options(argc, argv);
        BatchRunner runner(select_cpus(opts), opts.batches);
        if (opts.verify) {
            verify(runner, opts.batches);
            return 0;
        }
        if (opts.output.empty()) {
            measure(opts, runner, std::cout);
        } else {
            std::ofstream output(opts.output);
            if (!output) throw std::runtime_error("cannot open output CSV");
            measure(opts, runner, output);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bench_full_offload: " << error.what() << '\n';
        return 1;
    }
}
