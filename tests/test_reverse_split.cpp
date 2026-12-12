#include "../src/cpu/mlkem_testing.hpp"
#include "hykem/reverse_split.hpp"
#include "hykem/scheduler.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>

namespace hykem::testing {

struct ReverseSplitAccess {
    static GpuRequest submit(ReverseSplitBackend& gpu, std::uint64_t id, const Bytes& peers, const SecretBytes& scalars) {
        return gpu.submit_impl(id, peers, scalars.data());
    }
    static bool clean(const ReverseSplitBackend& gpu, GpuRequest token) { return gpu.slot_is_clean(token); }
};

}  // namespace hykem::testing

namespace {
using namespace hykem;
constexpr auto group = Group::x25519_mlkem768;

void require(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

struct Fixture {
    std::vector<ClientState> clients;
    Bytes peers;
    SecretBytes scalars;
};

Fixture fixture(unsigned count, std::mt19937& random) {
    Fixture data{{}, Bytes(count * x25519_bytes), SecretBytes(count * x25519_bytes)};
    std::generate_n(data.scalars.data(), data.scalars.size(), [&] { return static_cast<unsigned char>(random()); });
    for (unsigned i = 0; i < count; ++i) {
        auto client = generate_client(group, Backend::openssl);
        std::copy(client.ecdhe.public_key.begin(), client.ecdhe.public_key.end(), data.peers.begin() + i * x25519_bytes);
        data.clients.push_back(std::move(client));
    }
    return data;
}

void verify(ReverseSplitBackend& gpu, GpuRequest token, Fixture& data) {
    X25519BatchOutput x(static_cast<unsigned>(data.clients.size()));
    gpu.wait(token, x);
    require(testing::ReverseSplitAccess::clean(gpu, token), "X25519 slot retained secret data");
    for (std::size_t i = 0; i < data.clients.size(); ++i) {
        auto& client = data.clients[i];
        const auto offset = i * x25519_bytes;
        Pkey private_key(EVP_PKEY_new_raw_private_key_ex(nullptr, "X25519", nullptr, data.scalars.data() + offset,
                                                       x25519_bytes), EVP_PKEY_free);
        Bytes public_key(x25519_bytes);
        auto size = public_key.size();
        require(private_key && EVP_PKEY_get_raw_public_key(private_key.get(), public_key.data(), &size) == 1 &&
                size == x25519_bytes, "OpenSSL X25519 import");
        require(x.accepted(i) && std::equal(public_key.begin(), public_key.end(), x.public_keys.begin() + offset),
                "X25519 public key drift");
        EcdheKey ecdhe{public_key, group, std::move(private_key)};
        auto reference = ecdhe_derive(group, ecdhe, client.ecdhe.public_key);
        require(std::memcmp(reference.data(), x.secrets.data() + offset, x25519_bytes) == 0, "X25519 secret drift");
        Bytes coins(mlkem_secret_bytes, static_cast<unsigned char>(i));
        auto kem = testing::kem_encaps_derandomized(group, Backend::liboqs, client.kem.public_key, coins);
        const auto independent = testing::kem_encaps_derandomized(group, Backend::openssl, client.kem.public_key, coins);
        require(kem.ciphertext == independent.ciphertext && kem.shared_secret == independent.shared_secret,
                "ML-KEM OpenSSL/liboqs drift");
        SecretBytes ec(x25519_bytes);
        std::memcpy(ec.data(), x.secrets.data() + offset, ec.size());
        auto combined = combine_shared_secret(group, ec, kem.shared_secret);
        auto server = encode_share(group, ShareRole::server, public_key, kem.ciphertext);
        auto peer = finish(group, Backend::openssl, std::move(client), server);
        require(combined == peer.shared_secret && derive_hybrid_key(combined) == peer.derived_key, "hybrid HKDF drift");
    }
}

void scheduler_round(ReverseSplitBackend& gpu, CpuWorkers& workers, unsigned requests, bool expect_gpu, bool tight_budget = false) {
    const CostModel table{"test", {{1, 1, 1, 5, 100, 5, 15000, 50}, {32, 1, 1, 5, 100, 5, 15000, 50},
                                   {64, 1, 1, 5, 100, 5, 15000, 50}}};
    SchedulerOptions options{SchedulingPolicy::sla_hybrid, 100000, 1, 32, 32, 1,
                             2, 128, 2, 20, 0.0};
    if (tight_budget) options.gpu_reserve_us = options.p99_sla_us;
    HybridScheduler scheduler(workers, nullptr, table, options, &gpu);
    std::vector<ClientState> clients;
    std::vector<std::optional<ScheduledResult>> completed(requests);
    for (std::size_t i = 0; i < completed.size(); ++i) {
        clients.push_back(generate_client(group, Backend::openssl));
        auto submitted = clients.back().share;
        scheduler.submit(group, std::move(submitted), SchedulerClock::now(), [&,i](ScheduledResult result) {
            completed[i] = std::move(result);
        });
    }
    scheduler.drain();
    for (std::size_t i = 0; i < completed.size(); ++i) {
        const auto& result = completed[i];
        require(result && result->status == CompletionStatus::success && result->result, "reverse scheduler response missing");
        require(result->token.has_value() == expect_gpu, "reverse scheduler chose the wrong test route");
        const auto client = finish(group, Backend::openssl, std::move(clients[i]), result->result->share);
        require(client.derived_key == result->result->derived_key, "reverse scheduler HKDF drift");
    }
}
}  // namespace

int main() {
    using namespace hykem;
    ReverseSplitBackend gpu({1, 4, 8, 16, 32, 64, 128});
    std::mt19937 random(203);
    auto first = fixture(3, random);
    auto second = fixture(17, random);
    const auto a = testing::ReverseSplitAccess::submit(gpu, 1, first.peers, first.scalars);
    const auto b = testing::ReverseSplitAccess::submit(gpu, 2, second.peers, second.scalars);
    require(a.slot != b.slot, "two flights acquired one slot");
    verify(gpu, b, second);
    verify(gpu, a, first);
    for (unsigned count : {1u, 4u, 8u, 16u, 32u, 64u, 65u, 128u}) {
        auto inputs = fixture(count, random);
        const auto token = testing::ReverseSplitAccess::submit(gpu, count + 2, inputs.peers, inputs.scalars);
        verify(gpu, token, inputs);
    }

    const auto client = generate_client(group, Backend::openssl);
    std::set<Bytes> public_keys;
    X25519BatchOutput output(1);
    for (unsigned i = 0; i < 100; ++i) {
        const auto token = gpu.submit(i, client.ecdhe.public_key);
        gpu.wait(token, output);
        require(output.accepted(0) && public_keys.insert(output.public_keys).second, "reused X25519 randomness");
    }
    const auto bad = gpu.submit(100, Bytes(x25519_bytes));
    try {
        gpu.wait(a, output);
        throw std::runtime_error("accepted a stale X25519 generation");
    } catch (const std::invalid_argument&) {}
    gpu.wait(bad, output);
    require(!output.accepted(0), "accepted low-order input");
    require(testing::ReverseSplitAccess::clean(gpu, bad), "low-order request retained secrets");

    ReverseSplitBackend spread({1, 4, 8, 16, 32, 64, 128}, ReverseLayout::spread);
    for (unsigned count : {1u, 3u, 16u, 17u, 64u, 65u, 128u}) {
        auto inputs = fixture(count, random);
        const auto token = testing::ReverseSplitAccess::submit(spread, count, inputs.peers, inputs.scalars);
        verify(spread, token, inputs);
    }

    auto cpus = cpu_affinity();
    cpus.resize(std::min<std::size_t>(4, cpus.size()));
    CpuWorkers workers(cpus, 2);
    scheduler_round(gpu, workers, 39, true);
    scheduler_round(gpu, workers, 31, false);
    scheduler_round(gpu, workers, 39, false, true);
}
