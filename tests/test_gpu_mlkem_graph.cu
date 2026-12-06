#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"
#include "../src/cpu/mlkem_testing.hpp"
#include "../src/gpu/gpu_batch_testing.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

namespace {

using namespace hykem;
static_assert(uses_compact_transport(GpuImplementation::cupqc_async));
constexpr auto group_a = Group::x25519_mlkem768;
constexpr std::size_t ss_bytes = 32;
constexpr unsigned char poison = 0xA5;
constexpr std::size_t guard = 32;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Operation>
void rejects(Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid batch or stale token was accepted");
}

struct Output {
    Output(std::size_t count, std::size_t ct_bytes)
        : ct(count * ct_bytes + 2 * guard, poison), ss(count * ss_bytes + 2 * guard) {
        std::fill_n(ss.data(), ss.size(), poison);
    }

    void read(GpuBackend& backend, GpuRequest request, bool verify_clean = true) {
        const auto times = backend.wait_batch(request, ct.data() + guard, ct.size() - 2 * guard,
                                              ss.data() + guard, ss.size() - 2 * guard);
        if (verify_clean) require(backend.slot_is_clean(request), "slot did not cleanse both host and device");
        const auto check = [](const unsigned char* p, std::size_t n) {
            return std::all_of(p, p + guard, [](auto b) { return b == poison; }) &&
                   std::all_of(p + n - guard, p + n, [](auto b) { return b == poison; });
        };
        require(check(ct.data(), ct.size()) && check(ss.data(), ss.size()), "caller output guard overwritten");
        stages = times.stages_us;
    }

    Bytes ct;
    SecretBytes ss;
    std::array<double, cuda_stage_names.size()> stages{};
};

void check_backend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
                   Group group = group_a) {
    const auto ek_bytes = spec(group).kem_public_bytes;
    const auto ct_bytes = spec(group).kem_ciphertext_bytes;
    const bool measure = group != group_a && implementation == GpuImplementation::cuda_v2;
    GpuBackend gpu(implementation, buckets, measure, group);
    require(gpu.group() == group, "GPU batch bound to the wrong group");
    if (implementation == GpuImplementation::cuda_v2) {
        const auto budget = group == Group::p384_mlkem1024 ? 10752 : 6656;
        require(gpu.workspace_bytes_per_request() <= static_cast<std::size_t>(budget),
                "native ML-KEM workspace exceeds the compact allocation budget");
    }
    std::vector<KemKey> keys;
    Bytes packed;
    for (unsigned i = 0; i < buckets.back(); ++i) {
        keys.push_back(kem_keygen(group, Backend::liboqs));
        packed.insert(packed.end(), keys.back().public_key.begin(), keys.back().public_key.end());
    }

    std::uint64_t id = 0;
    auto sizes = buckets;
    sizes.insert(sizes.end(), {3, 17, 65});
    std::size_t comparisons = 0;
    for (const auto mode : {GpuExecution::eager, GpuExecution::graph}) {
        for (const auto n : sizes) {
            SecretBytes coins(n * ss_bytes);
            make_encapsulation_coins(coins.data(), coins.size());
            const auto token = testing::GpuBatchAccess::submit(
                gpu, ++id, packed.data(), n * ek_bytes, n, mode, coins.data());
            Output output(n, ct_bytes);
            output.read(gpu, token);
            if (measure) {
                require(std::all_of(output.stages.begin(), output.stages.begin() + gpu_stage_count(implementation),
                                    [](double us) { return us > 0; }), "missing ML-KEM phase timing");
            }
            for (unsigned i = 0; i < n; ++i) {
                const auto* random = coins.data() + i * ss_bytes;
                const auto a = testing::kem_encaps_derandomized(
                    group, Backend::openssl, keys[i].public_key, random, ss_bytes);
                const auto b = testing::kem_encaps_derandomized(
                    group, Backend::liboqs, keys[i].public_key, random, ss_bytes);
                require(a.ciphertext == b.ciphertext && a.shared_secret == b.shared_secret,
                        "OpenSSL and liboqs differ");
                require(std::equal(a.ciphertext.begin(), a.ciphertext.end(), output.ct.data() + guard + i * ct_bytes) &&
                        std::equal(a.shared_secret.data(), a.shared_secret.data() + ss_bytes,
                                   output.ss.data() + guard + i * ss_bytes), "GPU output differs from both references");
                ++comparisons;
            }
        }
    }

    // Start both slots with the same batch ID and consume them out of order.
    auto first = gpu.submit_batch(++id, packed.data(), ek_bytes, 1, GpuExecution::graph);
    const auto second = gpu.submit_batch(id, packed.data(), ek_bytes, 1, GpuExecution::graph);
    require(first.slot != second.slot, "both requests used the same slot");
    Output one(1, ct_bytes), two(1, ct_bytes);
    two.read(gpu, second);
    rejects([&] { gpu.wait_batch(first, one.ct.data(), ct_bytes - 1, one.ss.data(), ss_bytes); });
    one.read(gpu, first);

    if (uses_compact_transport(implementation)) {
        std::array<GpuRequest, 2> latest{first, second};
        for (unsigned i = 0; i < 20; ++i) {
            const auto next = gpu.submit_batch(id, packed.data(), ek_bytes, 1, GpuExecution::graph);
            const auto stale = latest[next.slot];
            require(next.generation == stale.generation + 1, "fast reuse skipped a generation");
            rejects([&] { gpu.wait_batch(stale, one.ct.data(), ct_bytes, one.ss.data(), ss_bytes); });
            one.read(gpu, next, false);
            latest[next.slot] = next;
        }
        require(gpu.slot_is_clean(latest[0]) && gpu.slot_is_clean(latest[1]),
                "immediate reuse left data in the two-slot pool");
        first = latest[0];
    }

    std::set<Bytes> ciphertexts;
    for (unsigned replay = 0; replay < 100; ++replay) {
        const auto next = gpu.submit_batch(id, packed.data(), ek_bytes, 1, GpuExecution::graph);
        require(first.slot == next.slot && first.generation + 1 == next.generation, "unexpected slot generation");
        rejects([&] { gpu.wait_batch(first, one.ct.data(), ct_bytes, one.ss.data(), ss_bytes); });
        one.read(gpu, next);
        Bytes ct(one.ct.begin() + guard, one.ct.end() - guard);
        require(ciphertexts.insert(ct).second, "Graph replay repeated a ciphertext");
        const auto decapsulated = kem_decaps(group, Backend::liboqs, keys.front(), ct);
        require(std::equal(decapsulated.data(), decapsulated.data() + ss_bytes, one.ss.data() + guard),
                "fresh Graph replay secret failed decapsulation");
        first = next;
    }

    auto bad = packed;
    bad[ek_bytes] = 0x01;
    bad[ek_bytes + 1] = static_cast<unsigned char>((bad[ek_bytes + 1] & 0xF0) | 0x0D); // 3329
    for (const auto mode : {GpuExecution::eager, GpuExecution::graph}) {
        rejects([&] { gpu.submit_batch(++id, bad.data(), 2 * ek_bytes, 2, mode); });
        rejects([&] { gpu.submit_batch(++id, packed.data(), ek_bytes - 1, 1, mode); });
        rejects([&] { gpu.submit_batch(++id, packed.data(), 0, 0, mode); });
    }
    for (const std::size_t offset : {0u, 21u, 24u, 1149u}) {
        auto malformed = packed;
        malformed[ek_bytes + offset + 1] =
            static_cast<unsigned char>((malformed[ek_bytes + offset + 1] & 0x0F) | 0x10);
        malformed[ek_bytes + offset + 2] = 0xD0; // second coefficient = 3329
        rejects([&] { gpu.submit_batch(++id, malformed.data(), 2 * ek_bytes, 2, GpuExecution::graph); });
    }
    if (group != group_a) {
        // Exercise both 12-bit values in every packed coefficient pair, including
        // the final polynomial, the rho boundary, and the second record's stride.
        constexpr std::size_t rho_bytes = 32;
        Bytes malformed(packed.begin(), packed.begin() + 2 * ek_bytes);
        for (std::size_t offset = ek_bytes; offset < 2 * ek_bytes - rho_bytes; offset += 3) {
            for (bool second : {false, true}) {
                if (second) {
                    malformed[offset + 1] = (packed[offset + 1] & 0x0F) | 0x10;
                    malformed[offset + 2] = 0xD0;
                } else {
                    malformed[offset] = 0x01;
                    malformed[offset + 1] = (packed[offset + 1] & 0xF0) | 0x0D;
                }
                rejects([&] { gpu.submit_batch(++id, malformed.data(), malformed.size(), 2, GpuExecution::graph); });
                std::copy_n(packed.data() + offset, 3, malformed.data() + offset);
            }
        }
    }
    require(gpu.slot_is_clean(first), "rejected input modified a slot");
    std::cout << gpu_implementation_name(implementation) << ' ' << spec(group).name
              << ": " << comparisons << " byte-exact cases, poison and cleanup verified, "
                 "100 unique Graph replays, stale tokens and non-canonical keys rejected\n";
}

}  // namespace

int main() {
    try {
        const std::vector<unsigned> buckets{1, 4, 8, 16, 32, 64, 128};
        check_backend(hykem::GpuImplementation::cuda_baseline, buckets);
        for (auto implementation : {hykem::GpuImplementation::cuda_v2_transport,
                                    hykem::GpuImplementation::cuda_v2_validate,
                                    hykem::GpuImplementation::cuda_v2_hash, hykem::GpuImplementation::cuda_v2_sampling,
                                    hykem::GpuImplementation::cuda_v2_ntt,
                                    hykem::GpuImplementation::cuda_v2_soa,
                                    hykem::GpuImplementation::cuda_v2_aosoa,
                                    hykem::GpuImplementation::cuda_v2}) {
            check_backend(implementation, buckets);
        }
        for (auto group : {hykem::Group::p256_mlkem768, hykem::Group::p384_mlkem1024}) {
            check_backend(hykem::GpuImplementation::cuda_v2, buckets, group);
        }
        rejects([&] { hykem::GpuBackend gpu(hykem::GpuImplementation::cuda_baseline, buckets, false,
                                           hykem::Group::p384_mlkem1024); });
        if (hykem::GpuBackend::cupqc_available()) {
            check_backend(hykem::GpuImplementation::cupqc_async, buckets);
            check_backend(hykem::GpuImplementation::cupqc_async, buckets, hykem::Group::p256_mlkem768);
            check_backend(hykem::GpuImplementation::cupqc_async, buckets, hykem::Group::p384_mlkem1024);
        } else {
            std::cout << "cupqc_async unavailable in this build\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
