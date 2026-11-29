#include "hykem/gpu_backend.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#ifdef HYKEM_HAVE_CUPQC
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using hykem::GpuBackend;
using hykem::HostMemory;

void verify(HostMemory memory) {
    GpuBackend backend(1665, memory);
    const std::vector<unsigned char> first(1665, 0x3a);
    const std::vector<unsigned char> second(1216, 0xaf);
    std::vector<unsigned char> output(first.size());
    const auto request1 = backend.submit(1, first.data(), first.size());
    const auto request2 = backend.submit(2, second.data(), second.size());
    if (request1.slot == request2.slot) throw std::runtime_error("in-flight slots overlap");
    try {
        backend.submit(3, first.data(), first.size());
        throw std::runtime_error("in-flight slot was overwritten");
    } catch (const std::logic_error&) {
    }
    backend.wait(request2, output.data(), output.size());
    if (!std::equal(second.begin(), second.end(), output.begin())) {
        throw std::runtime_error("second slot round trip differs");
    }
    backend.wait(request1, output.data(), output.size());
    if (output != first) throw std::runtime_error("first slot round trip differs");
    if (!backend.slot_is_clean(request1) || !backend.slot_is_clean(request2)) {
        throw std::runtime_error("completed CUDA slot still holds data");
    }
    const auto reused = backend.submit(1, second.data(), second.size());
    if (reused.slot != request1.slot || reused.generation == request1.generation) {
        throw std::runtime_error("slot reuse did not advance generation");
    }
    try {
        backend.wait(request1, output.data(), output.size());
        throw std::runtime_error("stale token was accepted");
    } catch (const std::invalid_argument&) {
    }
    backend.wait(reused, output.data(), output.size());
    if (!std::equal(second.begin(), second.end(), output.begin())) {
        throw std::runtime_error("reused slot round trip differs");
    }
    if (!backend.slot_is_clean(reused)) throw std::runtime_error("reused CUDA slot still holds data");
    backend.submit(4, first.data(), first.size());  // Destructor drains an abandoned request.
}

#ifdef HYKEM_HAVE_CUPQC
void verify_cupqc() {
    constexpr std::array groups{hykem::Group::x25519_mlkem768, hykem::Group::p384_mlkem1024};
    for (const auto group : groups) {
        const auto key = hykem::kem_keygen(group, hykem::Backend::openssl);
        hykem::Bytes ciphertext(hykem::spec(group).kem_ciphertext_bytes);
        struct Output {
            std::array<unsigned char, 32> bytes{};
            ~Output() { OPENSSL_cleanse(bytes.data(), bytes.size()); }
        } encapsulated;
        hykem::gpu_encapsulate(group, key.public_key.data(), key.public_key.size(),
                               ciphertext.data(), ciphertext.size(), encapsulated.bytes);
        const auto recovered = hykem::kem_decaps(group, hykem::Backend::openssl, key, ciphertext);
        if (recovered.size() != encapsulated.bytes.size() ||
            CRYPTO_memcmp(recovered.data(), encapsulated.bytes.data(), recovered.size()) != 0) {
            throw std::runtime_error("cuPQC and OpenSSL derived different ML-KEM secrets");
        }
    }
}
#endif

void benchmark(HostMemory memory) {
    constexpr std::array<int, 6> batches{1, 8, 16, 32, 64, 128};
    constexpr std::array<std::size_t, 3> share_bytes{1216, 1249, 1665};
    constexpr std::array<std::string_view, 3> groups{
        "X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024"};
    constexpr int warmups = 20;
    constexpr int samples = 100;

    for (std::size_t group = 0; group < groups.size(); ++group) {
        for (const auto batch : batches) {
            const auto bytes = batch * share_bytes[group];
            std::vector<unsigned char> input(bytes, 0x3a), output(bytes);
            const auto allocation_started = Clock::now();
            GpuBackend backend(bytes, memory);
            const auto allocation_us = std::chrono::duration<double, std::micro>(
                Clock::now() - allocation_started).count();
            for (int i = 0; i < warmups; ++i) {
                backend.transfer(i, input.data(), output.data(), bytes);
            }
            hykem::GpuTransferTimes sum{};
            for (int i = 0; i < samples; ++i) {
                const auto result = backend.transfer(i + warmups, input.data(), output.data(), bytes);
                sum.h2d_us += result.h2d_us;
                sum.launch_us += result.launch_us;
                sum.d2h_us += result.d2h_us;
                sum.wall_us += result.wall_us;
                sum.cleanse_us += result.cleanse_us;
            }
            if (output != input) throw std::runtime_error("transfer payload differs");
            std::cout << groups[group] << ','
                      << (memory == HostMemory::pinned ? "pinned" : "pageable") << ','
                      << batch << ',' << bytes << ',' << samples << ',' << sum.h2d_us / samples << ','
                      << sum.launch_us / samples << ',' << sum.d2h_us / samples << ','
                      << sum.wall_us / samples << ',' << sum.cleanse_us / samples << ',' << allocation_us
                      << ',' << backend.device_bytes() << ',' << backend.pinned_bytes() << '\n';
        }
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const bool verify_only = argc == 2 && std::string_view(argv[1]) == "--verify";
        if (argc != 1 && !verify_only) throw std::invalid_argument("usage: bench_gpu_transfer [--verify]");
        verify(HostMemory::pageable);
        verify(HostMemory::pinned);
#ifdef HYKEM_HAVE_CUPQC
        if (verify_only) verify_cupqc();
#endif
        if (!verify_only) {
            std::cout << std::fixed << std::setprecision(3)
                      << "group,host_memory,batch,bytes_each_direction,samples,mean_h2d_us,mean_empty_kernel_us,"
                         "mean_d2h_us,mean_wall_us,mean_cleanse_us,allocation_us,peak_device_slot_bytes,"
                         "peak_pinned_slot_bytes\n";
            benchmark(HostMemory::pageable);
            benchmark(HostMemory::pinned);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
