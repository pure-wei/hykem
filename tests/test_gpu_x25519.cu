#include "../src/gpu/x25519_cuda.hpp"
#include "../src/gpu/gpu_batch_testing.hpp"
#include "../src/cpu/mlkem_testing.hpp"
#include "hykem/gpu_backend.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {

using namespace hykem;
constexpr auto group = Group::x25519_mlkem768;
using Word = std::array<unsigned char, 32>;

void require(bool ok, const char* text) {
    if (!ok) throw std::runtime_error(text);
}

Word hex(std::string_view text) {
    require(text.size() == 64, "invalid test-vector length");
    const auto digit = [](char c) -> unsigned { return c <= '9' ? c - '0' : c - 'a' + 10; };
    Word bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) bytes[i] = (digit(text[2*i]) << 4) | digit(text[2*i+1]);
    return bytes;
}

struct Input { Word scalar, peer; };
struct Output { Word public_key, secret; unsigned char ok; };

struct DeviceBuffers {
    unsigned* count = nullptr;
    Input* inputs = nullptr;
    Output* outputs = nullptr;

    explicit DeviceBuffers(unsigned capacity, X25519Implementation implementation)
        : capacity(capacity), implementation(implementation) {
        try {
            gpu_detail::require_cuda(cudaMalloc(&count, sizeof(unsigned)), "allocate count");
            gpu_detail::require_cuda(cudaMalloc(&inputs, capacity*sizeof(Input)), "allocate scalars");
            gpu_detail::require_cuda(cudaMalloc(&outputs, capacity*sizeof(Output)), "allocate outputs");
        } catch (...) { release(); throw; }
    }

    ~DeviceBuffers() { release(); }
    void release() noexcept {
        if (count) cudaFree(count);
        if (inputs) { cudaMemset(inputs, 0, capacity*sizeof(Input)); cudaFree(inputs); }
        if (outputs) { cudaMemset(outputs, 0, capacity*sizeof(Output)); cudaFree(outputs); }
    }

    std::vector<Output> run(const Input* in, unsigned actual, unsigned grid) {
        using gpu_detail::require_cuda;
        require_cuda(cudaMemcpy(count, &actual, sizeof(actual), cudaMemcpyHostToDevice), "stage test count");
        require_cuda(cudaMemcpy(inputs, in, actual*sizeof(Input), cudaMemcpyHostToDevice), "stage test scalars");
        require_cuda(cudaMemset(outputs, 0xA5, capacity*sizeof(Output)), "poison X25519 results");
        gpu_detail::launch_x25519({
            count, inputs->scalar.data(), inputs->peer.data(), sizeof(Input),
            outputs->public_key.data(), outputs->secret.data(), &outputs->ok, sizeof(Output)
        }, grid, nullptr, implementation);
        std::vector<Output> out(capacity);
        require_cuda(cudaMemcpy(out.data(), outputs, capacity*sizeof(Output), cudaMemcpyDeviceToHost),
                     "copy X25519 results");
        const auto* tail = reinterpret_cast<const unsigned char*>(out.data() + actual);
        require(std::all_of(tail, tail + (capacity-actual)*sizeof(Output), [](auto b){return b==0xA5;}),
                "padded X25519 records overwritten");
        require_cuda(cudaMemset(inputs, 0, actual*sizeof(Input)), "erase test scalars");
        require_cuda(cudaMemset(outputs, 0, capacity*sizeof(Output)), "erase device test results");
        return out;
    }

    unsigned capacity;
    X25519Implementation implementation;
};

void verify_openssl(const Input& input, const Output& result, bool accepted) {
    Pkey key(EVP_PKEY_new_raw_private_key_ex(nullptr, "X25519", nullptr, input.scalar.data(), 32), EVP_PKEY_free);
    Pkey peer(EVP_PKEY_new_raw_public_key_ex(nullptr, "X25519", nullptr, input.peer.data(), 32), EVP_PKEY_free);
    require(key && peer, "OpenSSL import failed");
    Word pub{};
    std::size_t size = pub.size();
    require(EVP_PKEY_get_raw_public_key(key.get(), pub.data(), &size)==1 && size==32 && pub==result.public_key,
            "OpenSSL public key differential failed");
    std::unique_ptr<EVP_PKEY_CTX, decltype(&EVP_PKEY_CTX_free)> ctx(
        EVP_PKEY_CTX_new_from_pkey(nullptr, key.get(), nullptr), EVP_PKEY_CTX_free);
    require(ctx && EVP_PKEY_derive_init(ctx.get())==1 && EVP_PKEY_derive_set_peer(ctx.get(),peer.get())==1,
            "OpenSSL derive init failed");
    SecretBytes ss(32);
    size=32;
    const bool ok=EVP_PKEY_derive(ctx.get(),ss.data(),&size)==1;
    require(ok==accepted && result.ok==static_cast<unsigned char>(accepted), "OpenSSL/X25519 rejection mismatch");
    if (accepted) require(size==32 && CRYPTO_memcmp(ss.data(),result.secret.data(),32)==0,
                          "OpenSSL shared secret differential failed");
    else require(result.secret==Word{}, "small-order result was not zero");
}

void vectors(X25519Implementation implementation) {
    const Input inputs[]{
      {hex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4"),
       hex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")},
      {hex("4b66e9d4d1b4673c5ad22691957d6af5c11b6421e0ea01d42ca4169e7918ba0d"),
       hex("e5210f12786811d3f4b7959d0538ae2c31dbe7106fc03c3efc4cd549c715a493")},
      {Word{9},Word{9}},
      {hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a"),
       hex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f")}
    };
    const Word expected[]{
        hex("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"),
        hex("95cbde9476e8907d7aade45cb4b873f88b595a68799fa152e6f8f7647aac7957"),
        hex("422c8e7a6227d7bca1350b3e2bb7279f7897b87bb6854b783c60e80311ae3079"),
        hex("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742")
    };
    DeviceBuffers gpu(4, implementation);
    auto out=gpu.run(inputs,4,4);
    for (unsigned i=0;i<4;++i) {
        require(out[i].secret==expected[i] && out[i].ok==1, "RFC 7748 known-answer test failed");
        verify_openssl(inputs[i],out[i],true);
    }
    require(out[3].public_key==hex("8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"),
            "RFC 7748 public key known-answer test failed");
    OPENSSL_cleanse(out.data(),out.size()*sizeof(Output));
}

void differential(X25519Implementation implementation) {
    std::array<Input,128> input{};
    DeviceBuffers gpu(input.size(), implementation);
    constexpr std::array<unsigned,7> buckets{1,4,8,16,32,64,128};
    for (const auto n : {1u,4u,8u,16u,32u,64u,128u,3u,17u,65u}) {
        make_encapsulation_coins(reinterpret_cast<unsigned char*>(input.data()), n*sizeof(Input));
        // RFC 7748 accepts non-canonical u and ignores the top bit.
        if (n>=3) {
            input[0].peer=hex("f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f"); // p+9
            input[1].peer=Word{9};
            input[1].peer.back()=0x80;
        }
        auto out=gpu.run(input.data(),n,*std::lower_bound(buckets.begin(),buckets.end(),n));
        for (unsigned i=0;i<n;++i) verify_openssl(input[i],out[i],true);
        OPENSSL_cleanse(out.data(),out.size()*sizeof(Output));
    }
    input[0].peer=Word{};
    input[1].peer=Word{1};
    input[2].peer=hex("edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f");
    input[3].peer=hex("ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f");
    auto out=gpu.run(input.data(),4,4);
    for (unsigned i=0;i<4;++i) verify_openssl(input[i],out[i],false);
    OPENSSL_cleanse(input.data(),input.size()*sizeof(Input));
    OPENSSL_cleanse(out.data(),out.size()*sizeof(Output));
}

void graph_differential(X25519Implementation implementation) {
    GpuBackend gpu(GpuImplementation::cuda_v2, {1,4,8,16,32,64,128}, false, GpuOffloadMode::full_hybrid, true, implementation);
    std::uint64_t id = 0;
    for (const auto n : {1u,4u,8u,16u,32u,64u,128u,3u,17u,65u}) {
        Bytes shares;
        shares.reserve(n * spec(group).client_share_bytes);
        SecretBytes entropy(n * 64);
        make_encapsulation_coins(entropy.data(), entropy.size());
        std::vector<ClientState> clients;
        for (unsigned i = 0; i < n; ++i) {
            clients.push_back(generate_client(group, Backend::liboqs));
            const auto& share = clients.back().share;
            shares.insert(shares.end(), share.begin(), share.end());
        }
        // Mix rejected and valid peers in two tail shapes so a warp's
        // low-order result cannot poison its neighbors.
        const bool include_low_order = n == 3 || n == 17;
        if (include_low_order) std::fill_n(shares.data() + mlkem768_ek_bytes, 32, 0);
        FullGpuOutputs result(n);
        const auto token = testing::GpuBatchAccess::submit(gpu, ++id, shares.data(), shares.size(), n,
                                                           GpuExecution::graph, entropy.data());
        const auto times = gpu.wait_full_batch(token, result);
        require(times.x25519_us > 0 && times.mlkem_us > 0, "missing Graph branch timing");
        for (unsigned i = 0; i < n; ++i) {
            Input in{};
            const auto& item = result[i];
            std::memcpy(in.scalar.data(), entropy.data() + i * 64 + 32, 32);
            std::memcpy(in.peer.data(), shares.data() + i * spec(group).client_share_bytes + mlkem768_ek_bytes, 32);
            Output out{item.server_ecdhe_pub, item.ecdhe_secret, item.ecdhe_ok};
            verify_openssl(in, out, !include_low_order || i != 0);
            OPENSSL_cleanse(in.scalar.data(), in.scalar.size());
            OPENSSL_cleanse(out.secret.data(), out.secret.size());
            for (const auto backend : {Backend::openssl, Backend::liboqs}) {
                const auto expected = testing::kem_encaps_derandomized(
                    group, backend, clients[i].kem.public_key, entropy.data() + i * 64, 32);
                require(std::equal(item.kem_ciphertext.begin(), item.kem_ciphertext.end(), expected.ciphertext.begin()) &&
                        CRYPTO_memcmp(item.kem_secret.data(), expected.shared_secret.data(), 32) == 0,
                        "full Graph ML-KEM differential failed");
            }
        }
        require(gpu.slot_is_clean(token), "full Graph slot contains secret data");
        // Corrupt the second 12-bit coefficient in the last wire record.
        const auto bad = (n-1) * spec(group).client_share_bytes;
        shares[bad + 1] |= 0xf0;
        shares[bad + 2] = 0xff;
        bool rejected = false;
        try { gpu.submit_full_batch(++id, shares.data(), shares.size(), n); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "full Graph accepted a noncanonical FIPS 203 key");
    }
}

void fresh_replays(X25519Implementation implementation) {
    GpuBackend gpu(GpuImplementation::cuda_v2, {1,4,8,16,32,64,128}, false, GpuOffloadMode::full_hybrid, false, implementation);
    const auto client = generate_client(group, Backend::openssl);
    std::set<Word> public_keys;
    std::set<std::array<unsigned char, mlkem768_ct_bytes>> ciphertexts;
    std::uint64_t id = 0;
    std::optional<GpuRequest> old;
    const auto submit = [&] {
        return gpu.submit_full_batch(++id, client.share.data(), client.share.size(), 1);
    };
    const auto consume = [&](GpuRequest token) {
        FullGpuOutputs out(1);
        gpu.wait_full_batch(token, out);
        const auto& r = out[0];
        require(r.ecdhe_ok == 1 && public_keys.insert(r.server_ecdhe_pub).second &&
                ciphertexts.insert(r.kem_ciphertext).second, "Graph reuse of X25519 scalar or ML-KEM coins");
        const auto x = ecdhe_derive(group, client.ecdhe, Bytes(r.server_ecdhe_pub.begin(), r.server_ecdhe_pub.end()));
        const auto k = kem_decaps(group, Backend::openssl, client.kem, Bytes(r.kem_ciphertext.begin(), r.kem_ciphertext.end()));
        require(CRYPTO_memcmp(x.data(), r.ecdhe_secret.data(), 32) == 0 &&
                CRYPTO_memcmp(k.data(), r.kem_secret.data(), 32) == 0, "fresh Graph full round trip failed");
        require(gpu.slot_is_clean(token), "fresh Graph failed to erase slot");
    };
    for (unsigned i = 0; i < 50; ++i) {
        const auto first = submit(), second = submit();
        require(first.slot != second.slot, "full Graph reused a busy slot");
        if (!old) {
            FullGpuOutputs oversized(2);
            bool rejected = false;
            try { gpu.wait_full_batch(first, oversized); } catch (const std::invalid_argument&) { rejected = true; }
            require(rejected, "full Graph accepted an output array of the wrong size");
        }
        if (old) {
            bool rejected = false;
            try { gpu.slot_is_clean(*old); } catch (const std::logic_error&) { rejected = true; }
            require(rejected, "full Graph accepted a stale token");
        }
        consume(second);
        consume(first);
        old = first;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto verify = [](X25519Implementation implementation) {
            vectors(implementation);
            differential(implementation);
            graph_differential(implementation);
            fresh_replays(implementation);
            std::cout << x25519_implementation_name(implementation)
                      << " passed RFC 7748 KATs, 338 OpenSSL comparisons, full Graph OpenSSL/liboqs"
                         " differential, poison/cleanup and 100 fresh replays\n";
        };
        if (argc == 2) verify(parse_x25519_implementation(argv[1]));
        else {
            require(argc == 1, "expected an optional X25519 implementation");
            for (auto implementation : {X25519Implementation::v1, X25519Implementation::int32,
                                        X25519Implementation::ladder2, default_x25519_implementation}) {
                verify(implementation);
            }
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
