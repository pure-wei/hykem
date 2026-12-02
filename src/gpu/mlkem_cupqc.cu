#include "gpu_internal.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>

#ifdef HYKEM_HAVE_CUPQC
#include <cupqc/pk.hpp>
#endif

namespace hykem::gpu_detail {
namespace {

#ifdef HYKEM_HAVE_CUPQC
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) : bytes_(bytes) {
        if (bytes_ != 0) require_cuda(cudaMalloc(&data, bytes_), "allocate cuPQC buffer");
    }
    ~DeviceBuffer() {
        if (data != nullptr) {
            cudaMemset(data, 0, bytes_);
            cudaFree(data);
        }
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    unsigned char* data = nullptr;

private:
    std::size_t bytes_;
};

using namespace cupqc::pk;
using Encaps768 = decltype(ML_KEM_768() + Function<function::Encaps>() + Block() + BlockDim<128>());
using Encaps1024 = decltype(ML_KEM_1024() + Function<function::Encaps>() + Block() + BlockDim<128>());

template<class Descriptor>
constexpr std::size_t workspace_stride = (Descriptor::workspace_size + 31u) / 32u * 32u;

template <typename Descriptor>
__global__ void encapsulate_kernel(KernelArgs args) {
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto* ciphertext = args.ct + item * Descriptor::ciphertext_size;
    auto* secret = args.ss + item * Descriptor::shared_secret_size;
    const auto* public_key = args.ek + item * Descriptor::public_key_size;
    auto* entropy = args.coins + item * Descriptor::entropy_size;
    auto* workspace = static_cast<unsigned char*>(args.workspace);
    if constexpr (workspace_stride<Descriptor> != 0) workspace += item * workspace_stride<Descriptor>;
    __shared__ __align__(8) unsigned char scratch[Descriptor::shared_memory_size];
    Descriptor().execute(ciphertext, secret, public_key, entropy, workspace, scratch);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < sizeof(scratch); i += blockDim.x) {
        static_cast<volatile unsigned char*>(scratch)[i] = 0;
    }
}

template <typename Descriptor>
void cupqc_encapsulate(Group group, const unsigned char* public_key,
                       unsigned char* ciphertext, std::array<unsigned char, 32>& secret) {
    static_assert(Descriptor::shared_secret_size == 32, "ML-KEM shared-secret length");
    static_assert(Descriptor::entropy_size == 32, "ML-KEM entropy length");
    struct Entropy {
        std::array<unsigned char, Descriptor::entropy_size> bytes{};
        ~Entropy() { OPENSSL_cleanse(bytes.data(), bytes.size()); }
    } entropy;
    validate_kem_public_key(group, public_key, Descriptor::public_key_size);
    make_encapsulation_coins(entropy.bytes.data(), entropy.bytes.size());

    DeviceBuffer key(Descriptor::public_key_size), message(Descriptor::ciphertext_size);
    DeviceBuffer shared_secret(Descriptor::shared_secret_size), random(Descriptor::entropy_size);
    DeviceBuffer workspace(Descriptor::workspace_size), actual(sizeof(unsigned));
    const unsigned one = 1;
    require_cuda(cudaMemcpy(actual.data, &one, sizeof(one), cudaMemcpyHostToDevice), "upload batch count");
    require_cuda(cudaMemcpy(key.data, public_key, Descriptor::public_key_size, cudaMemcpyHostToDevice), "upload ML-KEM public key");
    require_cuda(cudaMemcpy(random.data, entropy.bytes.data(), entropy.bytes.size(), cudaMemcpyHostToDevice), "upload ML-KEM entropy");
    OPENSSL_cleanse(entropy.bytes.data(), entropy.bytes.size());
    encapsulate_kernel<Descriptor><<<1, Descriptor::BlockDim>>>(
        {reinterpret_cast<unsigned*>(actual.data), key.data, random.data, message.data,
         shared_secret.data, workspace.data});
    require_cuda(cudaGetLastError(), "launch cuPQC encapsulation");
    require_cuda(cudaMemcpy(ciphertext, message.data, Descriptor::ciphertext_size, cudaMemcpyDeviceToHost), "download ML-KEM ciphertext");
    require_cuda(cudaMemcpy(secret.data(), shared_secret.data, secret.size(), cudaMemcpyDeviceToHost), "download ML-KEM shared secret");
}
#endif


}  // namespace

std::size_t cupqc_workspace_stride() {
#ifdef HYKEM_HAVE_CUPQC
    return workspace_stride<Encaps768>;
#else
    throw std::invalid_argument("cupqc_async requires a cuPQC-PK build");
#endif
}

void launch_cupqc(KernelArgs args, unsigned grid, cudaStream_t stream) {
#ifdef HYKEM_HAVE_CUPQC
    static_assert(Encaps768::public_key_size == mlkem768_ek_bytes);
    static_assert(Encaps768::ciphertext_size == mlkem768_ct_bytes);
    static_assert(Encaps768::shared_secret_size == mlkem768_secret_bytes);
    static_assert(Encaps768::entropy_size == mlkem768_secret_bytes);
    encapsulate_kernel<Encaps768><<<grid, Encaps768::BlockDim, 0, stream>>>(args);
    require_cuda(cudaGetLastError(), "launch cuPQC ML-KEM-768");
#else
    (void)args;
    (void)grid;
    (void)stream;
    throw std::invalid_argument("cupqc_async requires a cuPQC-PK build");
#endif
}

}  // namespace hykem::gpu_detail

namespace hykem {

bool GpuBackend::cupqc_available() {
#ifdef HYKEM_HAVE_CUPQC
    return true;
#else
    return false;
#endif
}

void gpu_encapsulate([[maybe_unused]] Group group,
                     [[maybe_unused]] const unsigned char* public_key,
                     [[maybe_unused]] std::size_t public_key_bytes,
                     [[maybe_unused]] unsigned char* ciphertext,
                     [[maybe_unused]] std::size_t ciphertext_bytes,
                     std::array<unsigned char, 32>& shared_secret) {
    OPENSSL_cleanse(shared_secret.data(), shared_secret.size());
#ifdef HYKEM_HAVE_CUPQC
    const auto& parameters = spec(group);
    if (public_key == nullptr || ciphertext == nullptr || public_key_bytes != parameters.kem_public_bytes ||
        ciphertext_bytes != parameters.kem_ciphertext_bytes) {
        throw std::invalid_argument("inconsistent ML-KEM buffer lengths");
    }
    try {
        if (group == Group::p384_mlkem1024) {
            gpu_detail::cupqc_encapsulate<gpu_detail::Encaps1024>(group, public_key, ciphertext, shared_secret);
        } else {
            GpuBackend backend(GpuImplementation::cupqc_async, {1});
            const auto batch = backend.submit_batch(0, public_key, public_key_bytes, 1, GpuExecution::eager);
            backend.wait_batch(batch, ciphertext, ciphertext_bytes, shared_secret.data(), shared_secret.size());
        }
    } catch (...) {
        OPENSSL_cleanse(shared_secret.data(), shared_secret.size());
        throw;
    }
#else
    throw std::logic_error("GPU ML-KEM requires the cuPQC-PK SDK");
#endif
}

}  // namespace hykem
