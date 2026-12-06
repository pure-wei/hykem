#include "gpu_internal.hpp"

#ifdef HYKEM_HAVE_CUPQC
#include <cupqc/pk.hpp>
#endif

namespace hykem::gpu_detail {
namespace {

#ifdef HYKEM_HAVE_CUPQC
using namespace cupqc;
using Encaps768 = decltype(ML_KEM_768() + Function<function::Encaps>() + Block() + BlockDim<128>());
using Encaps1024 = decltype(ML_KEM_1024() + Function<function::Encaps>() + Block() + BlockDim<128>());
static_assert(Encaps768::public_key_size == mlkem768_ek_bytes && Encaps768::ciphertext_size == mlkem768_ct_bytes);
static_assert(Encaps1024::public_key_size == mlkem1024_ek_bytes && Encaps1024::ciphertext_size == mlkem1024_ct_bytes);

template<class Descriptor>
constexpr std::size_t workspace_stride = (Descriptor::workspace_size + 31u) / 32u * 32u;

template <typename Descriptor>
__global__ void encapsulate_kernel(KernelArgs args) {
    static_assert(Descriptor::shared_secret_size == mlkem_secret_bytes && Descriptor::entropy_size == mlkem_secret_bytes);
    const unsigned item = blockIdx.x;
    if (item >= *args.actual) return;
    auto* entropy = args.coins + item * args.coin_stride;
    auto* workspace = static_cast<unsigned char*>(args.workspace);
    if constexpr (workspace_stride<Descriptor> != 0) workspace += item * workspace_stride<Descriptor>;
    __shared__ __align__(8) unsigned char scratch[Descriptor::shared_memory_size];
    Descriptor().execute(args.ciphertext(item), args.secret(item), args.key(item), entropy, workspace, scratch);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < sizeof(scratch); i += blockDim.x) {
        static_cast<volatile unsigned char*>(scratch)[i] = 0;
    }
}
#endif

}  // namespace

std::size_t cupqc_workspace_stride([[maybe_unused]] Group group) {
#ifdef HYKEM_HAVE_CUPQC
    return group == Group::p384_mlkem1024 ? workspace_stride<Encaps1024> : workspace_stride<Encaps768>;
#else
    throw std::invalid_argument("cupqc_async requires a cuPQC-PK build");
#endif
}

void launch_cupqc([[maybe_unused]] Group group, KernelArgs args, unsigned grid, cudaStream_t stream) {
#ifdef HYKEM_HAVE_CUPQC
    if (group == Group::p384_mlkem1024) {
        encapsulate_kernel<Encaps1024><<<grid, Encaps1024::BlockDim, 0, stream>>>(args);
    } else {
        encapsulate_kernel<Encaps768><<<grid, Encaps768::BlockDim, 0, stream>>>(args);
    }
    require_cuda(cudaGetLastError(), "launch cuPQC ML-KEM");
#else
    (void)args;
    (void)grid;
    (void)stream;
    throw std::invalid_argument("cupqc_async requires a cuPQC-PK build");
#endif
}

}  // namespace hykem::gpu_detail
