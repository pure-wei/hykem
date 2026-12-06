#include "full_offload.hpp"

#include "x25519_cuda.hpp"

#include <openssl/rand.h>

#include <algorithm>
#include <array>
#include <cstring>

namespace hykem {
namespace {

using gpu_detail::KernelArgs;
using gpu_detail::require_cuda;
using gpu_detail::X25519Args;

constexpr std::size_t ek_bytes = mlkem768_ek_bytes;          // 1184
constexpr std::size_t ct_bytes = mlkem768_ct_bytes;          // 1088
constexpr std::size_t secret_bytes = mlkem768_secret_bytes;  // 32
constexpr std::size_t peer_bytes = 32;                       // client X25519 public
constexpr std::size_t client_bytes = ek_bytes + peer_bytes;  // 1216
// One uploaded record keeps every kernel stride identical so the batch needs a
// single H2D copy, like the split path.
constexpr std::size_t input_stride = ek_bytes + 4 * secret_bytes;   // 1280
constexpr std::size_t output_stride = ct_bytes + 4 * secret_bytes;  // 1216

struct Slot {
    cudaStream_t stream = nullptr;
    cudaStream_t xstream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr, done = nullptr, clean = nullptr;
    unsigned char* input = nullptr;
    unsigned char* output = nullptr;
    unsigned* actual = nullptr;
    void* workspace = nullptr;
    unsigned char* host_input = nullptr;
    unsigned char* host_output = nullptr;
    std::vector<cudaGraphExec_t> graphs;
    unsigned pending = 0;
};

}  // namespace

struct FullOffloadBackend::Impl {
    std::vector<unsigned> buckets;
    std::array<Slot, 2> slots;
    std::size_t workspace_bytes = 0;
    std::size_t next = 0;

    explicit Impl(const std::vector<unsigned>& sizes) : buckets(sizes) {
        if (buckets.empty() || buckets.front() == 0 ||
            !std::is_sorted(buckets.begin(), buckets.end()) ||
            std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end()) {
            throw std::invalid_argument("full offload buckets must be positive and strictly increasing");
        }
        const auto capacity = buckets.back();
        workspace_bytes = gpu_detail::cuda_v2_workspace_bytes(GpuImplementation::cuda_v2,
                                                              Group::x25519_mlkem768, capacity);
        for (auto& slot : slots) {
            require_cuda(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking), "create batch stream");
            require_cuda(cudaStreamCreateWithFlags(&slot.xstream, cudaStreamNonBlocking), "create X25519 stream");
            require_cuda(cudaEventCreateWithFlags(&slot.fork, cudaEventDisableTiming), "create fork event");
            require_cuda(cudaEventCreateWithFlags(&slot.join, cudaEventDisableTiming), "create join event");
            require_cuda(cudaEventCreate(&slot.done), "create done event");
            require_cuda(cudaEventCreateWithFlags(&slot.clean, cudaEventDisableTiming), "create clean event");
            require_cuda(cudaMalloc(&slot.input, capacity * input_stride), "alloc batch input");
            require_cuda(cudaMalloc(&slot.output, capacity * output_stride), "alloc batch output");
            require_cuda(cudaMalloc(&slot.actual, sizeof(unsigned)), "alloc batch count");
            require_cuda(cudaMalloc(&slot.workspace, workspace_bytes), "alloc batch workspace");
            require_cuda(cudaMallocHost(&slot.host_input, capacity * input_stride), "pin batch input");
            require_cuda(cudaMallocHost(&slot.host_output, capacity * output_stride), "pin batch output");
            require_cuda(cudaMemsetAsync(slot.actual, 0, sizeof(unsigned), slot.stream), "zero batch count");
            require_cuda(cudaMemsetAsync(slot.input, 0, capacity * input_stride, slot.stream), "zero batch input");
            require_cuda(cudaMemsetAsync(slot.output, 0, capacity * output_stride, slot.stream), "zero batch output");
            require_cuda(cudaMemsetAsync(slot.workspace, 0, workspace_bytes, slot.stream), "zero workspace");
            require_cuda(cudaEventRecord(slot.clean, slot.stream), "mark batch clean");
            for (const auto bucket : buckets) slot.graphs.push_back(capture(slot, bucket, capacity));
            require_cuda(cudaStreamSynchronize(slot.stream), "await graph upload");
        }
    }

    ~Impl() {
        for (auto& slot : slots) {
            for (auto graph : slot.graphs) cudaGraphExecDestroy(graph);
            cudaFree(slot.input);
            cudaFree(slot.output);
            cudaFree(slot.actual);
            cudaFree(slot.workspace);
            cudaFreeHost(slot.host_input);
            cudaFreeHost(slot.host_output);
            cudaEventDestroy(slot.fork);
            cudaEventDestroy(slot.join);
            cudaEventDestroy(slot.done);
            cudaEventDestroy(slot.clean);
            cudaStreamDestroy(slot.stream);
            cudaStreamDestroy(slot.xstream);
        }
    }

    static cudaGraphExec_t capture(Slot& slot, unsigned bucket, unsigned capacity) {
        KernelArgs args{};
        args.actual = slot.actual;
        args.ek = slot.input;
        args.coins = slot.input + ek_bytes + 2 * secret_bytes;
        args.ct = slot.output;
        args.ss = slot.output + ct_bytes;
        args.workspace = slot.workspace;
        args.key_stride = input_stride;
        args.coin_stride = input_stride;
        args.ct_stride = output_stride;
        args.ss_stride = output_stride;
        args.capacity = capacity;

        X25519Args xargs{};
        xargs.actual = slot.actual;
        xargs.scalar = slot.input + ek_bytes + 3 * secret_bytes;
        xargs.peer = slot.input + ek_bytes;
        xargs.input_stride = input_stride;
        xargs.server_public = slot.output + ct_bytes + secret_bytes;
        xargs.secret = slot.output + ct_bytes + 2 * secret_bytes;
        xargs.ok = slot.output + ct_bytes + 3 * secret_bytes;
        xargs.output_stride = output_stride;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t executable = nullptr;
        require_cuda(cudaStreamBeginCapture(slot.stream, cudaStreamCaptureModeThreadLocal), "begin full capture");
        try {
            require_cuda(cudaEventRecord(slot.fork, slot.stream), "fork full graph");
            require_cuda(cudaStreamWaitEvent(slot.xstream, slot.fork, 0), "join X25519 stream");
            gpu_detail::launch_x25519(xargs, bucket, slot.xstream, default_x25519_implementation);
            require_cuda(cudaEventRecord(slot.join, slot.xstream), "signal X25519 branch");
            gpu_detail::launch_cuda_v2(GpuImplementation::cuda_v2, Group::x25519_mlkem768, args, bucket,
                                       slot.stream, nullptr, cudaEventRecordExternal);
            require_cuda(cudaStreamWaitEvent(slot.stream, slot.join, 0), "join ML-KEM branch");
            require_cuda(cudaStreamEndCapture(slot.stream, &graph), "end full capture");
            require_cuda(cudaGraphInstantiate(&executable, graph, 0), "instantiate full graph");
            require_cuda(cudaGraphUpload(executable, slot.stream), "upload full graph");
        } catch (...) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            throw;
        }
        cudaGraphDestroy(graph);
        return executable;
    }

    Slot& acquire() {
        auto& slot = slots[next % slots.size()];
        next += 1;
        if (slot.pending != 0) {
            require_cuda(cudaEventSynchronize(slot.done), "await busy batch");
            // Discard an unread result before reusing the slot.
            const auto abandoned = slot.pending;
            slot.pending = 0;
            cleanse(slot, abandoned);
        }
        // Reuse only after the previous wipe completed.
        require_cuda(cudaStreamWaitEvent(slot.stream, slot.clean, 0), "await slot cleanse");
        return slot;
    }

    // Wipe only the regions this batch touched; a 256-request slot must not
    // charge a 1-request batch for wiping the whole capacity.
    void cleanse(Slot& slot, unsigned count) const {
        const auto stride = buckets.back() == 0 ? 0 : workspace_bytes / buckets.back();
        cudaMemsetAsync(slot.input, 0, count * input_stride, slot.stream);
        cudaMemsetAsync(slot.output, 0, count * output_stride, slot.stream);
        cudaMemsetAsync(slot.workspace, 0, count * stride, slot.stream);
        cudaEventRecord(slot.clean, slot.stream);
    }
};

FullOffloadBackend::FullOffloadBackend(const std::vector<unsigned>& buckets)
    : impl_(new Impl(buckets)) {}

FullOffloadBackend::~FullOffloadBackend() = default;

std::uint64_t FullOffloadBackend::submit(const unsigned char* shares, std::size_t bytes, unsigned count) {
    auto& impl = *impl_;
    if (shares == nullptr || count == 0 || count > impl.buckets.back() || bytes != count * client_bytes) {
        throw std::invalid_argument("invalid full offload batch input");
    }
    auto& slot = impl.acquire();
    for (unsigned i = 0; i < count; ++i) {
        auto* record = slot.host_input + i * input_stride;
        const auto* source = shares + i * client_bytes;
        std::memcpy(record, source, ek_bytes);
        std::memcpy(record + ek_bytes, source + ek_bytes, peer_bytes);
        if (RAND_priv_bytes(record + ek_bytes + 2 * secret_bytes, 2 * secret_bytes) != 1) {
            throw std::runtime_error("fresh coins for the full offload batch");
        }
    }
    require_cuda(cudaMemcpyAsync(slot.input, slot.host_input, count * input_stride,
                                 cudaMemcpyHostToDevice, slot.stream), "upload full batch");
    require_cuda(cudaMemcpyAsync(slot.actual, &count, sizeof(count), cudaMemcpyHostToDevice, slot.stream),
                 "upload batch count");
    const auto it = std::lower_bound(impl.buckets.begin(), impl.buckets.end(), count);
    require_cuda(cudaGraphLaunch(slot.graphs[std::distance(impl.buckets.begin(), it)], slot.stream),
                 "launch full graph");
    require_cuda(cudaEventRecord(slot.done, slot.stream), "record full batch completion");
    slot.pending = count;
    return reinterpret_cast<std::uintptr_t>(&slot);
}

void FullOffloadBackend::wait(std::uint64_t token, FullBatchTotals& out) {
    auto& impl = *impl_;
    auto* slot = reinterpret_cast<Slot*>(static_cast<std::uintptr_t>(token));
    if (slot == nullptr || slot->pending == 0) throw std::invalid_argument("invalid full offload token");
    const auto count = slot->pending;
    require_cuda(cudaEventSynchronize(slot->done), "await full batch");
    require_cuda(cudaMemcpyAsync(slot->host_output, slot->output, count * output_stride,
                                 cudaMemcpyDeviceToHost, slot->stream), "download full batch");
    require_cuda(cudaStreamSynchronize(slot->stream), "await full batch download");
    out.count = count;
    out.ciphertext.resize(count * ct_bytes);
    out.kem_secret.resize(count * secret_bytes);
    out.server_public.resize(count * secret_bytes);
    out.ecdhe_secret.resize(count * secret_bytes);
    out.ecdhe_ok.resize(count);
    for (unsigned i = 0; i < count; ++i) {
        const auto* record = slot->host_output + i * output_stride;
        std::memcpy(out.ciphertext.data() + i * ct_bytes, record, ct_bytes);
        std::memcpy(out.kem_secret.data() + i * secret_bytes, record + ct_bytes, secret_bytes);
        std::memcpy(out.server_public.data() + i * secret_bytes, record + ct_bytes + secret_bytes, secret_bytes);
        std::memcpy(out.ecdhe_secret.data() + i * secret_bytes, record + ct_bytes + 2 * secret_bytes, secret_bytes);
        out.ecdhe_ok[i] = record[ct_bytes + 3 * secret_bytes];
    }
    impl.cleanse(*slot, count);
    slot->pending = 0;
}

void FullOffloadBackend::drain() {
    for (auto& slot : impl_->slots) {
        if (slot.stream != nullptr) {
            cudaStreamSynchronize(slot.stream);
            slot.pending = 0;
        }
    }
}

}  // namespace hykem
