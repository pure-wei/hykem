#include "hykem/reverse_split.hpp"

#include "hykem/hybrid_cpu.hpp"
#include "x25519_cuda.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

namespace hykem {
namespace {

using gpu_detail::require_cuda;
constexpr std::size_t record_bytes = 2 * x25519_bytes;
constexpr std::size_t guard_bytes = 32;

bool ready(cudaEvent_t event) {
    const auto status = cudaEventQuery(event);
    if (status == cudaErrorNotReady) return false;
    require_cuda(status, "query X25519 completion");
    return true;
}

double event_us(cudaEvent_t start, cudaEvent_t end) {
    float ms = 0;
    require_cuda(cudaEventElapsedTime(&ms, start, end), "measure X25519 stage");
    return ms * 1000.0;
}

struct Slot {
    cudaStream_t stream = nullptr;
    cudaEvent_t start = nullptr, uploaded = nullptr, kernel_start = nullptr, kernel_end = nullptr;
    cudaEvent_t done = nullptr, clean = nullptr;
    std::vector<cudaGraphExec_t> graphs;
    unsigned char *host_in = nullptr, *host_out = nullptr, *in = nullptr, *out = nullptr;
    std::size_t input_bytes = 0, output_bytes = 0, flag_offset = 0;
    unsigned actual = 0;
    std::uint64_t id = 0, generation = 0;
    bool test = false;

    void allocate(unsigned capacity) {
        input_bytes = sizeof(unsigned) + capacity * record_bytes;
        flag_offset = 2 * guard_bytes + capacity * record_bytes;
        output_bytes = flag_offset + capacity * record_bytes;
        require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create X25519 stream");
        for (auto event : {&start, &uploaded, &kernel_start, &kernel_end}) {
            require_cuda(cudaEventCreate(event), "create X25519 timing event");
        }
        require_cuda(cudaEventCreateWithFlags(&done, cudaEventBlockingSync), "create X25519 done event");
        require_cuda(cudaEventCreateWithFlags(&clean, cudaEventBlockingSync | cudaEventDisableTiming),
                     "create X25519 clean event");
        require_cuda(cudaMallocHost(&host_in, input_bytes), "pin X25519 input");
        require_cuda(cudaMallocHost(&host_out, flag_offset), "pin X25519 output");
        require_cuda(cudaMalloc(&in, input_bytes), "allocate X25519 input");
        require_cuda(cudaMalloc(&out, output_bytes), "allocate X25519 output");
        wipe_host();
        wipe_device();
    }

    void wipe_host() noexcept {
        if (host_in) OPENSSL_cleanse(host_in, input_bytes);
        if (host_out) OPENSSL_cleanse(host_out, flag_offset);
    }

    void wipe_device() {
        require_cuda(cudaMemsetAsync(in, 0, input_bytes, stream), "wipe device X25519 scalars");
        require_cuda(cudaMemsetAsync(out, 0, output_bytes, stream), "wipe device X25519 outputs");
        require_cuda(cudaEventRecord(clean, stream), "record device X25519 wipe");
    }

    ~Slot() {
        if (stream) {
            if (in) cudaMemsetAsync(in, 0, input_bytes, stream);
            if (out) cudaMemsetAsync(out, 0, output_bytes, stream);
            cudaStreamSynchronize(stream);
        }
        wipe_host();
        for (auto graph : graphs) cudaGraphExecDestroy(graph);
        for (auto event : {start, uploaded, kernel_start, kernel_end, done, clean}) {
            if (event) cudaEventDestroy(event);
        }
        if (in) cudaFree(in);
        if (out) cudaFree(out);
        if (host_in) cudaFreeHost(host_in);
        if (host_out) cudaFreeHost(host_out);
        if (stream) cudaStreamDestroy(stream);
    }
};

}  // namespace

struct ReverseSplitBackend::State {
    State(const std::vector<unsigned>& sizes, ReverseLayout layout) : buckets(sizes) {
        const auto implementation = layout == ReverseLayout::packed ? X25519Implementation::ladder4_fast
                                                                    : X25519Implementation::ladder4_spread;
        if (buckets.empty() || buckets.front() != 1 || buckets.back() > 65535 ||
            !std::is_sorted(buckets.begin(), buckets.end()) ||
            std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end()) {
            throw std::invalid_argument("invalid reverse split buckets");
        }
        for (auto& slot : slots) {
            slot.allocate(buckets.back());
            for (const auto batch : buckets) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t executable = nullptr;
                require_cuda(cudaStreamBeginCapture(slot.stream, cudaStreamCaptureModeThreadLocal), "capture X25519");
                try {
                    require_cuda(cudaEventRecordWithFlags(slot.kernel_start, slot.stream, cudaEventRecordExternal),
                                 "record Graph X25519 start");
                    gpu_detail::launch_x25519_int32({
                        reinterpret_cast<const unsigned*>(slot.in), slot.in + sizeof(unsigned) + x25519_bytes,
                        slot.in + sizeof(unsigned), record_bytes, slot.out + guard_bytes,
                        slot.out + guard_bytes + x25519_bytes, slot.out + slot.flag_offset, record_bytes
                    }, batch, slot.stream, implementation);
                    require_cuda(cudaEventRecordWithFlags(slot.kernel_end, slot.stream, cudaEventRecordExternal),
                                 "record Graph X25519 end");
                    require_cuda(cudaStreamEndCapture(slot.stream, &graph), "finish X25519 capture");
                    require_cuda(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0), "instantiate X25519 Graph");
                    slot.graphs.push_back(executable);
                    executable = nullptr;
                } catch (...) {
                    if (!graph) cudaStreamEndCapture(slot.stream, &graph);
                    if (graph) cudaGraphDestroy(graph);
                    if (executable) cudaGraphExecDestroy(executable);
                    throw;
                }
                cudaGraphDestroy(graph);
                require_cuda(cudaGraphUpload(slot.graphs.back(), slot.stream), "upload X25519 Graph");
            }
            require_cuda(cudaStreamSynchronize(slot.stream), "complete X25519 initialization");
        }
    }

    Slot& slot(GpuRequest token, bool pending) {
        auto& entry = slots.at(token.slot);
        if (!token.generation || token.generation != entry.generation || token.request_id != entry.id ||
            pending != (entry.actual != 0)) {
            throw std::invalid_argument("stale reverse split generation");
        }
        return entry;
    }

    std::array<Slot, 2> slots;
    std::vector<unsigned> buckets;
};

bool X25519BatchOutput::accepted(std::size_t index) const {
    const std::array<unsigned char, x25519_bytes> zero{};
    return CRYPTO_memcmp(secrets.data() + index * x25519_bytes, zero.data(), zero.size()) != 0;
}

ReverseSplitBackend::ReverseSplitBackend(const std::vector<unsigned>& buckets, ReverseLayout layout)
    : state_(std::make_unique<State>(buckets, layout)) {}
ReverseSplitBackend::~ReverseSplitBackend() = default;

GpuRequest ReverseSplitBackend::submit(std::uint64_t id, const Bytes& peers) {
    return submit_impl(id, peers, nullptr);
}

GpuRequest ReverseSplitBackend::submit_impl(std::uint64_t id, const Bytes& peers, const unsigned char* test_scalars) {
    const auto count = peers.size() / x25519_bytes;
    auto& s = *state_;
    const auto bucket = std::lower_bound(s.buckets.begin(), s.buckets.end(), count);
    if (count == 0 || peers.size() % x25519_bytes != 0 || bucket == s.buckets.end()) {
        throw std::invalid_argument("invalid X25519 batch");
    }
    const auto free = std::find_if(s.slots.begin(), s.slots.end(), [](const Slot& slot) { return slot.actual == 0; });
    if (free == s.slots.end()) throw std::logic_error("no free reverse split slot");
    auto& slot = *free;
    const auto index = static_cast<std::size_t>(free - s.slots.begin());
    require_cuda(cudaEventSynchronize(slot.clean), "wait for reverse split wipe");
    SecretBytes fresh(test_scalars ? 0 : peers.size());
    if (!test_scalars) make_encapsulation_coins(fresh.data(), fresh.size());
    const auto* scalars = test_scalars ? test_scalars : fresh.data();
    slot.actual = static_cast<unsigned>(count);
    slot.id = id;
    ++slot.generation;
    slot.test = test_scalars != nullptr;
    try {
        std::memcpy(slot.host_in, &slot.actual, sizeof(slot.actual));
        for (std::size_t i = 0; i < count; ++i) {
            auto* record = slot.host_in + sizeof(unsigned) + i * record_bytes;
            std::memcpy(record, peers.data() + i * x25519_bytes, x25519_bytes);
            std::memcpy(record + x25519_bytes, scalars + i * x25519_bytes, x25519_bytes);
        }
        if (slot.test) require_cuda(cudaMemsetAsync(slot.out, 0xA5, slot.flag_offset, slot.stream), "poison X25519 output");
        require_cuda(cudaEventRecord(slot.start, slot.stream), "start reverse split upload");
        require_cuda(cudaMemcpyAsync(slot.in, slot.host_in, sizeof(unsigned) + count * record_bytes,
                                     cudaMemcpyHostToDevice, slot.stream), "upload X25519 records");
        require_cuda(cudaEventRecord(slot.uploaded, slot.stream), "end reverse split upload");
        require_cuda(cudaGraphLaunch(slot.graphs[static_cast<std::size_t>(bucket-s.buckets.begin())], slot.stream),
                     "launch X25519-only Graph");
        const auto offset = slot.test ? 0 : guard_bytes;
        const auto length = slot.test ? slot.flag_offset : count * record_bytes;
        require_cuda(cudaMemcpyAsync(slot.host_out + offset, slot.out + offset, length,
                                     cudaMemcpyDeviceToHost, slot.stream), "download X25519 records");
        require_cuda(cudaEventRecord(slot.done, slot.stream), "complete reverse split download");
        slot.wipe_device();
    } catch (...) {
        cudaStreamSynchronize(slot.stream);
        slot.wipe_host();
        try { slot.wipe_device(); slot.actual = 0; } catch (...) {}
        throw;
    }
    return {index, id, slot.generation};
}

GpuTransferTimes ReverseSplitBackend::wait(GpuRequest token, X25519BatchOutput& output) {
    auto& slot = state_->slot(token, true);
    if (output.public_keys.size() != slot.actual * x25519_bytes || output.secrets.size() != output.public_keys.size()) {
        throw std::invalid_argument("wrong X25519 output length");
    }
    require_cuda(cudaEventSynchronize(slot.done), "wait for X25519 outputs");
    const auto* first = slot.host_out + guard_bytes;
    const auto untouched = [](unsigned char value) { return value == 0xA5; };
    const bool guard_ok = !slot.test ||
        (std::all_of(static_cast<const unsigned char*>(slot.host_out), first, untouched) &&
         std::all_of(first + slot.actual * record_bytes, first + slot.flag_offset - guard_bytes, untouched));
    for (unsigned i = 0; i < slot.actual; ++i) {
        const auto* record = first + i * record_bytes;
        std::memcpy(output.public_keys.data() + i * x25519_bytes, record, x25519_bytes);
        std::memcpy(output.secrets.data() + i * x25519_bytes, record + x25519_bytes, x25519_bytes);
    }
    const Timer wipe;
    slot.wipe_host();
    slot.actual = 0;
    const auto cleanse = wipe.elapsed_ns() / 1000.0;
    if (!guard_ok) throw std::runtime_error("X25519 Graph overwrote a guard or padding");
    return {event_us(slot.start, slot.uploaded), event_us(slot.kernel_start, slot.kernel_end),
            event_us(slot.kernel_end, slot.done), event_us(slot.start, slot.done), cleanse};
}

bool ReverseSplitBackend::batch_ready(GpuRequest token) const { return ready(state_->slot(token, true).done); }
bool ReverseSplitBackend::cleanup_ready(GpuRequest token) const { return ready(state_->slot(token, false).clean); }

void ReverseSplitBackend::notify_batch(GpuRequest token, cudaHostFn_t callback, void* context) {
    auto& slot = state_->slot(token, true);
    require_cuda(cudaLaunchHostFunc(slot.stream, callback, context), "notify reverse split completion");
}

void ReverseSplitBackend::drain() {
    for (auto& slot : state_->slots) {
        require_cuda(cudaStreamSynchronize(slot.stream), "drain reverse split");
        slot.wipe_host();
        slot.actual = 0;
    }
}

bool ReverseSplitBackend::slot_is_clean(GpuRequest token) const {
    auto& slot = state_->slot(token, false);
    require_cuda(cudaEventSynchronize(slot.clean), "verify reverse split cleanup");
    const auto zero = [](unsigned char value) { return value == 0; };
    if (!std::all_of(slot.host_in, slot.host_in + slot.input_bytes, zero) ||
        !std::all_of(slot.host_out, slot.host_out + slot.flag_offset, zero)) return false;
    SecretBytes snapshot(slot.input_bytes + slot.output_bytes);
    require_cuda(cudaMemcpy(snapshot.data(), slot.in, slot.input_bytes, cudaMemcpyDeviceToHost), "verify X25519 input wipe");
    require_cuda(cudaMemcpy(snapshot.data() + slot.input_bytes, slot.out, slot.output_bytes, cudaMemcpyDeviceToHost),
                 "verify X25519 output wipe");
    return std::all_of(snapshot.data(), snapshot.data() + snapshot.size(), zero);
}

}  // namespace hykem
