#include "gpu_internal.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <algorithm>
#include <cstring>
#include <exception>

namespace hykem {
using namespace gpu_detail;
namespace {

constexpr auto group = Group::x25519_mlkem768;
constexpr unsigned char poison = 0xA5;
constexpr std::size_t guard_bytes = 32;

// Bases and per-item strides are aligned for both implementations.
struct Layout {
    explicit Layout(unsigned capacity)
        : coins(guard_bytes + capacity * mlkem768_ek_bytes),
          ct(coins + capacity * mlkem768_secret_bytes + guard_bytes),
          ss(ct + capacity * mlkem768_ct_bytes + 2 * guard_bytes),
          bytes(ss + capacity * mlkem768_secret_bytes + guard_bytes) {}

    KernelArgs bind(unsigned char* base, void* workspace) const {
        return {reinterpret_cast<unsigned*>(base), base + guard_bytes, base + coins,
                base + ct, base + ss, workspace};
    }

    std::size_t coins, ct, ss, bytes;
};

cudaGraphExec_t capture(cudaStream_t stream, KernelArgs args, unsigned bucket, GpuImplementation impl,
                         const cudaEvent_t* phase_events) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    require_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin bucket capture");
    try {
        if (impl == GpuImplementation::cuda_baseline) {
            launch_cuda_baseline(args, bucket, stream, phase_events,
                                 phase_events ? cudaEventRecordExternal : cudaEventRecordDefault);
        } else {
            launch_cupqc(args, bucket, stream);
        }
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph != nullptr) cudaGraphDestroy(graph);
        throw;
    }
    require_cuda(cudaStreamEndCapture(stream, &graph), "end bucket capture");
    const auto status = cudaGraphInstantiate(&executable, graph, 0);
    cudaGraphDestroy(graph);
    require_cuda(status, "instantiate bucket graph");
    return executable;
}

}  // namespace

struct GpuBackend::BatchState {
    struct BatchSlot {
        std::vector<cudaGraphExec_t> graphs;
        std::array<cudaEvent_t, cuda_stage_names.size()> stages{};
        bool has_phase_events = false;
        bool poisoned = false;
    };

    BatchState(GpuImplementation impl, const std::vector<unsigned>& sizes)
        : implementation(impl), buckets(sizes), layout(buckets.back()) {}

    ~BatchState() {
        for (auto& slot : slots) {
            for (auto graph : slot.graphs) if (graph != nullptr) cudaGraphExecDestroy(graph);
            for (auto event : slot.stages) if (event != nullptr) cudaEventDestroy(event);
        }
    }

    GpuImplementation implementation;
    std::vector<unsigned> buckets;
    Layout layout;
    std::array<BatchSlot, 2> slots;
};

GpuBackend::GpuBackend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
                       bool measure_kernel_stages) : memory_(HostMemory::pinned) {
    if (buckets.empty() || buckets.front() == 0 || buckets.back() > 65535 ||
        !std::is_sorted(buckets.begin(), buckets.end()) ||
        std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end()) {
        throw std::invalid_argument("CUDA Graph buckets must be positive, strictly increasing and at most 65535");
    }
    if (implementation != GpuImplementation::cuda_baseline && implementation != GpuImplementation::cupqc_async) {
        throw std::invalid_argument("unknown GPU ML-KEM implementation");
    }
    if (measure_kernel_stages && implementation != GpuImplementation::cuda_baseline) {
        throw std::invalid_argument("per-kernel CUDA events require cuda_baseline");
    }
    const auto stride = implementation == GpuImplementation::cuda_baseline
        ? cuda_workspace_stride() : cupqc_workspace_stride();
    try {
        batch_ = new BatchState(implementation, buckets);
        allocate_slots(batch_->layout.bytes);
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            auto& slot = slots_[index];
            auto& state = batch_->slots[index];
            slot.workspace_bytes = stride * buckets.back();
            if (slot.workspace_bytes > 0) {
                require_cuda(cudaMalloc(&slot.workspace, slot.workspace_bytes), "allocate ML-KEM workspace");
            }
            slot.cleanse();
            if (measure_kernel_stages) {
                for (auto& event : state.stages) require_cuda(cudaEventCreate(&event), "create kernel event");
            }
            const auto args = batch_->layout.bind(slot.device, slot.workspace);
            state.graphs.reserve(buckets.size());
            for (const auto bucket : buckets) {
                state.graphs.push_back(capture(slot.stream, args, bucket, implementation,
                                               measure_kernel_stages ? state.stages.data() : nullptr));
                require_cuda(cudaGraphUpload(state.graphs.back(), slot.stream), "upload bucket graph");
            }
            require_cuda(cudaStreamSynchronize(slot.stream), "await graph upload");
        }
    } catch (...) {
        release();
        throw;
    }
}

void GpuBackend::release_batches() noexcept {
    if (batch_ == nullptr) return;
    for (auto& slot : slots_) if (slot.stream != nullptr) cudaStreamSynchronize(slot.stream);
    delete batch_;
    batch_ = nullptr;
}

GpuRequest GpuBackend::submit_batch(std::uint64_t id, const unsigned char* ek, std::size_t ek_bytes,
                                   unsigned actual, GpuExecution execution) {
    return submit_batch_impl(id, ek, ek_bytes, actual, execution, nullptr);
}

GpuRequest GpuBackend::submit_batch_impl(std::uint64_t id, const unsigned char* ek, std::size_t ek_bytes,
                                        unsigned actual, GpuExecution execution, const unsigned char* test_coins) {
    const auto started = Clock::now();
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    if (ek == nullptr || actual == 0 || actual > batch_->buckets.back() ||
        ek_bytes != actual * mlkem768_ek_bytes ||
        (execution != GpuExecution::graph && execution != GpuExecution::eager)) {
        throw std::invalid_argument("invalid ML-KEM batch input");
    }
    for (unsigned i = 0; i < actual; ++i) {
        validate_kem_public_key(group, ek + i * mlkem768_ek_bytes, mlkem768_ek_bytes);
    }
    auto& slot = acquire(id);
    const auto index = static_cast<std::size_t>(&slot - slots_.data());
    auto& state = batch_->slots[index];
    const auto& layout = batch_->layout;
    auto* host = slot.host;
    auto* device = slot.device;
    const auto stream = slot.stream;
    const auto random_bytes = actual * mlkem768_secret_bytes;
    const auto ct_bytes = actual * mlkem768_ct_bytes;
    slot.started = started;
    slot.length = actual;
    state.poisoned = test_coins != nullptr;
    state.has_phase_events = state.stages.front() != nullptr;
    try {
        std::memcpy(host, &actual, sizeof(actual));
        std::memcpy(host + guard_bytes, ek, ek_bytes);
        if (state.poisoned) {
            std::memcpy(host + layout.coins, test_coins, random_bytes);
            require_cuda(cudaMemsetAsync(device + layout.ct - guard_bytes, poison,
                                         layout.bytes - layout.ct + guard_bytes, stream), "poison device outputs");
            // Fresh cudaMallocHost contents and prior outputs must not mask a missed transfer.
            std::memset(host + layout.ct - guard_bytes, poison ^ 0xff,
                        layout.bytes - layout.ct + guard_bytes);
        } else {
            make_encapsulation_coins(host + layout.coins, random_bytes);
        }
        const auto h2d = [&](std::size_t offset, std::size_t bytes) {
            require_cuda(cudaMemcpyAsync(device + offset, host + offset, bytes,
                                         cudaMemcpyHostToDevice, stream), "upload ML-KEM batch");
        };
        require_cuda(cudaEventRecord(slot.transfer_start, stream), "record H2D start");
        h2d(0, sizeof(actual));
        h2d(guard_bytes, ek_bytes);
        h2d(layout.coins, random_bytes);
        require_cuda(cudaEventRecord(slot.upload_complete, stream), "record H2D completion");

        if (execution == GpuExecution::graph) {
            const auto bucket = std::lower_bound(batch_->buckets.begin(), batch_->buckets.end(), actual);
            const auto graph = state.graphs[static_cast<std::size_t>(bucket - batch_->buckets.begin())];
            require_cuda(cudaGraphLaunch(graph, stream), "launch ML-KEM bucket graph");
        } else {
            const auto args = layout.bind(device, slot.workspace);
            if (batch_->implementation == GpuImplementation::cuda_baseline) {
                launch_cuda_baseline(args, actual, stream, state.has_phase_events ? state.stages.data() : nullptr);
            } else {
                launch_cupqc(args, actual, stream);
            }
        }

        require_cuda(cudaEventRecord(slot.launch_complete, stream), "record kernel completion");
        const auto d2h = [&](std::size_t offset, std::size_t bytes) {
            require_cuda(cudaMemcpyAsync(host + offset, device + offset, bytes,
                                         cudaMemcpyDeviceToHost, stream), "download ML-KEM batch");
        };
        d2h(layout.ct, ct_bytes);
        d2h(layout.ss, random_bytes);
        if (state.poisoned) {
            d2h(layout.ct - guard_bytes, guard_bytes);
            d2h(layout.ct + ct_bytes, layout.ss - layout.ct - ct_bytes);
            d2h(layout.ss + random_bytes, layout.bytes - layout.ss - random_bytes);
        }
        require_cuda(cudaEventRecord(slot.done_event, stream), "record D2H completion");
    } catch (...) {
        const auto error = std::current_exception();
        try { slot.cleanse(); } catch (...) { /* slot stays busy on a failed wipe */ }
        std::rethrow_exception(error);
    }
    return {index, id, slot.generation_id};
}

GpuBatchTimes GpuBackend::wait_batch(GpuRequest request, unsigned char* ct, std::size_t ct_bytes,
                                    unsigned char* ss, std::size_t ss_bytes) {
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    auto& slot = pending(request);
    const auto actual = slot.length;
    if (ct == nullptr || ct_bytes < actual * mlkem768_ct_bytes ||
        ss == nullptr || ss_bytes < actual * mlkem768_secret_bytes) {
        throw std::invalid_argument("insufficient ML-KEM batch output");
    }
    const auto& state = batch_->slots[request.slot];
    const auto& layout = batch_->layout;
    const auto* host = slot.host;
    GpuBatchTimes times{};
    try {
        require_cuda(cudaEventSynchronize(slot.done_event), "await ML-KEM batch");
        times.h2d_us = event_us(slot.transfer_start, slot.upload_complete);
        times.launch_us = event_us(slot.upload_complete, slot.launch_complete);
        times.d2h_us = event_us(slot.launch_complete, slot.done_event);
        if (state.has_phase_events) {
            auto previous = slot.upload_complete;
            for (std::size_t i = 0; i < state.stages.size(); ++i) {
                times.stages_us[i] = event_us(previous, state.stages[i]);
                previous = state.stages[i];
            }
        }
        if (state.poisoned) {
            const auto untouched = [&](std::size_t begin, std::size_t end) {
                return std::all_of(host + begin, host + end, [](auto b) { return b == poison; });
            };
            if (!untouched(layout.ct - guard_bytes, layout.ct) ||
                !untouched(layout.ct + actual * mlkem768_ct_bytes, layout.ss) ||
                !untouched(layout.ss + actual * mlkem768_secret_bytes, layout.bytes)) {
                throw std::runtime_error("ML-KEM kernel overwrote an output guard or a padded item");
            }
        }
        std::memcpy(ct, host + layout.ct, actual * mlkem768_ct_bytes);
        std::memcpy(ss, host + layout.ss, actual * mlkem768_secret_bytes);
    } catch (...) {
        const auto error = std::current_exception();
        try { slot.cleanse(); } catch (...) { /* slot stays busy on a failed wipe */ }
        std::rethrow_exception(error);
    }
    const auto wipe_start = Clock::now();
    slot.cleanse();
    times.wall_us = microseconds(wipe_start - slot.started);
    times.cleanse_us = microseconds(Clock::now() - wipe_start);
    return times;
}

}  // namespace hykem
