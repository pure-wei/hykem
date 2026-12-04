#include "gpu_internal.hpp"
#include "mlkem_batch_validation.hpp"
#include "x25519_cuda.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string_view>

namespace hykem {
using namespace gpu_detail;
namespace {

constexpr auto group = Group::x25519_mlkem768;
constexpr unsigned char poison = 0xA5;
constexpr std::size_t guard_bytes = 32;

// Compact transport uses a record per request so active tail batches are
// contiguous in both directions. Graph bindings and strides stay fixed.
constexpr auto split_input_stride = mlkem768_ek_bytes + mlkem768_secret_bytes;
constexpr auto split_output_stride = mlkem768_ct_bytes + mlkem768_secret_bytes;
static_assert(sizeof(FullGpuResult) == 1216);
static_assert(offsetof(FullGpuResult, kem_secret) == mlkem768_ct_bytes);

struct BatchLayout {
    BatchLayout(unsigned count, bool compact, bool full)
        : capacity(count), compact(compact), full(full),
          wire_stride(mlkem768_ek_bytes + (full ? x25519_bytes : 0)),
          entropy_stride(mlkem768_secret_bytes + (full ? x25519_bytes : 0)),
          input_stride(wire_stride + entropy_stride),
          output_stride(full ? sizeof(FullGpuResult) : split_output_stride),
          coins(compact ? guard_bytes + mlkem768_ek_bytes : guard_bytes + count * mlkem768_ek_bytes),
          ct(2 * guard_bytes + count * input_stride),
          ss(compact ? ct + mlkem768_ct_bytes : ct + count * mlkem768_ct_bytes + 2 * guard_bytes),
          bytes(compact ? ct + count * output_stride + guard_bytes
                        : ss + count * mlkem768_secret_bytes + guard_bytes) {}

    KernelArgs bind(unsigned char* base, void* workspace) const {
        KernelArgs args{reinterpret_cast<unsigned*>(base), base + guard_bytes, base + coins,
                        base + ct, base + ss, workspace};
        args.capacity = capacity;
        if (compact) {
            args.key_stride = args.coin_stride = input_stride;
            args.ct_stride = args.ss_stride = output_stride;
        }
        return args;
    }

    X25519Args bind_x25519(unsigned char* base) const {
        auto* first = base + ct;
        return {reinterpret_cast<unsigned*>(base), base + guard_bytes + split_input_stride + x25519_bytes,
                base + guard_bytes + split_input_stride, input_stride,
                first + offsetof(FullGpuResult, server_ecdhe_pub),
                first + offsetof(FullGpuResult, ecdhe_secret), first + offsetof(FullGpuResult, ecdhe_ok),
                output_stride};
    }

    unsigned capacity;
    bool compact, full;
    std::size_t wire_stride, entropy_stride, input_stride, output_stride;
    std::size_t coins, ct, ss, bytes;
};

void launch_batch(GpuImplementation impl, KernelArgs args, unsigned grid, cudaStream_t stream,
                  const cudaEvent_t* phase_events, unsigned flags = cudaEventRecordDefault) {
    if (uses_warp_sampling(impl)) {
        launch_cuda_v2(impl, args, grid, stream, phase_events, flags);
    } else if (impl == GpuImplementation::cupqc_async) {
        launch_cupqc(args, grid, stream);
    } else {
        launch_cuda_baseline(args, grid, stream, phase_events, flags);
    }
}

struct FullGraph {
    cudaStream_t stream = nullptr;
    cudaEvent_t fork = nullptr, join = nullptr;
    cudaEvent_t x_start = nullptr, x_end = nullptr, kem_start = nullptr, kem_end = nullptr;

    void allocate(bool time_branches) {
        require_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create X25519 capture stream");
        for (auto* event : {&fork, &join}) {
            require_cuda(cudaEventCreateWithFlags(event, cudaEventDisableTiming), "create Graph dependency event");
        }
        if (!time_branches) return;
        for (auto* event : {&x_start, &x_end, &kem_start, &kem_end}) {
            require_cuda(cudaEventCreate(event), "create Graph branch timing event");
        }
    }

    ~FullGraph() {
        for (auto event : {fork, join, x_start, x_end, kem_start, kem_end}) {
            if (event) cudaEventDestroy(event);
        }
        if (stream) cudaStreamDestroy(stream);
    }
};

cudaGraphExec_t capture(cudaStream_t stream, KernelArgs args, unsigned bucket, GpuImplementation impl,
                         const cudaEvent_t* phase_events, cudaEvent_t start, cudaEvent_t end,
                         const FullGraph& full, X25519Args xargs, X25519Implementation x25519) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    require_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin bucket capture");
    const auto record = [](cudaEvent_t event, cudaStream_t on, const char* label) {
        if (event) require_cuda(cudaEventRecordWithFlags(event, on, cudaEventRecordExternal), label);
    };
    try {
        record(start, stream, "capture kernel start");
        if (full.stream) {
            require_cuda(cudaEventRecord(full.fork, stream), "fork bucket Graph");
            require_cuda(cudaStreamWaitEvent(full.stream, full.fork, 0), "fork X25519 stream");
            record(full.x_start, full.stream, "start X25519 branch");
            launch_x25519(xargs, bucket, full.stream, x25519);
            record(full.x_end, full.stream, "end X25519 branch");
            require_cuda(cudaEventRecord(full.join, full.stream), "signal X25519 completion");
            record(full.kem_start, stream, "start ML-KEM branch");
        }
        launch_batch(impl, args, bucket, stream, phase_events, cudaEventRecordExternal);
        if (full.stream) {
            record(full.kem_end, stream, "end ML-KEM branch");
            require_cuda(cudaStreamWaitEvent(stream, full.join, 0), "join X25519 branch");
        }
        record(end, stream, "capture kernel end");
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
        FullGraph full;
        std::vector<cudaGraphExec_t> graphs;
        std::array<cudaEvent_t, cuda_stage_names.size()> stages{};
        bool has_phase_events = false;
        bool poisoned = false;
        bool graph = false;
        double validation_us = 0;
        double pack_us = 0;
        double reuse_wait_us = 0;
    };

    BatchState(GpuImplementation impl, const std::vector<unsigned>& sizes, GpuOffloadMode mode)
        : implementation(impl), buckets(sizes),
          layout(buckets.back(), uses_compact_transport(impl), mode == GpuOffloadMode::full_hybrid) {}

    ~BatchState() {
        for (auto& slot : slots) {
            for (auto graph : slot.graphs) if (graph != nullptr) cudaGraphExecDestroy(graph);
            for (auto event : slot.stages) if (event != nullptr) cudaEventDestroy(event);
        }
    }

    GpuImplementation implementation;
    std::vector<unsigned> buckets;
    BatchLayout layout;
    std::array<BatchSlot, 2> slots;
};

GpuBackend::GpuBackend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
                       bool measure_kernel_stages, GpuOffloadMode mode, bool measure_graph_branches,
                       X25519Implementation x25519)
    : memory_(HostMemory::pinned) {
    if (buckets.empty() || buckets.front() == 0 || buckets.back() > 65535 ||
        !std::is_sorted(buckets.begin(), buckets.end()) ||
        std::adjacent_find(buckets.begin(), buckets.end()) != buckets.end()) {
        throw std::invalid_argument("CUDA Graph buckets must be positive, strictly increasing and at most 65535");
    }
    if (std::string_view(gpu_implementation_name(implementation)) == "unknown") {
        throw std::invalid_argument("unknown GPU ML-KEM implementation");
    }
    if (measure_kernel_stages && implementation == GpuImplementation::cupqc_async) {
        throw std::invalid_argument("per-kernel CUDA events require a native CUDA backend");
    }
    if (mode == GpuOffloadMode::full_hybrid && implementation != GpuImplementation::cuda_v2) {
        throw std::invalid_argument("full GPU offload requires cuda_v2");
    }
    const auto stride = implementation == GpuImplementation::cupqc_async
        ? cupqc_workspace_stride() : cuda_workspace_stride();
    try {
        batch_ = new BatchState(implementation, buckets, mode);
        allocate_slots(batch_->layout.bytes, batch_->layout.compact);
        for (std::size_t index = 0; index < slots_.size(); ++index) {
            auto& slot = slots_[index];
            auto& state = batch_->slots[index];
            slot.workspace_bytes = uses_warp_sampling(implementation)
                ? cuda_v2_workspace_bytes(implementation, buckets.back()) : stride * buckets.back();
            if (slot.workspace_bytes > 0) {
                require_cuda(cudaMalloc(&slot.workspace, slot.workspace_bytes), "allocate ML-KEM workspace");
            }
            slot.cleanse();
            require_cuda(cudaEventCreate(&slot.kernel_start), "create in-Graph start event");
            require_cuda(cudaEventCreate(&slot.kernel_end), "create in-Graph end event");
            if (measure_kernel_stages) {
                for (std::size_t i = 0; i < gpu_stage_count(implementation); ++i) {
                    require_cuda(cudaEventCreate(&state.stages[i]), "create kernel event");
                }
            }
            const auto args = batch_->layout.bind(slot.device, slot.workspace);
            const bool full = batch_->layout.full;
            if (full) state.full.allocate(measure_graph_branches || measure_kernel_stages);
            const auto xargs = full ? batch_->layout.bind_x25519(slot.device) : X25519Args{};
            state.graphs.reserve(buckets.size());
            for (const auto bucket : buckets) {
                state.graphs.push_back(capture(slot.stream, args, bucket, implementation,
                                               measure_kernel_stages ? state.stages.data() : nullptr,
                                               slot.kernel_start, slot.kernel_end, state.full, xargs, x25519));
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
    if (offload_mode() == GpuOffloadMode::full_hybrid) {
        throw std::logic_error("use submit_full_batch for a full GPU backend");
    }
    return submit_batch_impl(id, ek, ek_bytes, actual, execution, nullptr);
}

FullGpuOutputs::~FullGpuOutputs() {
    if (!records_.empty()) OPENSSL_cleanse(records_.data(), records_.size() * sizeof(FullGpuResult));
}

void FullGpuOutputs::cleanse_secrets(std::size_t i) noexcept {
    auto& result = records_[i];
    OPENSSL_cleanse(result.kem_secret.data(), result.kem_secret.size());
    OPENSSL_cleanse(result.ecdhe_secret.data(), result.ecdhe_secret.size());
}

GpuOffloadMode GpuBackend::offload_mode() const {
    return batch_ && batch_->layout.full ? GpuOffloadMode::full_hybrid : GpuOffloadMode::split_mlkem;
}

GpuRequest GpuBackend::submit_full_batch(std::uint64_t id, const unsigned char* shares, std::size_t bytes,
                                        unsigned actual) {
    if (offload_mode() != GpuOffloadMode::full_hybrid) {
        throw std::logic_error("construct a full GPU backend first");
    }
    return submit_batch_impl(id, shares, bytes, actual, GpuExecution::graph, nullptr);
}

GpuRequest GpuBackend::submit_batch_impl(std::uint64_t id, const unsigned char* ek, std::size_t ek_bytes,
                                        unsigned actual, GpuExecution execution, const unsigned char* test_coins) {
    const auto started = Clock::now();
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    const auto& layout = batch_->layout;
    if (ek == nullptr || actual == 0 || actual > batch_->buckets.back() ||
        ek_bytes != actual * layout.wire_stride || (layout.full && execution != GpuExecution::graph) ||
        (execution != GpuExecution::graph && execution != GpuExecution::eager)) {
        throw std::invalid_argument("invalid ML-KEM batch input");
    }
    const auto validate_start = Clock::now();
    if (batch_->implementation >= GpuImplementation::cuda_v2_validate) {
        validate_mlkem768_batch(ek, actual, layout.wire_stride);
    } else {
        for (unsigned i = 0; i < actual; ++i) {
            validate_kem_public_key(group, ek + i * mlkem768_ek_bytes, mlkem768_ek_bytes);
        }
    }
    const auto validated = Clock::now();
    auto& slot = acquire(id);
    const auto acquired = Clock::now();
    const auto index = static_cast<std::size_t>(&slot - slots_.data());
    auto& state = batch_->slots[index];
    auto* host = slot.host;
    auto* device = slot.device;
    const auto stream = slot.stream;
    const auto random_bytes = actual * layout.entropy_stride;
    const auto ct_bytes = actual * mlkem768_ct_bytes;
    slot.started = started;
    slot.length = actual;
    state.poisoned = test_coins != nullptr;
    state.graph = execution == GpuExecution::graph;
    state.validation_us = microseconds(validated - validate_start);
    state.reuse_wait_us = microseconds(acquired - validated);
    state.has_phase_events = state.stages.front() != nullptr;
    try {
        std::memcpy(host, &actual, sizeof(actual));
        if (layout.compact) {
            // The output area has no consumers yet. Use it for the contiguous
            // RNG call, transpose coins into upload records, then erase it.
            auto* random = host + layout.ct;
            if (state.poisoned) std::memcpy(random, test_coins, random_bytes);
            else make_encapsulation_coins(random, random_bytes);
            const auto pack_start = Clock::now();
            for (unsigned i = 0; i < actual; ++i) {
                auto* record = host + guard_bytes + i * layout.input_stride;
                const auto* key = ek + i * layout.wire_stride;
                const auto* entropy = random + i * layout.entropy_stride;
                std::memcpy(record, key, mlkem768_ek_bytes);
                std::memcpy(record + mlkem768_ek_bytes, entropy, mlkem768_secret_bytes);
                if (layout.full) {
                    std::memcpy(record + split_input_stride, key + mlkem768_ek_bytes, x25519_bytes);
                    std::memcpy(record + split_input_stride + x25519_bytes, entropy + mlkem768_secret_bytes,
                                x25519_bytes);
                }
            }
            OPENSSL_cleanse(random, random_bytes);
            state.pack_us = microseconds(Clock::now() - pack_start);
        } else {
            const auto pack_start = Clock::now();
            std::memcpy(host + guard_bytes, ek, ek_bytes);
            state.pack_us = microseconds(Clock::now() - pack_start);
            if (state.poisoned) std::memcpy(host + layout.coins, test_coins, random_bytes);
            else make_encapsulation_coins(host + layout.coins, random_bytes);
        }
        if (state.poisoned) {
            require_cuda(cudaMemsetAsync(device + layout.ct - guard_bytes, poison,
                                         layout.bytes - layout.ct + guard_bytes, stream), "poison device outputs");
            std::memset(host + layout.ct - guard_bytes, poison ^ 0xff,
                        layout.bytes - layout.ct + guard_bytes);
        }
        const auto h2d = [&](std::size_t offset, std::size_t bytes) {
            require_cuda(cudaMemcpyAsync(device + offset, host + offset, bytes,
                                         cudaMemcpyHostToDevice, stream), "upload ML-KEM batch");
        };
        require_cuda(cudaEventRecord(slot.transfer_start, stream), "record H2D start");
        if (layout.compact) {
            h2d(0, guard_bytes + actual * layout.input_stride);
        } else {
            h2d(0, sizeof(actual));
            h2d(guard_bytes, ek_bytes);
            h2d(layout.coins, random_bytes);
        }
        require_cuda(cudaEventRecord(slot.upload_complete, stream), "record H2D completion");

        if (execution == GpuExecution::graph) {
            const auto bucket = std::lower_bound(batch_->buckets.begin(), batch_->buckets.end(), actual);
            const auto graph = state.graphs[static_cast<std::size_t>(bucket - batch_->buckets.begin())];
            require_cuda(cudaGraphLaunch(graph, stream), "launch ML-KEM bucket graph");
        } else {
            const auto args = layout.bind(device, slot.workspace);
            launch_batch(batch_->implementation, args, actual, stream,
                         state.has_phase_events ? state.stages.data() : nullptr);
        }

        require_cuda(cudaEventRecord(slot.launch_complete, stream), "record kernel completion");
        const auto d2h = [&](std::size_t offset, std::size_t bytes) {
            require_cuda(cudaMemcpyAsync(host + offset, device + offset, bytes,
                                         cudaMemcpyDeviceToHost, stream), "download ML-KEM batch");
        };
        if (layout.compact) {
            if (state.poisoned) d2h(layout.ct - guard_bytes, layout.bytes - layout.ct + guard_bytes);
            else d2h(layout.ct, actual * layout.output_stride);
        } else {
            d2h(layout.ct, ct_bytes);
            d2h(layout.ss, random_bytes);
            if (state.poisoned) {
                d2h(layout.ct - guard_bytes, guard_bytes);
                d2h(layout.ct + ct_bytes, layout.ss - layout.ct - ct_bytes);
                d2h(layout.ss + random_bytes, layout.bytes - layout.ss - random_bytes);
            }
        }
        require_cuda(cudaEventRecord(slot.done_event, stream), "record D2H completion");
        if (layout.compact) {
            if (slot.workspace != nullptr) {
                require_cuda(cudaMemsetAsync(slot.workspace, 0, slot.workspace_bytes, stream), "enqueue workspace wipe");
            }
            require_cuda(cudaMemsetAsync(slot.device, 0, slot.capacity, stream), "enqueue device slot wipe");
            require_cuda(cudaEventRecord(slot.clean_event, stream), "record device slot wipe");
            slot.clean_pending = true;
        }
    } catch (...) {
        const auto error = std::current_exception();
        try { slot.cleanse(); } catch (...) { /* slot stays busy on a failed wipe */ }
        std::rethrow_exception(error);
    }
    return {index, id, slot.generation_id};
}

GpuBatchTimes GpuBackend::wait_batch(GpuRequest request, unsigned char* ct, std::size_t ct_bytes,
                                    unsigned char* ss, std::size_t ss_bytes) {
    return wait_batch_impl(request, ct, ct_bytes, ss, ss_bytes, nullptr);
}

GpuBatchTimes GpuBackend::wait_full_batch(GpuRequest request, FullGpuOutputs& outputs) {
    return wait_batch_impl(request, nullptr, 0, nullptr, 0, &outputs);
}

GpuBatchTimes GpuBackend::wait_batch_impl(GpuRequest request, unsigned char* ct, std::size_t ct_bytes,
                                         unsigned char* ss, std::size_t ss_bytes, FullGpuOutputs* full) {
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    auto& slot = pending(request);
    const auto actual = slot.length;
    if (batch_->layout.full != (full != nullptr) ||
        (full ? full->records_.size() != actual :
            !ct || ct_bytes < actual * mlkem768_ct_bytes || !ss || ss_bytes < actual * mlkem768_secret_bytes)) {
        throw std::invalid_argument("invalid GPU batch output");
    }
    const auto& state = batch_->slots[request.slot];
    const auto& layout = batch_->layout;
    const auto* host = slot.host;
    GpuBatchTimes times{};
    try {
        require_cuda(cudaEventSynchronize(slot.done_event), "await ML-KEM batch");
        times.h2d_us = event_us(slot.transfer_start, slot.upload_complete);
        times.launch_outer_us = event_us(slot.upload_complete, slot.launch_complete);
        times.launch_us = times.launch_outer_us;
        if (state.graph) {
            times.launch_us = event_us(slot.kernel_start, slot.kernel_end);
            times.graph_front_us = event_us(slot.upload_complete, slot.kernel_start);
            times.graph_tail_us = event_us(slot.kernel_end, slot.launch_complete);
        }
        times.d2h_us = event_us(slot.launch_complete, slot.done_event);
        if (state.full.x_start) {
            times.x25519_us = event_us(state.full.x_start, state.full.x_end);
            times.mlkem_us = event_us(state.full.kem_start, state.full.kem_end);
            const auto x_start = event_us(slot.kernel_start, state.full.x_start);
            const auto kem_start = event_us(slot.kernel_start, state.full.kem_start);
            times.branch_overlap_us = std::max(0.0, std::min(x_start + times.x25519_us, kem_start + times.mlkem_us) -
                                                    std::max(x_start, kem_start));
        }
        if (state.has_phase_events) {
            auto previous = layout.full ? state.full.kem_start : (state.graph ? slot.kernel_start : slot.upload_complete);
            for (std::size_t i = 0; i < gpu_stage_count(batch_->implementation); ++i) {
                times.stages_us[i] = event_us(previous, state.stages[i]);
                previous = state.stages[i];
            }
        }
        if (state.poisoned) {
            const auto untouched = [&](std::size_t begin, std::size_t end) {
                return std::all_of(host + begin, host + end, [](auto b) { return b == poison; });
            };
            const bool tail_clean = layout.compact
                ? untouched(layout.ct + actual * layout.output_stride, layout.bytes)
                : untouched(layout.ct + actual * mlkem768_ct_bytes, layout.ss) &&
                  untouched(layout.ss + actual * mlkem768_secret_bytes, layout.bytes);
            if (!untouched(layout.ct - guard_bytes, layout.ct) || !tail_clean) {
                throw std::runtime_error("GPU kernel overwrote an output guard or a padded item");
            }
            if (layout.full) {
                for (std::size_t i = 0; i < actual; ++i) {
                    const auto record = layout.ct + i * layout.output_stride;
                    if (!untouched(record + offsetof(FullGpuResult, reserved), record + layout.output_stride)) {
                        throw std::runtime_error("GPU kernel overwrote reserved output bytes");
                    }
                }
            }
        }
        const auto unpack_start = Clock::now();
        if (full) {
            std::memcpy(full->records_.data(), host + layout.ct, actual * layout.output_stride);
        } else if (layout.compact) {
            for (std::size_t i = 0; i < actual; ++i) {
                const auto* record = host + layout.ct + i * layout.output_stride;
                std::memcpy(ct + i * mlkem768_ct_bytes, record, mlkem768_ct_bytes);
                std::memcpy(ss + i * mlkem768_secret_bytes, record + mlkem768_ct_bytes, mlkem768_secret_bytes);
            }
        } else {
            std::memcpy(ct, host + layout.ct, actual * mlkem768_ct_bytes);
            std::memcpy(ss, host + layout.ss, actual * mlkem768_secret_bytes);
        }
        times.pack_us = state.pack_us + microseconds(Clock::now() - unpack_start);
    } catch (...) {
        const auto error = std::current_exception();
        try { slot.cleanse(); } catch (...) { /* slot stays busy on a failed wipe */ }
        std::rethrow_exception(error);
    }
    const auto wipe_start = Clock::now();
    if (layout.compact) slot.cleanse_host();
    else slot.cleanse();
    times.validation_us = state.validation_us;
    times.reuse_wait_us = state.reuse_wait_us;
    times.wall_us = microseconds(wipe_start - slot.started);
    times.cleanse_us = microseconds(Clock::now() - wipe_start);
    return times;
}

bool GpuBackend::batch_ready(GpuRequest request) const {
    if (!batch_) throw std::logic_error("construct a batch GPU backend first");
    const auto status = cudaEventQuery(pending(request).done_event);
    if (status == cudaErrorNotReady) return false;
    require_cuda(status, "poll batch completion");
    return true;
}

bool GpuBackend::cleanup_ready(GpuRequest request) const {
    const auto& slot = completed_slot(request);
    if (!slot.clean_pending) return true;
    const auto status = cudaEventQuery(slot.clean_event);
    if (status == cudaErrorNotReady) return false;
    require_cuda(status, "poll batch cleanup");
    return true;
}

}  // namespace hykem
