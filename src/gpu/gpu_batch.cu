#include "gpu_internal.hpp"
#include "mlkem_batch_validation.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <string_view>

namespace hykem {
using namespace gpu_detail;
namespace {

constexpr unsigned char poison = 0xA5;
constexpr std::size_t guard_bytes = 32;

// Compact transport uses a record per request so active tail batches are
// contiguous in both directions. Graph bindings and strides stay fixed.
struct BatchLayout {
    BatchLayout(unsigned count, bool compact, const GroupSpec& parameters)
        : capacity(count), compact(compact),
          key_bytes(parameters.kem_public_bytes), ciphertext_bytes(parameters.kem_ciphertext_bytes),
          input_stride(key_bytes + mlkem_secret_bytes), output_stride(ciphertext_bytes + mlkem_secret_bytes),
          coins(compact ? guard_bytes + key_bytes : guard_bytes + count * key_bytes),
          ct(2 * guard_bytes + count * input_stride),
          ss(compact ? ct + ciphertext_bytes : ct + count * ciphertext_bytes + 2 * guard_bytes),
          bytes(compact ? ct + count * output_stride + guard_bytes
                        : ss + count * mlkem_secret_bytes + guard_bytes) {}

    KernelArgs bind(unsigned char* base, void* workspace) const {
        KernelArgs args{reinterpret_cast<unsigned*>(base), base + guard_bytes, base + coins,
                        base + ct, base + ss, workspace};
        args.capacity = capacity;
        args.key_stride = compact ? input_stride : key_bytes;
        args.coin_stride = compact ? input_stride : mlkem_secret_bytes;
        args.ct_stride = compact ? output_stride : ciphertext_bytes;
        args.ss_stride = compact ? output_stride : mlkem_secret_bytes;
        return args;
    }

    unsigned capacity;
    bool compact;
    std::size_t key_bytes, ciphertext_bytes, input_stride, output_stride;
    std::size_t coins, ct, ss, bytes;
};

void launch_batch(GpuImplementation impl, Group group, KernelArgs args, unsigned grid, cudaStream_t stream,
                  const cudaEvent_t* phase_events, unsigned flags = cudaEventRecordDefault) {
    if (uses_warp_sampling(impl)) {
        launch_cuda_v2(impl, group, args, grid, stream, phase_events, flags);
    } else if (impl == GpuImplementation::cupqc_async) {
        launch_cupqc(group, args, grid, stream);
    } else {
        launch_cuda_baseline(args, grid, stream, phase_events, flags);
    }
}

cudaGraphExec_t capture(cudaStream_t stream, KernelArgs args, unsigned bucket, GpuImplementation impl, Group group,
                         const cudaEvent_t* phase_events, cudaEvent_t start, cudaEvent_t end) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    require_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin bucket capture");
    try {
        require_cuda(cudaEventRecordWithFlags(start, stream, cudaEventRecordExternal), "capture kernel start");
        launch_batch(impl, group, args, bucket, stream, phase_events, cudaEventRecordExternal);
        require_cuda(cudaEventRecordWithFlags(end, stream, cudaEventRecordExternal), "capture kernel end");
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
        bool graph = false;
        double validation_us = 0;
        double pack_us = 0;
        double reuse_wait_us = 0;
    };

    BatchState(GpuImplementation impl, const std::vector<unsigned>& sizes, Group group, const GroupSpec& parameters)
        : implementation(impl), group(group), buckets(sizes),
          layout(buckets.back(), uses_compact_transport(impl), parameters) {}

    ~BatchState() {
        for (auto& slot : slots) {
            for (auto graph : slot.graphs) if (graph != nullptr) cudaGraphExecDestroy(graph);
            for (auto event : slot.stages) if (event != nullptr) cudaEventDestroy(event);
        }
    }

    GpuImplementation implementation;
    Group group;
    std::vector<unsigned> buckets;
    BatchLayout layout;
    std::array<BatchSlot, 2> slots;
};

GpuBackend::GpuBackend(GpuImplementation implementation, const std::vector<unsigned>& buckets,
                       bool measure_kernel_stages, Group group, bool eager_only)
    : memory_(HostMemory::pinned), slot_count_(eager_only ? 1 : slots_.size()) {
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
    const auto& parameters = spec(group);
    if (group == Group::p384_mlkem1024 && implementation != GpuImplementation::cuda_v2 &&
        implementation != GpuImplementation::cuda_v2_legacy &&
        implementation != GpuImplementation::cupqc_async) {
        throw std::invalid_argument("ML-KEM-1024 requires cuda_v2 or cuPQC-PK");
    }
    const auto workspace_bytes = uses_warp_sampling(implementation)
        ? cuda_v2_workspace_bytes(implementation, group, buckets.back())
        : buckets.back() * (implementation == GpuImplementation::cupqc_async
                                ? cupqc_workspace_stride(group) : cuda_workspace_stride());
    try {
        batch_ = new BatchState(implementation, buckets, group, parameters);
        allocate_slots(batch_->layout.bytes, batch_->layout.compact);
        for (std::size_t index = 0; index < slot_count_; ++index) {
            auto& slot = slots_[index];
            auto& state = batch_->slots[index];
            slot.workspace_bytes = workspace_bytes;
            if (slot.workspace_bytes > 0) {
                require_cuda(cudaMalloc(&slot.workspace, slot.workspace_bytes), "allocate ML-KEM workspace");
            }
            slot.cleanse();
            if (measure_kernel_stages) {
                for (std::size_t i = 0; i < gpu_stage_count(implementation); ++i) {
                    require_cuda(cudaEventCreate(&state.stages[i]), "create kernel event");
                }
            }
            if (eager_only) continue;
            require_cuda(cudaEventCreate(&slot.kernel_start), "create in-Graph start event");
            require_cuda(cudaEventCreate(&slot.kernel_end), "create in-Graph end event");
            const auto args = batch_->layout.bind(slot.device, slot.workspace);
            state.graphs.reserve(buckets.size());
            for (const auto bucket : buckets) {
                state.graphs.push_back(capture(slot.stream, args, bucket, implementation, group,
                                               measure_kernel_stages ? state.stages.data() : nullptr,
                                               slot.kernel_start, slot.kernel_end));
                require_cuda(cudaGraphUpload(state.graphs.back(), slot.stream), "upload bucket graph");
            }
            require_cuda(cudaStreamSynchronize(slot.stream), "await graph upload");
        }
    } catch (...) {
        release();
        throw;
    }
}

Group GpuBackend::group() const {
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    return batch_->group;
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
    const auto& layout = batch_->layout;
    if (ek == nullptr || actual == 0 || actual > batch_->buckets.back() ||
        ek_bytes != actual * layout.key_bytes ||
        (execution == GpuExecution::graph && batch_->slots.front().graphs.empty()) ||
        (execution != GpuExecution::graph && execution != GpuExecution::eager)) {
        throw std::invalid_argument("invalid ML-KEM batch input");
    }
    const auto validate_start = Clock::now();
    if (batch_->implementation == GpuImplementation::cupqc_async ||
        batch_->implementation >= GpuImplementation::cuda_v2_validate) {
        validate_mlkem_batch(batch_->group, ek, actual);
    } else {
        for (unsigned i = 0; i < actual; ++i) {
            validate_kem_public_key(batch_->group, ek + i * layout.key_bytes, layout.key_bytes);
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
    const auto random_bytes = actual * mlkem_secret_bytes;
    const auto ct_bytes = actual * layout.ciphertext_bytes;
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
                std::memcpy(record, ek + i * layout.key_bytes, layout.key_bytes);
                std::memcpy(record + layout.key_bytes, random + i * mlkem_secret_bytes, mlkem_secret_bytes);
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
            launch_batch(batch_->implementation, batch_->group, args, actual, stream,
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
    if (batch_ == nullptr) throw std::logic_error("construct a batch GPU backend first");
    auto& slot = pending(request);
    const auto actual = slot.length;
    const auto& layout = batch_->layout;
    const auto active_ct_bytes = actual * layout.ciphertext_bytes;
    const auto active_ss_bytes = actual * mlkem_secret_bytes;
    if (ct == nullptr || ct_bytes < active_ct_bytes || ss == nullptr || ss_bytes < active_ss_bytes) {
        throw std::invalid_argument("insufficient ML-KEM batch output");
    }
    const auto& state = batch_->slots[request.slot];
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
        if (state.has_phase_events) {
            auto previous = state.graph ? slot.kernel_start : slot.upload_complete;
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
                : untouched(layout.ct + active_ct_bytes, layout.ss) &&
                  untouched(layout.ss + active_ss_bytes, layout.bytes);
            if (!untouched(layout.ct - guard_bytes, layout.ct) || !tail_clean) {
                throw std::runtime_error("ML-KEM kernel overwrote an output guard or a padded item");
            }
        }
        const auto unpack_start = Clock::now();
        if (layout.compact) {
            for (std::size_t i = 0; i < actual; ++i) {
                const auto* record = host + layout.ct + i * layout.output_stride;
                std::memcpy(ct + i * layout.ciphertext_bytes, record, layout.ciphertext_bytes);
                std::memcpy(ss + i * mlkem_secret_bytes, record + layout.ciphertext_bytes, mlkem_secret_bytes);
            }
        } else {
            std::memcpy(ct, host + layout.ct, active_ct_bytes);
            std::memcpy(ss, host + layout.ss, active_ss_bytes);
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

void GpuBackend::notify_batch(GpuRequest request, cudaHostFn_t function, void* context) {
    require_cuda(cudaLaunchHostFunc(pending(request).stream, function, context), "enqueue ML-KEM batch notification");
}

void GpuBackend::drain_notifications() {
    cudaError_t error = cudaSuccess;
    for (auto& slot : slots_) {
        if (slot.stream == nullptr) continue;
        const auto status = cudaStreamSynchronize(slot.stream);
        if (status != cudaSuccess) error = status;
    }
    require_cuda(error, "drain ML-KEM batch notifications");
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

std::size_t GpuBackend::workspace_bytes_per_request() const noexcept {
    return batch_ ? slots_[0].workspace_bytes / batch_->buckets.back() : 0;
}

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
        GpuBackend backend(GpuImplementation::cupqc_async, {1}, false, group);
        const auto batch = backend.submit_batch(0, public_key, public_key_bytes, 1, GpuExecution::eager);
        backend.wait_batch(batch, ciphertext, ciphertext_bytes, shared_secret.data(), shared_secret.size());
    } catch (...) {
        OPENSSL_cleanse(shared_secret.data(), shared_secret.size());
        throw;
    }
#else
    throw std::logic_error("GPU ML-KEM requires the cuPQC-PK SDK");
#endif
}

}  // namespace hykem
