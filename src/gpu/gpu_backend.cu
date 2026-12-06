#include "gpu_internal.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

namespace hykem {
using namespace gpu_detail;
namespace {

__global__ void empty_kernel() {}

}  // namespace

void SlotBuffer::cleanse() {
    if (workspace != nullptr) {
        require_cuda(cudaMemsetAsync(workspace, 0, workspace_bytes, stream), "wipe device workspace");
    }
    require_cuda(cudaMemsetAsync(device, 0, capacity, stream), "wipe device slot");
    require_cuda(cudaStreamSynchronize(stream), "await device wipe");
    clean_pending = false;
    cleanse_host();
}

void SlotBuffer::cleanse_host() {
    OPENSSL_cleanse(host, capacity);
    length = 0;
    busy = false;
}

void SlotBuffer::wait_clean() {
    if (clean_pending) {
        if (cudaEventQuery(clean_event) != cudaSuccess) {
            require_cuda(cudaEventSynchronize(clean_event), "await asynchronous slot wipe");
        }
        clean_pending = false;
    }
}

void GpuBackend::drain_cleanup() {
    for (auto& slot : slots_) slot.wait_clean();
}

GpuBackend::GpuBackend(std::size_t bytes_per_slot, HostMemory memory) : memory_(memory) {
    try {
        allocate_slots(bytes_per_slot);
    } catch (...) {
        release();
        throw;
    }
}

void GpuBackend::allocate_slots(std::size_t bytes_per_slot, bool blocking_wait) {
    if (bytes_per_slot == 0 || bytes_per_slot > std::numeric_limits<std::size_t>::max() / slot_count_) {
        throw std::invalid_argument("invalid CUDA slot capacity");
    }
    for (std::size_t i = 0; i < slot_count_; ++i) {
        auto& slot = slots_[i];
        slot.capacity = bytes_per_slot;
        require_cuda(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking), "create stream");
        require_cuda(cudaEventCreate(&slot.transfer_start), "create transfer event");
        require_cuda(cudaEventCreate(&slot.upload_complete), "create upload event");
        require_cuda(cudaEventCreate(&slot.launch_complete), "create launch event");
        const unsigned wait_flags = blocking_wait ? cudaEventBlockingSync : cudaEventDefault;
        require_cuda(cudaEventCreateWithFlags(&slot.done_event, wait_flags), "create completion event");
        if (blocking_wait) {
            require_cuda(cudaEventCreateWithFlags(&slot.clean_event, cudaEventBlockingSync), "create clean event");
        }
        if (memory_ == HostMemory::pinned) {
            require_cuda(cudaMallocHost(reinterpret_cast<void**>(&slot.host), bytes_per_slot), "allocate pinned host slot");
        } else {
            slot.host = new unsigned char[bytes_per_slot];
        }
        require_cuda(cudaMalloc(reinterpret_cast<void**>(&slot.device), bytes_per_slot), "allocate device slot");
    }
}

GpuBackend::~GpuBackend() { release(); }

void GpuBackend::release() noexcept {
    release_batches();
    for (auto& slot : slots_) {
        if (slot.stream != nullptr) {
            if (slot.busy && slot.device != nullptr) {
                // Ordered after all transfers, even if a request was abandoned.
                cudaMemsetAsync(slot.device, 0, slot.capacity, slot.stream);
            }
            if (slot.workspace != nullptr) cudaMemsetAsync(slot.workspace, 0, slot.workspace_bytes, slot.stream);
            cudaStreamSynchronize(slot.stream);
        }
        if (slot.host != nullptr) {
            OPENSSL_cleanse(slot.host, slot.capacity);
            if (memory_ == HostMemory::pinned) {
                cudaFreeHost(slot.host);
            } else {
                delete[] slot.host;
            }
        }
        if (slot.device != nullptr) cudaFree(slot.device);
        if (slot.workspace != nullptr) cudaFree(slot.workspace);
        if (slot.kernel_end != nullptr) cudaEventDestroy(slot.kernel_end);
        if (slot.kernel_start != nullptr) cudaEventDestroy(slot.kernel_start);
        if (slot.clean_event != nullptr) cudaEventDestroy(slot.clean_event);
        if (slot.done_event != nullptr) cudaEventDestroy(slot.done_event);
        if (slot.launch_complete != nullptr) cudaEventDestroy(slot.launch_complete);
        if (slot.upload_complete != nullptr) cudaEventDestroy(slot.upload_complete);
        if (slot.transfer_start != nullptr) cudaEventDestroy(slot.transfer_start);
        if (slot.stream != nullptr) cudaStreamDestroy(slot.stream);
    }
}

SlotBuffer& GpuBackend::acquire(std::uint64_t id) {
    const auto end = slots_.begin() + slot_count_;
    auto free = std::find_if(slots_.begin(), end, [](const auto& slot) { return !slot.busy; });
    if (free == end) throw std::logic_error("all CUDA slots are in flight");
    // Prefer an immediately reusable slot when a former request is still wiping.
    if (free->clean_pending && cudaEventQuery(free->clean_event) == cudaErrorNotReady) {
        for (auto next = free + 1; next != end; ++next) {
            if (!next->busy && (!next->clean_pending || cudaEventQuery(next->clean_event) == cudaSuccess)) {
                free = next;
                break;
            }
        }
    }
    auto& slot = *free;
    slot.wait_clean();
    if (slot.generation_id == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("CUDA slot generation exhausted");
    }
    slot.busy = true;
    slot.batch_id = id;
    ++slot.generation_id;
    return slot;
}

SlotBuffer& GpuBackend::pending(GpuRequest request) {
    return const_cast<SlotBuffer&>(std::as_const(*this).pending(request));
}

const SlotBuffer& GpuBackend::pending(GpuRequest request) const {
    if (request.slot >= slot_count_) throw std::invalid_argument("invalid CUDA request slot");
    auto& slot = slots_[request.slot];
    if (!slot.busy || request.request_id != slot.batch_id || request.generation != slot.generation_id) {
        throw std::invalid_argument("stale CUDA request token");
    }
    return slot;
}

GpuRequest GpuBackend::submit(std::uint64_t request_id, const void* input, std::size_t bytes) {
    if (batch_ != nullptr) throw std::logic_error("use submit_batch on a batch backend");
    if (input == nullptr || bytes == 0 || bytes > slots_.front().capacity) {
        throw std::invalid_argument("invalid CUDA transfer input");
    }
    auto& slot = acquire(request_id);
    slot.started = Clock::now();
    slot.length = bytes;
    std::memcpy(slot.host, input, bytes);
    try {
        require_cuda(cudaEventRecord(slot.transfer_start, slot.stream), "record transfer start");
        require_cuda(cudaMemcpyAsync(slot.device, slot.host, bytes, cudaMemcpyHostToDevice, slot.stream), "submit H2D");
        require_cuda(cudaEventRecord(slot.upload_complete, slot.stream), "record H2D completion");
        empty_kernel<<<1, 1, 0, slot.stream>>>();
        require_cuda(cudaGetLastError(), "launch empty kernel");
        require_cuda(cudaEventRecord(slot.launch_complete, slot.stream), "record launch completion");
        require_cuda(cudaMemcpyAsync(slot.host, slot.device, bytes, cudaMemcpyDeviceToHost, slot.stream), "submit D2H");
        require_cuda(cudaEventRecord(slot.done_event, slot.stream), "record D2H completion");
    } catch (...) {
        if (cudaStreamSynchronize(slot.stream) == cudaSuccess) slot.cleanse();
        throw;
    }
    return {static_cast<std::size_t>(&slot - slots_.data()), request_id, slot.generation_id};
}

GpuTransferTimes GpuBackend::wait(GpuRequest request, void* output, std::size_t output_bytes) {
    if (batch_ != nullptr) throw std::logic_error("use wait_batch on a batch backend");
    auto& slot = pending(request);
    if (output == nullptr || output_bytes < slot.length) {
        throw std::invalid_argument("insufficient CUDA transfer output");
    }
    require_cuda(cudaEventSynchronize(slot.done_event), "await D2H completion");
    const double h2d = event_us(slot.transfer_start, slot.upload_complete);
    const double launch = event_us(slot.upload_complete, slot.launch_complete);
    const double d2h = event_us(slot.launch_complete, slot.done_event);
    std::memcpy(output, slot.host, slot.length);
    const auto wipe_start = Clock::now();
    slot.cleanse();
    const auto end = Clock::now();
    // Report staging and blocking wall time as well as stream event intervals.
    return {h2d, launch, d2h, microseconds(wipe_start - slot.started), microseconds(end - wipe_start)};
}

GpuTransferTimes GpuBackend::transfer(std::uint64_t request_id, const void* input, void* output,
                                      std::size_t bytes) {
    if (output == nullptr) throw std::invalid_argument("null CUDA transfer output");
    return wait(submit(request_id, input, bytes), output, bytes);
}

const SlotBuffer& GpuBackend::completed_slot(GpuRequest completed) const {
    const auto& slot = slots_.at(completed.slot);
    if (slot.busy || slot.generation_id == 0 || completed.request_id != slot.batch_id ||
        completed.generation != slot.generation_id) {
        throw std::invalid_argument("CUDA cleanup check requires the last completed request");
    }
    return slot;
}

double GpuBackend::device_cleanup_us(GpuRequest completed) const {
    const auto& slot = completed_slot(completed);
    if (slot.clean_event == nullptr) return 0;
    require_cuda(cudaEventSynchronize(slot.clean_event), "measure completed slot wipe");
    return event_us(slot.done_event, slot.clean_event);
}

bool GpuBackend::slot_is_clean(GpuRequest completed) const {
    const auto& slot = completed_slot(completed);
    if (slot.clean_pending) {
        require_cuda(cudaEventSynchronize(slot.clean_event), "verify completed slot wipe event");
    }
    const auto zero = [](unsigned char byte) { return byte == 0; };
    if (!std::all_of(slot.host, slot.host + slot.capacity, zero)) return false;
    const auto device_is_zero = [&](const void* address, std::size_t size) {
        std::vector<unsigned char> copy(size);
        const auto status = cudaMemcpy(copy.data(), address, size, cudaMemcpyDeviceToHost);
        const bool clean = std::all_of(copy.begin(), copy.end(), zero);
        OPENSSL_cleanse(copy.data(), copy.size());
        require_cuda(status, "verify device slot wipe");
        return clean;
    };
    return device_is_zero(slot.device, slot.capacity) &&
           (slot.workspace == nullptr || device_is_zero(slot.workspace, slot.workspace_bytes));
}

std::size_t GpuBackend::device_bytes() const {
    return slot_count_ * (slots_.front().capacity + slots_.front().workspace_bytes);
}

std::size_t GpuBackend::pinned_bytes() const {
    return memory_ == HostMemory::pinned ? slot_count_ * slots_.front().capacity : 0;
}

}  // namespace hykem
