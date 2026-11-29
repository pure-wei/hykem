#include "hykem/gpu_backend.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef HYKEM_HAVE_CUPQC
#include "hykem/spec.hpp"

#include <cupqc/pk.hpp>
#include <openssl/evp.h>
#include <openssl/rand.h>

#include <memory>
#endif

namespace hykem {
namespace {

using Clock = std::chrono::steady_clock;

double microseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::micro>(duration).count();
}

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

double event_us(cudaEvent_t from, cudaEvent_t to) {
    float milliseconds = 0;
    require_cuda(cudaEventElapsedTime(&milliseconds, from, to), "cudaEventElapsedTime");
    return milliseconds * 1000.0;
}

__global__ void empty_kernel() {}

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

template <typename Descriptor>
__global__ void encapsulate_kernel(unsigned char* ciphertext, unsigned char* secret,
                                   const unsigned char* public_key, unsigned char* entropy,
                                   unsigned char* workspace) {
    __shared__ __align__(8) unsigned char scratch[Descriptor::shared_memory_size];
    Descriptor().execute(ciphertext, secret, public_key, entropy, workspace, scratch);
    __syncthreads();
    for (unsigned int i = threadIdx.x; i < sizeof(scratch); i += blockDim.x) {
        static_cast<volatile unsigned char*>(scratch)[i] = 0;
    }
}

template <typename Descriptor>
void cupqc_encapsulate(const char* algorithm, const unsigned char* public_key,
                       unsigned char* ciphertext, std::array<unsigned char, 32>& secret) {
    static_assert(Descriptor::shared_secret_size == 32, "ML-KEM shared-secret length");
    using PublicKey = std::unique_ptr<EVP_PKEY, decltype(&EVP_PKEY_free)>;
    const PublicKey checked(EVP_PKEY_new_raw_public_key_ex(
        nullptr, algorithm, nullptr, public_key, Descriptor::public_key_size), EVP_PKEY_free);
    if (!checked) throw std::invalid_argument("invalid ML-KEM public key");

    struct Entropy {
        std::array<unsigned char, Descriptor::entropy_size> bytes{};
        ~Entropy() { OPENSSL_cleanse(bytes.data(), bytes.size()); }
    } entropy;
    if (RAND_priv_bytes(entropy.bytes.data(), entropy.bytes.size()) != 1) {
        throw std::runtime_error("cuPQC entropy generation failed");
    }

    DeviceBuffer key(Descriptor::public_key_size), message(Descriptor::ciphertext_size);
    DeviceBuffer shared_secret(Descriptor::shared_secret_size), random(Descriptor::entropy_size);
    DeviceBuffer workspace(Descriptor::workspace_size);
    require_cuda(cudaMemcpy(key.data, public_key, Descriptor::public_key_size, cudaMemcpyHostToDevice), "upload ML-KEM public key");
    require_cuda(cudaMemcpy(random.data, entropy.bytes.data(), entropy.bytes.size(), cudaMemcpyHostToDevice), "upload ML-KEM entropy");
    OPENSSL_cleanse(entropy.bytes.data(), entropy.bytes.size());
    encapsulate_kernel<Descriptor><<<1, Descriptor::BlockDim>>>(message.data, shared_secret.data,
                                                                key.data, random.data, workspace.data);
    require_cuda(cudaGetLastError(), "launch cuPQC encapsulation");
    require_cuda(cudaMemcpy(ciphertext, message.data, Descriptor::ciphertext_size, cudaMemcpyDeviceToHost), "download ML-KEM ciphertext");
    require_cuda(cudaMemcpy(secret.data(), shared_secret.data, secret.size(), cudaMemcpyDeviceToHost), "download ML-KEM shared secret");
}
#endif

}  // namespace

void SlotBuffer::cleanse() {
    OPENSSL_cleanse(host, capacity);
    require_cuda(cudaMemsetAsync(device, 0, capacity, stream), "wipe device slot");
    require_cuda(cudaStreamSynchronize(stream), "await device wipe");
    length = 0;
    busy = false;
}

GpuBackend::GpuBackend(std::size_t bytes_per_slot, HostMemory memory) : memory_(memory) {
    if (bytes_per_slot == 0 || bytes_per_slot > std::numeric_limits<std::size_t>::max() / slots_.size()) {
        throw std::invalid_argument("invalid CUDA slot capacity");
    }
    try {
        for (auto& slot : slots_) {
            slot.capacity = bytes_per_slot;
            require_cuda(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking), "create stream");
            require_cuda(cudaEventCreate(&slot.transfer_start), "create transfer event");
            require_cuda(cudaEventCreate(&slot.upload_complete), "create upload event");
            require_cuda(cudaEventCreate(&slot.launch_complete), "create launch event");
            require_cuda(cudaEventCreate(&slot.done_event), "create completion event");
            if (memory_ == HostMemory::pinned) {
                require_cuda(cudaMallocHost(reinterpret_cast<void**>(&slot.host), bytes_per_slot), "allocate pinned host slot");
            } else {
                slot.host = new unsigned char[bytes_per_slot];
            }
            require_cuda(cudaMalloc(reinterpret_cast<void**>(&slot.device), bytes_per_slot), "allocate device slot");
        }
    } catch (...) {
        release();
        throw;
    }
}

GpuBackend::~GpuBackend() { release(); }

void GpuBackend::release() noexcept {
    for (auto& slot : slots_) {
        if (slot.stream != nullptr) {
            if (slot.busy && slot.device != nullptr) {
                // Ordered after all transfers, even if a request was abandoned.
                cudaMemsetAsync(slot.device, 0, slot.capacity, slot.stream);
            }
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
        if (slot.done_event != nullptr) cudaEventDestroy(slot.done_event);
        if (slot.launch_complete != nullptr) cudaEventDestroy(slot.launch_complete);
        if (slot.upload_complete != nullptr) cudaEventDestroy(slot.upload_complete);
        if (slot.transfer_start != nullptr) cudaEventDestroy(slot.transfer_start);
        if (slot.stream != nullptr) cudaStreamDestroy(slot.stream);
    }
}

GpuRequest GpuBackend::submit(std::uint64_t request_id, const void* input, std::size_t bytes) {
    if (input == nullptr || bytes == 0 || bytes > slots_.front().capacity) {
        throw std::invalid_argument("invalid CUDA transfer input");
    }
    const auto free = std::find_if(slots_.begin(), slots_.end(), [](const auto& slot) { return !slot.busy; });
    if (free == slots_.end()) throw std::logic_error("both CUDA slots are in flight");
    auto& slot = *free;
    if (slot.generation == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("CUDA slot generation exhausted");
    }
    slot.started = Clock::now();
    slot.busy = true;
    slot.request_id = request_id;
    ++slot.generation;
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
    return {static_cast<std::size_t>(free - slots_.begin()), request_id, slot.generation};
}

GpuTransferTimes GpuBackend::wait(GpuRequest request, void* output, std::size_t output_bytes) {
    auto& slot = slots_.at(request.slot);
    if (!slot.busy || request.request_id != slot.request_id || request.generation != slot.generation) {
        throw std::invalid_argument("stale CUDA request token");
    }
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

bool GpuBackend::slot_is_clean(GpuRequest completed) const {
    const auto& slot = slots_.at(completed.slot);
    if (slot.busy || slot.generation == 0 || completed.request_id != slot.request_id ||
        completed.generation != slot.generation) {
        throw std::invalid_argument("CUDA cleanup check requires the last completed request");
    }
    const auto zero = [](unsigned char byte) { return byte == 0; };
    if (!std::all_of(slot.host, slot.host + slot.capacity, zero)) return false;
    std::vector<unsigned char> device_copy(slot.capacity);
    const auto status = cudaMemcpy(device_copy.data(), slot.device, slot.capacity, cudaMemcpyDeviceToHost);
    const bool clean = std::all_of(device_copy.begin(), device_copy.end(), zero);
    OPENSSL_cleanse(device_copy.data(), device_copy.size());
    require_cuda(status, "verify device slot wipe");
    return clean;
}

std::size_t GpuBackend::device_bytes() const { return slots_.size() * slots_.front().capacity; }
std::size_t GpuBackend::pinned_bytes() const { return memory_ == HostMemory::pinned ? device_bytes() : 0; }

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
    using namespace cupqc::pk;
    using Encaps768 = decltype(ML_KEM_768() + Function<function::Encaps>() + Block() + BlockDim<128>());
    using Encaps1024 = decltype(ML_KEM_1024() + Function<function::Encaps>() + Block() + BlockDim<128>());
    try {
        if (group == Group::p384_mlkem1024) {
            cupqc_encapsulate<Encaps1024>("ML-KEM-1024", public_key, ciphertext, shared_secret);
        } else {
            cupqc_encapsulate<Encaps768>("ML-KEM-768", public_key, ciphertext, shared_secret);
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
