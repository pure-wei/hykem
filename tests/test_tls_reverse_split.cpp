#include "hykem/reverse_split.hpp"
#include "hykem/scheduler.hpp"
#include "hykem/tls_bio.hpp"

#include <array>
#include <atomic>
#include <iostream>
#include <stdexcept>

namespace {

using namespace hykem;
using namespace std::chrono_literals;

constexpr auto group = Group::x25519_mlkem768;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void verify(const TlsBioContexts& contexts, CpuWorkers& workers, ReverseSplitBackend& gpu,
            unsigned connections) {
    // Coalesce the first window for a deterministic GPU integration test.
    // Capping the fixture at 64 makes 128 connections require two live slots.
    const CostModel model{"test", {{1, 1, 1, 5, 100, 1, 1500, 50},
                                   {16, 1, 1, 5, 100, 1, 1500, 50},
                                   {64, 1, 1, 5, 100, 1, 1500, 50}}};
    SchedulerOptions options{SchedulingPolicy::sla_hybrid, 5'000'000u, 250u, 16u,
                             reverse_min_gpu_batch, 16u, 2u, connections, 2u, 10u, 0.20,
                             true, 0u, reverse_gpu_reserve_us, false, HybridOutput::raw_secret};
    std::array<std::atomic<unsigned>, 2> slot_successes{};
    std::atomic<unsigned> submitted{0};
    const auto all_submitted = [&] { return submitted.load(std::memory_order_acquire) == connections; };
    HybridScheduler scheduler(workers, nullptr, model, options, &gpu);
    const auto signal = scheduler.work_signal();

    const auto tls = contexts.handshake_parallel(workers, connections, connections, 10s, true,
        [&](Bytes share, TlsKemCompletion completion) {
            scheduler.submit(group, std::move(share), SchedulerClock::now(),
                [&, completion = std::move(completion)](ScheduledResult result) {
                    if (result.status != CompletionStatus::success || !result.result || !result.token ||
                        result.token->slot >= slot_successes.size() || result.result->derived_key.size() != 0) {
                        completion(std::nullopt);
                        return;
                    }
                    auto& response = *result.result;
                    ++slot_successes[result.token->slot];
                    completion(TlsKemResult{std::move(response.share), std::move(response.shared_secret)});
                });
            if (submitted.fetch_add(1, std::memory_order_acq_rel) + 1 == connections) signal->notify();
        }, [&] { return all_submitted() && scheduler.poll(); },
        {signal, [&] { return all_submitted() ? scheduler.next_wake() : SchedulerTime::max(); }});

    scheduler.drain();
    const auto stats = scheduler.stats();
    require(tls.completed == connections && tls.samples.size() == connections &&
            tls.provider_submissions == connections && tls.async_pauses != 0 &&
            tls.async_resumes == tls.async_pauses, "missing verified async TLS handshakes");
    require(stats.gpu_requests == connections && stats.cpu_requests == 0 &&
            stats.gpu_batches == connections / 64 && stats.peak_in_flight == connections / 64,
            "reverse TLS fixture did not complete its planned GPU batches");
    require(slot_successes[0] == 64 && slot_successes[1] == connections - 64,
            "missing successful reverse TLS exchanges on a GPU slot");
    require(scheduler.outstanding() == 0, "reverse TLS scheduler retained work");
    std::cout << connections << " TLS handshakes verified; GPU slot successes "
              << slot_successes[0] << '/' << slot_successes[1] << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected certificate directory");
        auto cpus = cpu_affinity();
        if (cpus.size() > 4) cpus.resize(4);
        CpuWorkers workers(cpus);
        TlsBioContexts contexts("X25519MLKEM768", argv[1]);
        ReverseSplitBackend gpu({1, 4, 8, 16, 32, 64});
        for (const auto connections : {64u, 128u}) verify(contexts, workers, gpu, connections);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
