#include "hykem/scheduler.hpp"
#include "hykem/tls_bio.hpp"

#include <algorithm>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>

namespace {

using namespace hykem;
constexpr auto group = Group::x25519_mlkem768;
using Clock = SchedulerClock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

CostModel model() {
    return {"sm_89", {{1, 0, 40, 65, 7, 2, 55, 110},
                      {4, 2, 95, 70, 15, 5, 160, 170},
                      {8, 4, 150, 85, 30, 10, 260, 280}}};
}

void check_workers(CpuWorkers& workers) {
    const auto me = std::this_thread::get_id();
    std::vector<std::thread::id> ids(16);
    workers.run(ids.size(), [&](std::size_t i) { ids[i] = std::this_thread::get_id(); });
    require(std::count(ids.begin(), ids.end(), me) >= 4, "coordinator did not execute its worker stripe");
    require(std::set<std::thread::id>(ids.begin(), ids.end()).size() <= workers.size(), "worker budget exceeded");
}

void check_gpu_tokens(GpuBackend& gpu, const Bytes& ek) {
    auto a = gpu.submit_batch(1, ek.data(), ek.size(), 1, GpuExecution::graph);
    auto b = gpu.submit_batch(1, ek.data(), ek.size(), 1, GpuExecution::graph);
    require(a.slot != b.slot, "simultaneous batches share a slot");
    Bytes ct(mlkem768_ct_bytes);
    SecretBytes ss(mlkem768_secret_bytes);
    for (const auto token : {b, a}) {
        gpu.wait_batch(token, ct.data(), ct.size(), ss.data(), ss.size());
        require(gpu.slot_is_clean(token), "out-of-order batch did not cleanse");
    }
    const auto next = gpu.submit_batch(1, ek.data(), ek.size(), 1, GpuExecution::graph);
    const auto old = next.slot == a.slot ? a : b;
    try {
        gpu.batch_ready(old);
        throw std::runtime_error("stale generation event accepted");
    } catch (const std::invalid_argument&) {
    }
    gpu.wait_batch(next, ct.data(), ct.size(), ss.data(), ss.size());
    gpu.drain_cleanup();
}

SchedulerOptions options(SchedulingPolicy policy) {
    return {policy, 1'000'000, 0, 4, 4, 4, 1, 512, 2, 10, .2};
}

void check_pipeline(CpuWorkers& workers, GpuBackend& gpu) {
    HybridScheduler scheduler(workers, &gpu, model(), options(SchedulingPolicy::fixed_batch_gpu));
    std::vector<ClientState> clients;
    std::vector<ScheduledResult> results;
    std::vector<RequestId> ids;
    const auto now = Clock::now();
    for (unsigned i=0; i<7; ++i) {
        clients.push_back(generate_client(group, Backend::openssl));
        ids.push_back(scheduler.submit(group, clients.back().share, now,
            [&](ScheduledResult result) { results.push_back(std::move(result)); }));
    }
    scheduler.poll();
    require(scheduler.stats().peak_in_flight == 2, "did not overlap two GPU batches");
    require(scheduler.cancel(ids[1]), "failed to cancel an in-flight request");
    scheduler.drain();
    require(results.size()==7 && scheduler.stats().gpu_tail_batches==1, "pipeline tail was lost");
    for (auto& r : results) {
        require(r.token && gpu.slot_is_clean(*r.token), "pipeline published before a device cleanse");
        if (r.id == ids[1]) {
            require(r.status == CompletionStatus::cancelled && !r.result, "cancelled result escaped");
        } else {
            require(r.status == CompletionStatus::success && r.result.has_value(), "batch failed");
            auto& client=clients[r.id-ids.front()];
            const auto client_result = finish(group,Backend::openssl,std::move(client),r.result->share);
            require(client_result.shared_secret == r.result->shared_secret &&
                    client_result.derived_key == r.result->derived_key, "pipeline client/server mismatch");
        }
    }
}

void check_timeout_and_fallback(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    auto opts = options(SchedulingPolicy::fixed_batch_gpu);
    opts.p99_sla_us = 50'000;
    HybridScheduler scheduler(workers,&gpu,model(),opts);
    std::vector<ScheduledResult> results;
    const auto receive = [&](ScheduledResult result) { results.push_back(std::move(result)); };
    scheduler.submit(group,share,Clock::now()-std::chrono::seconds(1),receive);
    scheduler.submit(group,share,Clock::now(),receive);
    scheduler.poll();
    require(scheduler.stats().gpu_requests==1, "in-flight timeout fixture did not admit GPU work");
    std::this_thread::sleep_for(std::chrono::microseconds(2*opts.p99_sla_us));
    scheduler.drain();
    require(results.size()==2, "missing timeout completions");
    for (const auto& r : results) {
        require(r.status==CompletionStatus::timed_out && !r.result, "timed out secret escaped");
        if (r.token) require(gpu.slot_is_clean(*r.token), "timed out slot leaked data");
    }
    auto hybrid_opts = options(SchedulingPolicy::sla_hybrid);
    hybrid_opts.max_wait_us=2'000;
    hybrid_opts.cpu_batch=1;
    HybridScheduler hybrid(workers,&gpu,model(),hybrid_opts);
    results.clear();
    hybrid.submit(group,share,Clock::now(),receive);
    hybrid.drain();
    require(results.front().status==CompletionStatus::success && !results.front().token &&
            hybrid.stats().gpu_requests==0, "low-load request did not fall back to CPU");
    for (unsigned i=0; i<8; ++i) hybrid.submit(group,share,Clock::now(),receive);
    hybrid.drain();
    require(hybrid.stats().gpu_requests!=0, "loaded hybrid policy never dispatched a GPU batch");
    for (const auto& r : results) require(r.status==CompletionStatus::success,"SLA route produced invalid output");
}

void check_full_gpu(CpuWorkers& workers, const Bytes& share) {
    GpuBackend gpu(GpuImplementation::cuda_v2, {1,4,8}, false, GpuOffloadMode::full_hybrid);
    auto cfg = options(SchedulingPolicy::sla_full_gpu);
    cfg.max_wait_us = cfg.p99_sla_us;
    cfg.cpu_batch = 1;
    HybridScheduler scheduler(workers, &gpu, model(), cfg);
    std::vector<ScheduledResult> results;
    const auto receive = [&](ScheduledResult r) { results.push_back(std::move(r)); };
    scheduler.submit(group, share, Clock::now(), receive);
    scheduler.drain();
    require(results.size() == 1 && results[0].status == CompletionStatus::success && !results[0].token,
            "full GPU policy failed low-load CPU fallback");
    results.clear();

    std::vector<ClientState> clients;
    std::vector<RequestId> ids;
    for (unsigned i = 0; i < 15; ++i) {
        clients.push_back(generate_client(group, Backend::liboqs));
        auto wire = clients.back().share;
        if (i == 0) std::fill(wire.begin() + mlkem768_ek_bytes, wire.end(), 0);
        ids.push_back(scheduler.submit(group, std::move(wire), Clock::now(), receive));
    }
    scheduler.poll();
    require(scheduler.stats().peak_in_flight == 2 && scheduler.stats().gpu_requests == 15,
            "full GPU policy failed dual-slot admission or lost its tail batch");
    require(scheduler.cancel(ids.back()), "failed to cancel full GPU request");
    scheduler.drain();
    require(results.size() == clients.size(), "full GPU policy lost completions");
    for (auto& r : results) {
        require(r.token && gpu.slot_is_clean(*r.token), "full GPU scheduler published before cleansing");
        if (r.id == ids.front()) {
            require(r.status == CompletionStatus::failed && !r.result, "full GPU accepted low-order X25519");
        } else if (r.id == ids.back()) {
            require(r.status == CompletionStatus::cancelled && !r.result, "full GPU returned cancelled secrets");
        } else {
            require(r.status == CompletionStatus::success && r.result, "full GPU valid request failed");
            const auto client = finish(group, Backend::liboqs, std::move(clients[r.id - ids.front()]), r.result->share);
            require(client.shared_secret == r.result->shared_secret && client.derived_key == r.result->derived_key,
                    "full GPU scheduler round-trip mismatch");
        }
    }
}

void check_rejected_batch_fallback(CpuWorkers& workers, const Bytes& share) {
    GpuBackend gpu(GpuImplementation::cuda_v2, {1,4,8}, false, GpuOffloadMode::full_hybrid);
    auto cfg = options(SchedulingPolicy::sla_full_gpu);
    cfg.max_wait_us = cfg.p99_sla_us;
    cfg.cpu_batch = 1;
    HybridScheduler scheduler(workers, &gpu, model(), cfg);
    std::vector<ScheduledResult> results;
    for (unsigned i = 0; i < 16; ++i) {
        auto wire = share;
        if (i % 8 == 7) {
            wire[1] |= 0xf0;
            wire[2] = 0xff;
        }
        scheduler.submit(group, std::move(wire), Clock::now(),
                         [&](ScheduledResult r) { results.push_back(std::move(r)); });
    }
    scheduler.drain();
    require(results.size() == 16 && scheduler.stats().gpu_requests == 0,
            "a rejected public key batch returned to the GPU");
    for (unsigned i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        const auto expected = i % 8 == 7 ? CompletionStatus::failed : CompletionStatus::success;
        require(r.id == i + 1 && !r.token && r.status == expected, "CPU public key fallback did not preserve FIFO");
    }
}

void check_tls(CpuWorkers& workers, GpuBackend& gpu, const char* certs) {
    using namespace std::chrono_literals;
    const TlsBioContexts contexts("X25519MLKEM768",certs);
    require(contexts.handshake_concurrent(16,3s,10us).completed==16,"native concurrent BIO failed");
    auto opts = options(SchedulingPolicy::fixed_batch_gpu);
    HybridScheduler scheduler(workers,&gpu,model(),opts);
    auto submit = [&](Bytes key_share, TlsKemCompletion complete) {
        scheduler.submit(group,std::move(key_share),Clock::now(),[complete=std::move(complete)](ScheduledResult result) {
            if (result.status!=CompletionStatus::success || !result.result) {
                complete(std::nullopt);
                return;
            }
            auto& r = *result.result;
            complete(TlsKemResult{std::move(r.share),std::move(r.shared_secret)});
        });
    };
    const auto async = contexts.handshake_concurrent(24,3s,10us,submit,[&] { return scheduler.poll(); });
    scheduler.drain();
    require(async.completed==24 && async.provider_submissions==24 && async.async_pauses>=24 &&
            scheduler.stats().gpu_requests==24 && scheduler.stats().peak_in_flight==2,
            "TLS Group A did not complete GPU-backed asynchronous handshakes");
    std::cout << async.completed << " async TLS Group A sessions, " << async.provider_submissions
              << " actual provider submissions, " << async.async_pauses
              << " WANT_ASYNC observations, two GPU slots used\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected test certificate directory");
        auto cpus = cpu_affinity();
        cpus.resize(std::min<std::size_t>(4, cpus.size()));
        CpuWorkers workers(cpus);
        check_workers(workers);
        GpuBackend gpu(GpuImplementation::cuda_v2, {1, 4, 8});
        const auto public_key = generate_client(group, Backend::liboqs);
        const auto ek = decode_share(group, ShareRole::client, public_key.share).kem;
        check_gpu_tokens(gpu, ek);
        check_pipeline(workers,gpu);
        check_timeout_and_fallback(workers,gpu,public_key.share);
        check_full_gpu(workers,public_key.share);
        check_rejected_batch_fallback(workers,public_key.share);
        check_tls(workers,gpu,argv[1]);
        std::cout << "scheduler and pipeline checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
