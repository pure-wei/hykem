#include "hykem/scheduler.hpp"
#include "hykem/reverse_split.hpp"
#include "hykem/tls_bio.hpp"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <set>
#include <stdexcept>
#include <thread>

namespace {

using namespace hykem;
using Clock = SchedulerClock;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

CostModel model() {
    CostModel table{"test", {{1, 0, 40, 65, 7, 2, 55, 110},
                             {4, 2, 95, 70, 15, 5, 160, 170},
                             {8, 4, 150, 85, 30, 10, 260, 280}}};
    for (unsigned batch : {16u, 32u, 64u, 128u}) {
        table.batches.push_back({batch, 4, 150, 85, 30, 10, 260, 280});
    }
    return table;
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
    Bytes ct(spec(gpu.group()).kem_ciphertext_bytes);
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

void check_shedding(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    using namespace std::chrono_literals;
    for (bool cooperative : {false,true}) {
        auto cfg = options(SchedulingPolicy::cpu_avx2_mt);
        cfg.cooperative = cooperative;
        cfg.early_shed = true;
        cfg.verify_discard = true;
        cfg.max_queued = 66;
        auto costs = model();
        costs.batches.front().cpu_p95_us = 150000;
        HybridScheduler scheduler(workers,nullptr,costs,cfg);
        std::set<RequestId> seen;
        const auto enqueue = [&](SchedulerTime t, CompletionStatus expected) {
            scheduler.submit(gpu.group(),share,t,[&,expected](ScheduledResult r) {
                require(seen.insert(r.id).second && r.status==expected && !r.token && !r.result &&
                        r.dispatched==SchedulerTime{}, "shed status, secret or duplicate callback");
            });
        };
        for (unsigned i=0; i<64; ++i) enqueue(Clock::now()-900ms,CompletionStatus::shed_early);
        enqueue(Clock::now()-2s,CompletionStatus::timed_out);
        enqueue(Clock::now(),CompletionStatus::cancelled);
        require(scheduler.cancel(66),"backlog cancellation");
        enqueue(Clock::now(),CompletionStatus::overloaded);
        scheduler.drain();
        const auto s=scheduler.stats();
        require(!scheduler.outstanding() && !scheduler.queued() && seen.size()==67 &&
                s.shed_early==64 && s.rejected_overload==1 && s.expired_queued==1 &&
                !s.expired_running && !s.cpu_requests && !s.gpu_requests &&
                s.discarded_bytes==67*share.size(),"discard cleanup or shedding counters");
    }
}

void check_slack(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    using namespace std::chrono_literals;
    auto costs=model();
    auto cfg=options(SchedulingPolicy::sla_hybrid);
    cfg.early_shed=cfg.slack_routing=true;
    cfg.gpu_reserve_us=200000;
    cfg.cpu_batch=16;
    ReverseSplitBackend reverse(costs.buckets());
    for (bool adaptive : {false,true}) {
        std::optional<AdaptiveRoutes> routes;
        if (adaptive) routes=AdaptiveRoutes{costs,48,cfg.gpu_reserve_us};
        auto forward=costs;
        if (adaptive) for (auto& b : forward.batches) b.gpu_p95_us=5000;
        HybridScheduler scheduler(workers,&gpu,forward,cfg,adaptive?&reverse:nullptr,routes);
        unsigned done=0;
        // Tight entries before and inside a feasible batch. Neither may go to the GPU.
        for (unsigned i=0;i<66;++i) {
            const bool tight=i==0 || i==32;
            scheduler.submit(gpu.group(),share,Clock::now()-(tight?900ms:0ms),[&,tight](ScheduledResult r){
                require(r.status==CompletionStatus::success && r.result && r.token.has_value()!=tight &&
                        r.reversed==(adaptive && !tight),"slack routing mixed a stale job into a fresh batch");
                if (r.token) require(adaptive ? reverse.cleanup_ready(*r.token) : gpu.slot_is_clean(*r.token),
                                     "slack flight published before cleanup");
                ++done;
            });
        }
        scheduler.drain();
        const auto s=scheduler.stats();
        require(done==66 && s.gpu_requests==64 && s.cpu_requests==2 && s.gpu_batches==1 &&
                !scheduler.outstanding() && !scheduler.queued(),"slack batch lost requests");
    }
}

void check_adaptive(CpuWorkers& workers, GpuBackend& gpu) {
    auto cfg = options(SchedulingPolicy::sla_hybrid);
    cfg.cpu_batch = 16;
    cfg.max_wait_us = 500000;
    auto forward = model(), reverse_cost = model();
    for (auto& b : forward.batches) b.gpu_p95_us = b.batch == 8 ? 190 : 5000;
    for (auto& b : reverse_cost.batches) b.gpu_p95_us = b.batch == 64 ? 280 : 5000;
    ReverseSplitBackend reverse(forward.buckets());
    HybridScheduler scheduler(workers, &gpu, forward, cfg, &reverse, AdaptiveRoutes{reverse_cost,48,2000});
    std::vector<ClientState> clients;
    std::vector<ScheduledResult> done;
    for (unsigned i = 0; i < 73; ++i) {
        clients.push_back(generate_client(gpu.group(),Backend::openssl));
        scheduler.submit(gpu.group(),clients.back().share,Clock::now(),
                         [&](ScheduledResult r){ done.push_back(std::move(r)); });
        if (i == 0) scheduler.drain();
    }
    scheduler.poll();
    scheduler.drain();
    const auto stats = scheduler.stats();
    require(done.size() == 73 && stats.peak_in_flight == 2 && stats.reverse_requests == 64 &&
            stats.gpu_requests == 72 && stats.cpu_requests == 1, "mixed routing or in-flight budget");
    const auto first = done.front().id;
    for (auto& r : done) {
        const auto index = r.id-first;
        require(r.status == CompletionStatus::success && r.result && r.token.has_value() == (index > 0) &&
                r.reversed == (index > 0 && index <= 64), "wrong adaptive token namespace");
        auto check = finish(gpu.group(), Backend::openssl, std::move(clients.at(index)), r.result->share);
        require(check.derived_key == r.result->derived_key && check.shared_secret == r.result->shared_secret,
                "mixed-direction server response mismatch");
    }
}

void check_pipeline(CpuWorkers& workers, GpuBackend& gpu) {
    const auto group = gpu.group();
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

void check_raw_cupqc(CpuWorkers& workers, Group group) {
    GpuBackend gpu(GpuImplementation::cupqc_async, model().buckets(), false, group, true);
    auto cfg = options(SchedulingPolicy::raw_cupqc_fixed);
    cfg.max_in_flight = 1;
    cfg.fixed_batch = 2;
    cfg.max_wait_us = 10'000;
    HybridScheduler scheduler(workers, &gpu, model(), cfg);
    std::vector<ClientState> clients;
    for (unsigned i = 0; i < 3; ++i) clients.push_back(generate_client(group, Backend::openssl));
    unsigned completed = 0;
    const auto submit = [&](unsigned i, SchedulerTime planned) {
        scheduler.submit(group, clients[i].share, planned, [&, i](ScheduledResult result) {
            require(result.status == CompletionStatus::success && result.token && result.result &&
                    gpu.slot_is_clean(*result.token), "raw cuPQC published before a clean GPU completion");
            const auto peer = finish(group, Backend::openssl, std::move(clients[i]), result.result->share);
            require(peer.shared_secret == result.result->shared_secret && peer.derived_key == result.result->derived_key,
                    "raw cuPQC client/server mismatch");
            ++completed;
        });
    };
    const auto first_arrival = Clock::now();
    submit(0, first_arrival);
    require(scheduler.next_wake() == first_arrival + std::chrono::microseconds(cfg.max_wait_us),
            "raw cuPQC did not wake at the fixed batch deadline");
    scheduler.poll();
    require(scheduler.stats().gpu_requests == 0 && scheduler.queued() == 1, "raw cuPQC skipped its fixed wait");
    submit(1, Clock::now());
    submit(2, Clock::now());
    scheduler.poll();
    require(scheduler.stats().gpu_requests == 2 && scheduler.queued() == 1, "raw cuPQC did not reserve one flight");
    scheduler.drain();
    const auto stats = scheduler.stats();
    require(completed == 3 && stats.gpu_batches == 2 && stats.gpu_tail_batches == 1 && stats.peak_in_flight == 1 &&
            stats.cpu_requests == 0, "raw cuPQC lost a fixed tail batch or dispatched a CPU fallback");

    auto malformed = generate_client(group, Backend::openssl).share;
    const auto& specification = spec(group);
    const auto offset = specification.kem_first ? 0 : specification.ecdhe_share_bytes;
    malformed[offset] = 0xff;
    malformed[offset + 1] |= 0xf;
    unsigned rejected = 0;
    const auto expect_failed = [&](ScheduledResult result) {
        require(result.status == CompletionStatus::failed && !result.token && !result.result,
                "raw cuPQC dispatched a malformed share or used CPU fallback");
        ++rejected;
    };
    scheduler.submit(group, Bytes{0}, Clock::now(), expect_failed);
    scheduler.submit(group, std::move(malformed), Clock::now(), expect_failed);
    scheduler.drain();
    require(rejected == 2 && scheduler.stats().gpu_requests == 3 && scheduler.stats().cpu_requests == 0,
            "raw cuPQC did not preserve the validation boundary");
}

void check_group_batches(CpuWorkers& workers, GpuBackend& gpu) {
    const auto group = gpu.group();
    for (unsigned size : {1u, 4u, 8u, 16u, 32u, 64u, 128u, 3u, 17u, 65u}) {
        auto opts = options(SchedulingPolicy::fixed_batch_gpu);
        opts.fixed_batch = model().covering(size).batch;
        HybridScheduler scheduler(workers, &gpu, model(), opts);
        std::vector<ClientState> clients;
        clients.reserve(size);
        unsigned completed = 0;
        for (unsigned i = 0; i < size; ++i) {
            clients.push_back(generate_client(group, Backend::openssl));
            scheduler.submit(group, clients.back().share, Clock::now(), [&, i](ScheduledResult r) {
                require(r.token && r.status == CompletionStatus::success && r.result,
                        "scheduler missed or rejected a valid group batch");
                if (i == 0) require(gpu.slot_is_clean(*r.token), "scheduler published a dirty slot");
                const auto client = finish(group, Backend::openssl, std::move(clients[i]), r.result->share);
                require(client.shared_secret == r.result->shared_secret && client.derived_key == r.result->derived_key,
                        "scheduler combined the wrong group secrets");
                ++completed;
            });
        }
        scheduler.drain();
        require(completed == size && scheduler.stats().gpu_batches == 1, "unexpected group batch count");
    }
}

void check_rejected_batch(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    const auto group = gpu.group();
    const auto& definition = spec(group);
    auto bad = share;
    const auto ek = definition.kem_first ? 0 : definition.ecdhe_share_bytes;
    bad[ek] = 0xff;
    bad[ek + 1] |= 0x0f;
    auto opts = options(SchedulingPolicy::fixed_batch_gpu);
    opts.cpu_batch = 1;
    HybridScheduler scheduler(workers, &gpu, model(), opts);
    unsigned completed = 0;
    for (unsigned i = 0; i < 4; ++i) {
        scheduler.submit(group, i == 3 ? bad : share, Clock::now(), [&](ScheduledResult r) {
            const bool rejected = completed == 3;
            require(!r.token && r.id == completed + 1, "invalid EK batch was resubmitted to GPU or reordered");
            require(r.status == (rejected ? CompletionStatus::failed : CompletionStatus::success),
                    "individual validation did not isolate the invalid group EK");
            ++completed;
        });
    }
    scheduler.drain();
    require(completed == 4 && scheduler.stats().gpu_requests == 0, "invalid EK batch escaped validation");
}

void check_timeout_and_fallback(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    const auto group = gpu.group();
    auto opts = options(SchedulingPolicy::fixed_batch_gpu);
    opts.verify_discard = true;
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
    require(results.size()==2 && scheduler.stats().expired_running==1 &&
            scheduler.stats().expired_queued==1 && scheduler.stats().discarded_bytes==2*share.size(),
            "missing timeout completions or cleanup");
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

void check_ready_batch_after_grouping_window(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    auto table = model();
    table.batches[2].cpu_p95_us = 350;
    auto opts = options(SchedulingPolicy::sla_hybrid);
    opts.max_wait_us = 250;
    opts.fixed_batch = 8;
    opts.cpu_batch = 8;
    opts.planning_sla_us = 20'000;
    opts.allow_late_ready_gpu_batch = true;
    HybridScheduler scheduler(workers, &gpu, std::move(table), opts);
    const auto queued = Clock::now() - std::chrono::microseconds(500);
    unsigned completed = 0;
    for (unsigned i = 0; i < 8; ++i) {
        scheduler.submit(gpu.group(), share, queued, [&](ScheduledResult result) {
            require(result.status == CompletionStatus::success, "ready batch did not complete");
            ++completed;
        });
    }
    scheduler.poll();
    require(scheduler.stats().gpu_requests == 8, "expired grouping window discarded an already ready GPU batch");
    scheduler.drain();
    require(completed == 8, "ready batch lost requests");
}

void check_cpu_dispatch(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    auto settings = options(SchedulingPolicy::sla_hybrid);
    settings.cpu_batch = 1;
    settings.max_wait_us = 2'000;
    settings.min_gpu_batch = 128;
    HybridScheduler scheduler(workers, &gpu, model(), settings);
    unsigned completed = 0;
    for (std::size_t i = 0; i < workers.size(); ++i) {
        scheduler.submit(gpu.group(), share, Clock::now(), [&](ScheduledResult result) {
            require(!result.token && result.status == CompletionStatus::success, "CPU fallback failed");
            ++completed;
        });
    }
    scheduler.poll();
    require(scheduler.stats().cpu_requests == workers.size(), "CPU fallback serialized independent jobs");
    scheduler.drain();
    require(completed == workers.size(), "missing CPU fallback completion");
}

void check_cpu_only_deadlines(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    auto opts = options(SchedulingPolicy::sla_hybrid);
    opts.max_wait_us = 250;
    opts.planning_sla_us = 1'000;
    opts.gpu_reserve_us = 850;
    HybridScheduler scheduler(workers, &gpu, model(), opts);
    unsigned completed = 0;
    const auto run = [&](CompletionStatus status, SchedulerTime planned) {
        return scheduler.submit(gpu.group(), share, planned, [&, status](ScheduledResult result) {
            require(!result.token && result.status == status, "CPU-only route changed a deadline or cancellation");
            require(result.result.has_value() == (status == CompletionStatus::success),
                    "CPU-only route returned an incomplete or expired result");
            ++completed;
        });
    };
    run(CompletionStatus::success, Clock::now());
    run(CompletionStatus::timed_out, Clock::now() - std::chrono::seconds(2));
    scheduler.drain();
    const auto cancelled = run(CompletionStatus::cancelled, Clock::now());
    require(scheduler.cancel(cancelled), "pending CPU-only request could not be cancelled");
    run(CompletionStatus::success, Clock::now());
    scheduler.drain();
    require(completed == 4 && scheduler.stats().cpu_requests == 2 && scheduler.stats().gpu_requests == 0 &&
            scheduler.outstanding() == 0, "CPU-only dispatch did not promptly retire pending work");
}

void check_cooperative_cpu(CpuWorkers& workers, GpuBackend& gpu, const Bytes& share) {
    using namespace std::chrono_literals;
    auto settings = options(SchedulingPolicy::sla_hybrid);
    settings.cooperative = true;
    settings.max_wait_us = 250;
    settings.planning_sla_us = 1'000;
    settings.gpu_reserve_us = 1'000;
    HybridScheduler scheduler(workers, &gpu, model(), settings);
    constexpr unsigned per_worker = 64;
    const auto total = workers.size() * per_worker;
    std::atomic<unsigned> terminal{0}, success{0};
    auto signal = scheduler.work_signal();
    const auto until = Clock::now() + 2s;
    workers.run_cooperative([&](std::size_t) {
        for (unsigned i = 0; i < per_worker; ++i) {
            scheduler.submit(gpu.group(), share, Clock::now(), [&](ScheduledResult r) {
                if (!r.token && r.status == CompletionStatus::success) ++success;
                ++terminal;
            });
        }
        while (terminal.load() != total && Clock::now() < until) {
            const auto ticket = signal->ticket();
            if (!scheduler.poll() && terminal.load() != total) {
                signal->wait_until(ticket, until);
            }
        }
    });
    scheduler.drain();
    require(terminal == total && success == total && scheduler.stats().gpu_requests == 0,
            "cooperative CPU dispatch lost a request or spent reserved GPU slack");
}

void check_tls(CpuWorkers& workers, GpuBackend& gpu, const char* certs) {
    using namespace std::chrono_literals;
    const auto group = gpu.group();
    const TlsBioContexts contexts(std::string(spec(group).name), certs);
    require(contexts.handshake_concurrent(16,3s,10us).completed==16,"native concurrent BIO failed");
    auto opts = options(SchedulingPolicy::fixed_batch_gpu);
    opts.cooperative = true;
    opts.max_wait_us = 250;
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
    const auto async = contexts.handshake_parallel(workers, 24, 24, 3s, false, submit,
        [&] { return scheduler.poll(); }, {scheduler.work_signal(), [&] { return scheduler.next_wake(); }});
    scheduler.drain();
    require(async.completed==24 && async.provider_submissions==24 && async.async_pauses>0 &&
            async.async_pauses==async.async_resumes && async.async_pauses<=24 && scheduler.stats().gpu_requests==24,
            "TLS group did not complete GPU-backed asynchronous handshakes");
    std::cout << async.completed << " async TLS " << spec(group).name << " sessions, " << async.provider_submissions
              << " actual provider submissions, " << async.async_pauses
              << " ready-only reschedules across " << workers.size() << " BIO workers\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc == 2, "expected test certificate directory");
        auto cpus = cpu_affinity();
        cpus.resize(std::min<std::size_t>(4, cpus.size()));
        CpuWorkers workers(cpus);
        check_workers(workers);
        if (GpuBackend::cupqc_available()) {
            check_raw_cupqc(workers, Group::x25519_mlkem768);
            check_raw_cupqc(workers, Group::p256_mlkem768);
        }
        for (const auto group : {Group::x25519_mlkem768, Group::p256_mlkem768, Group::p384_mlkem1024}) {
            GpuBackend gpu(GpuImplementation::cuda_v2, model().buckets(), false, group);
            const auto public_key = generate_client(group, Backend::liboqs);
            const auto ek = decode_share(group, ShareRole::client, public_key.share).kem;
            check_gpu_tokens(gpu, ek);
            check_pipeline(workers, gpu);
            if (group == Group::x25519_mlkem768) {
                check_adaptive(workers,gpu);
                check_shedding(workers,gpu,public_key.share);
                check_slack(workers,gpu,public_key.share);
            }
            check_group_batches(workers, gpu);
            check_rejected_batch(workers, gpu, public_key.share);
            check_timeout_and_fallback(workers, gpu, public_key.share);
            check_ready_batch_after_grouping_window(workers, gpu, public_key.share);
            check_cpu_dispatch(workers, gpu, public_key.share);
            check_cpu_only_deadlines(workers, gpu, public_key.share);
            check_cooperative_cpu(workers, gpu, public_key.share);
            check_tls(workers, gpu, argv[1]);
        }
        std::cout << "scheduler and pipeline checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
