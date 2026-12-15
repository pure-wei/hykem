#include "hykem/scheduler.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace hykem;
int main() {
    try {
        constexpr auto g=Group::x25519_mlkem768;
        for (bool cooperative : {false,true}) {
            CpuWorkers pool({cpu_affinity().front()});
            SchedulerOptions cfg{SchedulingPolicy::cpu_ifma_mb8,1'000'000,250,16,4,16,2,128,2,10,.2};
            cfg.cooperative=cooperative;
            if (cooperative) cfg.output=HybridOutput::raw_secret;
            HybridScheduler scheduler(pool,nullptr,CostModel{"test",{{1,1,1,1,1,1,1,1},{16,1,1,1,1,1,1,1}}},cfg);
            for (unsigned n : {1,3,7,8,17,65}) {
                std::vector<ClientState> clients;
                for (unsigned i=0;i<n;++i) clients.push_back(generate_client(g,Backend::openssl));
                unsigned completed=0;
                for (unsigned i=0;i<n;++i) {
                    auto share=clients[i].share;
                    if (n==17 && i==1) std::fill(share.end()-32,share.end(),0);
                    if (n==17 && i==10) { share[0]=255; share[1]|=15; }
                    scheduler.submit(g,std::move(share),SchedulerClock::now(),[&,i](ScheduledResult r) {
                        ++completed;
                        if (n==17 && (i==1 || i==10)) {
                            if (r.result || r.status!=CompletionStatus::failed) throw std::runtime_error("malformed peer");
                            return;
                        }
                        if (!r.result || r.status!=CompletionStatus::success || r.token) throw std::runtime_error("lost lane");
                        auto peer=finish(g,Backend::openssl,std::move(clients[i]),r.result->share);
                        if (!(peer.shared_secret==r.result->shared_secret) ||
                            (cooperative ? r.result->derived_key.size()!=0 : !(peer.derived_key==r.result->derived_key)))
                            throw std::runtime_error("MB8 hybrid mismatch");
                    });
                }
                scheduler.drain();
                if (completed!=n || scheduler.outstanding()) throw std::runtime_error("missing callback");
            }
            if (!scheduler.stats().mb8_batches || scheduler.stats().gpu_requests) throw std::runtime_error("unexpected route");
        }
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
