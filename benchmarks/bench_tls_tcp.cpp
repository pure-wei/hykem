// Independent client and server processes, two physical cores each. Only
// loopback is permitted. The client times fresh connections through a verified
// application response. No simulated delay or resumption.
#include "hykem/tls_bio.hpp"
#ifdef HYKEM_EXTERNAL_TLS
#include <openssl/hmac.h>
#else
#include "hykem/scheduler.hpp"
#include "hykem/reverse_split.hpp"
#include "async_kem_provider.hpp"
#include <openssl/async.h>
#endif
#include <openssl/err.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <csignal>
#include <ctime>
#include <iostream>
#include <string_view>
#include <thread>
#include <utility>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <unistd.h>

namespace {
using namespace hykem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
constexpr auto group = Group::x25519_mlkem768;
constexpr auto group_name = "X25519MLKEM768";
constexpr unsigned lanes = 2;
using Ssl = std::unique_ptr<SSL,decltype(&SSL_free)>;
using Ctx = std::unique_ptr<SSL_CTX,decltype(&SSL_CTX_free)>;
#ifndef HYKEM_EXTERNAL_TLS
using Provider = std::unique_ptr<OSSL_PROVIDER,decltype(&OSSL_PROVIDER_unload)>;
#endif
struct Fd {
    int fd = -1;
    explicit Fd(int value=-1):fd(value) {}
    ~Fd() { if (fd>=0) close(fd); }
    Fd(Fd&& x) noexcept : fd(std::exchange(x.fd,-1)) {}
};
void check(bool b, const char* what) {
    if (!b) { ERR_print_errors_fp(stderr); throw std::runtime_error(what); }
}
double us(Clock::duration d) { return std::chrono::duration<double,std::micro>(d).count(); }

sockaddr_in address(unsigned port) {
    check(port<=65535,"invalid loopback port");
    sockaddr_in a{};
    a.sin_family=AF_INET;
    a.sin_addr.s_addr=htonl(INADDR_LOOPBACK);
    a.sin_port=htons(port);
    return a;
}
unsigned listen_local(Fd& listener) {
    auto a=address(0);
    listener.fd=socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0);
    socklen_t length=sizeof(a);
    check(listener.fd>=0 && !bind(listener.fd,reinterpret_cast<sockaddr*>(&a),length) &&
          !listen(listener.fd,1024) && !getsockname(listener.fd,reinterpret_cast<sockaddr*>(&a),&length),
          "create loopback listener");
    return ntohs(a.sin_port);
}

// SSL objects, including paused jobs, are owned by the thread that created them.
struct Endpoint {
#ifdef HYKEM_EXTERNAL_TLS
    Ctx ctx{nullptr,SSL_CTX_free};
    Endpoint(bool client, bool offload) {
        check(!client && !offload,"external builds are native servers only");
        const std::string certs=HYKEM_CERT_DIR;
        ctx.reset(SSL_CTX_new(TLS_method()));
        auto* c=ctx.get();
        // Only the OpenSSL client selects the suite. Verify both wire IDs below.
        const uint16_t id=SSL_GROUP_X25519_MLKEM768;
        check(c && SSL_CTX_set_min_proto_version(c,TLS1_3_VERSION) &&
              SSL_CTX_set_max_proto_version(c,TLS1_3_VERSION) &&
              SSL_CTX_set1_group_ids(c,&id,1),"external TLS 1.3 configuration");
#else
    std::unique_ptr<OSSL_LIB_CTX,decltype(&OSSL_LIB_CTX_free)> lib{nullptr,OSSL_LIB_CTX_free};
    Provider defaults{nullptr,OSSL_PROVIDER_unload}, custom{nullptr,OSSL_PROVIDER_unload};
    Ctx ctx{nullptr,SSL_CTX_free};
    tls_detail::AsyncProvider* provider=nullptr;
    Endpoint(bool client, bool offload) {
        const std::string certs=HYKEM_CERT_DIR;
        if (offload) {
            lib.reset(OSSL_LIB_CTX_new());
            check(lib && ASYNC_is_capable() &&
                  OSSL_PROVIDER_add_builtin(lib.get(),tls_detail::provider_name,tls_detail::provider_init)==1,
                  "register async KEM");
            defaults.reset(OSSL_PROVIDER_load(lib.get(),"default"));
            custom.reset(OSSL_PROVIDER_load(lib.get(),tls_detail::provider_name));
            check(defaults && custom,"load providers");
            provider=static_cast<tls_detail::AsyncProvider*>(OSSL_PROVIDER_get0_provider_ctx(custom.get()));
        }
        ctx.reset(SSL_CTX_new_ex(lib.get(),provider?"?provider=hykem_async":nullptr,
                                 client?TLS_client_method():TLS_server_method()));
        auto* c=ctx.get();
        check(c && SSL_CTX_set_min_proto_version(c,TLS1_3_VERSION) &&
              SSL_CTX_set_max_proto_version(c,TLS1_3_VERSION) && SSL_CTX_set_ciphersuites(c,tls_cipher_suite) &&
              SSL_CTX_set1_groups_list(c,group_name),"configure TLS 1.3");
#endif
        SSL_CTX_set_session_cache_mode(c,SSL_SESS_CACHE_OFF);
#ifndef HYKEM_EXTERNAL_TLS
        if (client) {
            SSL_CTX_set_verify(c,SSL_VERIFY_PEER,nullptr);
            check(SSL_CTX_load_verify_locations(c,(certs+"/ca.pem").c_str(),nullptr)==1,"test CA");
        } else
#endif
        {
            check(SSL_CTX_use_certificate_chain_file(c,(certs+"/server.pem").c_str())==1 &&
                  SSL_CTX_use_PrivateKey_file(c,(certs+"/server.key").c_str(),SSL_FILETYPE_PEM)==1 &&
                  SSL_CTX_check_private_key(c)==1 && SSL_CTX_set_num_tickets(c,0)==1,"test certificate");
#ifndef HYKEM_EXTERNAL_TLS
            if (provider) SSL_CTX_set_mode(c,SSL_MODE_ASYNC);
#endif
        }
    }
};

struct Session {
    Fd fd;
    Ssl ssl;
    bool paused=false;
    enum Phase { handshake, send_record, receive_record, done } phase=handshake;
    short events=0;
    SecretBytes tx{32}, expected{32}, received{32};
    Session(SSL_CTX* ctx,int listener,unsigned port,bool client)
        : fd(client?socket(AF_INET,SOCK_STREAM|SOCK_CLOEXEC,0):accept4(listener,nullptr,nullptr,SOCK_CLOEXEC)),
          ssl(SSL_new(ctx),SSL_free) {
        auto a=address(port);
        const int one=1;
        check(fd.fd>=0 && (!client || !connect(fd.fd,reinterpret_cast<sockaddr*>(&a),sizeof(a))) &&
              !setsockopt(fd.fd,IPPROTO_TCP,TCP_NODELAY,&one,sizeof(one)) &&
              !fcntl(fd.fd,F_SETFL,O_NONBLOCK) && ssl && SSL_set_fd(ssl.get(),fd.fd)==1,"TLS TCP connection");
#ifndef HYKEM_EXTERNAL_TLS
        if (client) {
            SSL_set_connect_state(ssl.get());
            check(SSL_set_tlsext_host_name(ssl.get(),tls_server_name) &&
                  X509_VERIFY_PARAM_set1_host(SSL_get0_param(ssl.get()),tls_server_name,0),"hostname");
        } else
#endif
        SSL_set_accept_state(ssl.get());
    }
    void proofs(bool client) {
        auto* s=ssl.get();
        check(SSL_version(s)==TLS1_3_VERSION && !SSL_session_reused(s) &&
#ifdef HYKEM_EXTERNAL_TLS
              SSL_get_group_id(s)==SSL_GROUP_X25519_MLKEM768 &&
              SSL_CIPHER_get_protocol_id(SSL_get_current_cipher(s))==0x1302,"external TLS negotiation");
#else
              SSL_get0_group_name(s) && std::string_view(SSL_get0_group_name(s))==group_name &&
              std::string_view(SSL_get_cipher_name(s))==tls_cipher_suite,"TLS negotiation");
        if (client) check(SSL_get0_peer_certificate(s) && SSL_get_verify_result(s)==X509_V_OK,"certificate");
#endif
        constexpr std::string_view label="EXPORTER-hykem-session-check";
        SecretBytes key(32);
        check(SSL_export_keying_material(s,key.data(),key.size(),label.data(),label.size(),nullptr,0,0)==1,
              "TLS exporter");
        for (bool sender : {false,true}) {
            const std::string_view message=sender?"hykem client message":"hykem server reply";
            auto& tag=sender==client?tx:expected;
#ifdef HYKEM_EXTERNAL_TLS
            unsigned n=0;
            check(HMAC(EVP_sha256(),key.data(),key.size(),
                       reinterpret_cast<const unsigned char*>(message.data()),message.size(),
                       tag.data(),&n) && n==tag.size(),"exporter proof");
#else
            size_t n=0;
            check(EVP_Q_mac(nullptr,"HMAC",nullptr,"SHA256",nullptr,key.data(),key.size(),
                            reinterpret_cast<const unsigned char*>(message.data()),message.size(),
                            tag.data(),tag.size(),&n) && n==tag.size(),"exporter proof");
#endif
        }
    }
    bool advance(bool client, bool async) {
        events=0;
        for (;;) {
            auto* s=ssl.get();
            ERR_clear_error();
            size_t n=0;
            int rc=0;
            if (phase==handshake) rc=SSL_do_handshake(s);
#ifdef HYKEM_EXTERNAL_TLS
            else {
                rc=phase==send_record?SSL_write(s,tx.data(),tx.size()):SSL_read(s,received.data(),received.size());
                if (rc>0) { n=rc; rc=1; }
            }
#else
            else if (phase==send_record) rc=SSL_write_ex(s,tx.data(),tx.size(),&n);
            else rc=SSL_read_ex(s,received.data(),received.size(),&n);
#endif
            if (rc!=1) {
                const int e=SSL_get_error(s,rc);
#ifndef HYKEM_EXTERNAL_TLS
                if (async && e==SSL_ERROR_WANT_ASYNC) { paused=true; return false; }
#endif
                if (e==SSL_ERROR_WANT_READ || e==SSL_ERROR_WANT_WRITE)
                    events=e==SSL_ERROR_WANT_READ?POLLIN:POLLOUT;
                else check(false,"TLS socket operation");
                return false;
            }
            if (phase==handshake) {
                proofs(client);
                phase=client?send_record:receive_record;
            } else if (phase==send_record) {
                check(n==tx.size(),"short application write");
                phase=client?receive_record:done;
            } else {
                check(n==expected.size() && !CRYPTO_memcmp(expected.data(),received.data(),n),"exporter mismatch");
                phase=client?done:send_record;
            }
            if (phase==done) return true;
        }
    }
};

struct Lane {
    Fd listener;
    unsigned port=0;
    std::vector<double> latencies;
    std::unique_ptr<Endpoint> endpoint;
#ifdef HYKEM_EXTERNAL_TLS
    void drive(unsigned total, unsigned window) {
        constexpr bool client=false;
#else
    void drive(unsigned total, unsigned window, HybridScheduler* scheduler, bool client) {
        auto* provider=endpoint->provider;
        if (provider) {
            provider->submit=[scheduler](Bytes input,TlsKemCompletion cb) {
                scheduler->submit(group,std::move(input),Clock::now(),[cb=std::move(cb)](ScheduledResult result) {
                    if (result.status!=CompletionStatus::success || !result.result ||
                        result.result->derived_key.size()) return cb(std::nullopt);
                    auto& output=*result.result;
                    cb(TlsKemResult{std::move(output.share),std::move(output.shared_secret)});
                });
            };
        }
        const auto signal=scheduler?scheduler->work_signal():nullptr;
#endif
        for (unsigned base=0;base<total;base+=window) {
            const auto start=Clock::now();
            auto ready=std::make_shared<std::vector<std::atomic<bool>>>(window);
            for (auto& bit:*ready) bit.store(false);
#ifndef HYKEM_EXTERNAL_TLS
            if (provider) provider->notify=[ready](size_t index) { ready->at(index).store(true); };
#endif
            std::vector<Session> sessions;
            sessions.reserve(window);
            std::vector<pollfd> fds(window);
            for (unsigned i=0;i<window;++i) {
                sessions.emplace_back(endpoint->ctx.get(),listener.fd,port,client);
                fds[i]={-1,0,0};
            }
            unsigned left=window;
            try {
                while (left) {
                    check(Clock::now()-start<15s,"TCP deadline");
#ifdef HYKEM_EXTERNAL_TLS
                    constexpr bool progress=false, async=false;
#else
                    const bool async=provider!=nullptr;
                    const auto ticket=signal?signal->ticket():0;
                    const bool progress=scheduler && scheduler->poll();
#endif
                    check(poll(fds.data(),fds.size(),0)>=0,"poll TCP");
                    bool ran=false;
                    for (unsigned i=0;i<window;++i) {
                        auto& x=sessions[i];
                        if (x.phase==Session::done) continue;
                        if (x.paused) {
                            if (!ready->at(i).exchange(false)) continue;
                            x.paused=false;
                        } else if (x.events && !fds[i].revents) continue;
#ifndef HYKEM_EXTERNAL_TLS
                        if (provider) provider->connection=i;
#endif
                        ran=true;
                        if (x.advance(client,async)) {
                            latencies.push_back(us(Clock::now()-start));
                            --left;
                        }
                        fds[i]={x.events?x.fd.fd:-1,x.events,0};
#ifndef HYKEM_EXTERNAL_TLS
                        if (scheduler && i%4==3) scheduler->poll();
#endif
                    }
                    if (!ran && !progress) {
#ifndef HYKEM_EXTERNAL_TLS
                        const auto paused=std::count_if(sessions.begin(),sessions.end(),
                            [](const Session& session) { return session.paused; });
                        if (paused) {
                            auto wake=std::min(start+15s,scheduler->next_wake());
                            // Mixed socket and KEM waits cannot share a poll fd.
                            // Bound socket deferral while waiting for a KEM signal.
                            if (static_cast<unsigned>(paused)<left)
                                wake=std::min(wake,Clock::now()+250us);
                            signal->wait_until(ticket,wake);
                        } else
#endif
                        {
                            check(poll(fds.data(),fds.size(),1000)>=0,"wait for TCP");
                        }
                    }
                }
            } catch (...) {
#ifndef HYKEM_EXTERNAL_TLS
                if (provider) {
                    provider->aborting=true;
                    for (auto& x:sessions) if (x.paused) SSL_do_handshake(x.ssl.get());
                }
#endif
                throw;
            }
        }
#ifndef HYKEM_EXTERNAL_TLS
        if (provider) check(provider->submissions==total,"bypassed async provider");
#endif
    }
};
} // namespace

int main(int argc,char** argv) {
    try {
        std::signal(SIGPIPE,SIG_IGN);
        alarm(45);
        check(argc==6,"usage: bench_tls_tcp client|native|forward|reverse|fixed64 connections concurrency port0|forward.yaml port1|reverse.yaml");
        const std::string mode=argv[1];
        const unsigned count=std::stoul(argv[2]), concurrency=std::stoul(argv[3]);
        const auto cpus=cpu_affinity();
        const bool client=mode=="client", offload=!client && mode!="native";
        const bool reverse=mode=="reverse" || mode=="fixed64";
        check((client || mode=="native" || mode=="forward" || reverse) && cpus.size()==lanes &&
              count && concurrency>=lanes && concurrency<=1024 && !(count%concurrency) && !(concurrency%lanes),
              "invalid mode or capacity");
        CpuWorkers workers(cpus);
#ifdef HYKEM_EXTERNAL_TLS
        check(mode=="native","external server mode");
#else
        std::unique_ptr<GpuBackend> gpu;
        std::unique_ptr<ReverseSplitBackend> rev;
        std::unique_ptr<HybridScheduler> scheduler;
        if (offload) {
            auto model=CostModel::load(argv[reverse?5:4]);
            if (reverse) rev=std::make_unique<ReverseSplitBackend>(model.buckets());
            else gpu=std::make_unique<GpuBackend>(GpuImplementation::cuda_v2,model.buckets(),false,group);
            SchedulerOptions cfg{mode=="fixed64"?SchedulingPolicy::fixed_batch_gpu:SchedulingPolicy::sla_hybrid,
                15'000'000,250,mode=="fixed64"?64u:16u,reverse?reverse_min_gpu_batch:4u,16,2,
                concurrency,2,10,.2,true,5000,reverse?reverse_gpu_reserve_us:1000u,false,HybridOutput::raw_secret};
            scheduler=std::make_unique<HybridScheduler>(workers,gpu.get(),model,cfg,rev.get());
        }
#endif
        std::array<Lane,lanes> sides;
        for (unsigned i=0;i<lanes;++i) {
            auto& side=sides[i];
            side.endpoint=std::make_unique<Endpoint>(client,offload);
            side.port=client?std::stoul(argv[4+i]):listen_local(side.listener);
        }
        if (!client) std::cout<<sides[0].port<<" "<<sides[1].port<<std::endl;
        auto start=Clock::now();
        auto cpu=std::clock();
#ifdef HYKEM_EXTERNAL_TLS
        workers.run_cooperative([&](size_t i) { sides[i].drive(count/lanes,concurrency/lanes); });
#else
        workers.run_cooperative([&](size_t i) {
            sides[i].drive(count/lanes,concurrency/lanes,scheduler.get(),client);
        });
        if (scheduler) scheduler->drain();
#endif
        const auto wall=us(Clock::now()-start);
#ifdef HYKEM_EXTERNAL_TLS
        const struct { unsigned gpu_requests=0, gpu_batches=0; } stats{};
#else
        const auto stats=scheduler?scheduler->stats():SchedulerStats{};
        if (offload) check(stats.gpu_requests+stats.cpu_requests==count &&
                           (mode!="fixed64" || stats.reverse_requests==count),"incomplete TCP requests");
#endif
        std::vector<double> latency;
        for (auto& lane:sides) latency.insert(latency.end(),lane.latencies.begin(),lane.latencies.end());
        check(latency.size()==count,"missing TLS responses");
        std::sort(latency.begin(),latency.end());
        auto percentile=[&](double q) {
            const double index=q*(count-1);
            auto i=static_cast<unsigned>(index);
            return latency[i]+(index-i)*(latency[std::min(i+1,count-1)]-latency[i]);
        };
        std::cout<<count*1e6/wall<<","<<percentile(.50)<<","<<percentile(.95)<<","<<percentile(.99)
                 <<","<<1e6*(std::clock()-cpu)/CLOCKS_PER_SEC/count<<","<<stats.gpu_requests<<","<<stats.gpu_batches<<"\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
