#include "hykem/tls_bio.hpp"
#include "async_kem_provider.hpp"

#include <openssl/async.h>

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/tls1.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <string_view>
#include <utility>
#include <vector>
#include <thread>

namespace hykem {
namespace {

std::string message_with_errors(std::string action, int* first_ssl_reason = nullptr) {
    for (unsigned long error = ERR_get_error(); error != 0; error = ERR_get_error()) {
        if (first_ssl_reason != nullptr && *first_ssl_reason == 0 && ERR_GET_LIB(error) == ERR_LIB_SSL) {
            *first_ssl_reason = ERR_GET_REASON(error);
        }
        char description[256];
        ERR_error_string_n(error, description, sizeof(description));
        action += " [";
        action += description;
        action += ']';
    }
    return action;
}

void require(bool success, const char* action) {
    if (!success) {
        throw std::runtime_error(message_with_errors(action));
    }
}

void set_up_context(SSL_CTX* context, const std::string& group) {
    require(context != nullptr, "allocate TLS context");
    require(SSL_CTX_set_min_proto_version(context, TLS1_3_VERSION) == 1,
            "set TLS 1.3 minimum protocol version");
    require(SSL_CTX_set_max_proto_version(context, TLS1_3_VERSION) == 1,
            "set TLS 1.3 maximum protocol version");
    require(SSL_CTX_set_ciphersuites(context, tls_cipher_suite) == 1,
            "set TLS 1.3 cipher suite");
    if (SSL_CTX_set1_groups_list(context, group.c_str()) != 1) {
        throw std::runtime_error(message_with_errors("set TLS group " + group));
    }
    SSL_CTX_set_session_cache_mode(context, SSL_SESS_CACHE_OFF);
}

void load_server_identity(SSL_CTX* context, const std::filesystem::path& directory) {
    require(SSL_CTX_use_certificate_chain_file(context, (directory / "server.pem").c_str()) == 1,
            "load test server certificate");
    require(SSL_CTX_use_PrivateKey_file(context, (directory / "server.key").c_str(), SSL_FILETYPE_PEM) == 1,
            "load test server key");
    require(SSL_CTX_check_private_key(context) == 1, "match test server key to certificate");
    require(SSL_CTX_set_num_tickets(context, 0) == 1, "disable TLS session tickets");
}

using MemoryBio = std::unique_ptr<BIO, decltype(&BIO_free)>;

MemoryBio new_memory_bio() {
    MemoryBio bio(BIO_new(BIO_s_mem()), BIO_free);
    require(bio != nullptr, "allocate memory BIO");
    BIO_set_mem_eof_return(bio.get(), -1);
    return bio;
}

void attach_memory_bios(SSL* ssl) {
    require(ssl != nullptr, "allocate TLS connection");
    auto input = new_memory_bio();
    auto output = new_memory_bio();
    SSL_set_bio(ssl, input.release(), output.release());
}

bool advance_handshake(SSL* ssl, const char* endpoint, bool* paused = nullptr) {
    if (paused) *paused = false;
    if (SSL_is_init_finished(ssl)) {
        return true;
    }
    ERR_clear_error();
    const int result = SSL_do_handshake(ssl);
    if (result == 1) {
        return true;
    }
    const int error = SSL_get_error(ssl, result);
    if (paused && error == SSL_ERROR_WANT_ASYNC) {
        *paused = true;
        return false;
    }
    if (error == SSL_ERROR_WANT_READ || error == SSL_ERROR_WANT_WRITE) {
        return false;
    }
    const long verification = SSL_get_verify_result(ssl);
    int reason = 0;
    auto message = message_with_errors(std::string(endpoint) + " TLS handshake failed", &reason);
    throw TlsHandshakeError(message, reason, verification);
}

bool corrupt_first_protected_record(std::vector<unsigned char>& flight) {
    constexpr std::size_t header_size = SSL3_RT_HEADER_LENGTH;
    for (std::size_t offset = 0; offset + header_size <= flight.size();) {
        const std::size_t length = (static_cast<std::size_t>(flight[offset + 3]) << 8)
                                   | flight[offset + 4];
        const std::size_t next = offset + header_size + length;
        if (next > flight.size()) {
            throw std::runtime_error("incomplete TLS record in server handshake flight");
        }
        // TLS 1.3 encrypted handshake records carry the outer application_data type.
        if (flight[offset] == SSL3_RT_APPLICATION_DATA && length != 0) {
            flight[next - 1] ^= 1;
            return true;
        }
        offset = next;
    }
    return false;
}

void deliver_records(SSL* peer, const void* data, std::size_t size) {
    std::size_t written = 0;
    require(BIO_write_ex(SSL_get_rbio(peer), data, size, &written) == 1 && written == size,
            "relay TLS records to peer memory BIO");
}

bool relay(SSL* from, SSL* to, bool* corrupt_record = nullptr) {
    BIO* output = SSL_get_wbio(from);
    char* pending = nullptr;
    const long size = BIO_get_mem_data(output, &pending);
    require(size >= 0, "read pending TLS records");
    if (size == 0) {
        return false;
    }

    const void* data = pending;
    std::vector<unsigned char> modified;
    if (corrupt_record != nullptr && *corrupt_record) {
        modified.assign(pending, pending + size);
        if (corrupt_first_protected_record(modified)) {
            data = modified.data();
            *corrupt_record = false;
        }
    }
    deliver_records(to, data, static_cast<std::size_t>(size));
    require(BIO_reset(output) == 1, "clear relayed TLS records");
    return true;
}

void verify_session(SSL* ssl, const std::string& expected_group) {
    const char* group = SSL_get0_group_name(ssl);
    require(group != nullptr && expected_group == group, "unexpected negotiated TLS group");
    require(SSL_version(ssl) == TLS1_3_VERSION, "unexpected TLS protocol version");
    require(std::string_view(SSL_get_cipher_name(ssl)) == tls_cipher_suite,
            "unexpected negotiated TLS cipher suite");
    require(SSL_session_reused(ssl) == 0, "unexpected resumed TLS session");
}

void verify_exporters(SSL* client, SSL* server) {
    struct KeyingMaterial {
        std::array<unsigned char, 32> bytes{};
        ~KeyingMaterial() { OPENSSL_cleanse(bytes.data(), bytes.size()); }
    } client_key, server_key;
    constexpr std::string_view label = "EXPORTER-hykem-session-check";
    require(SSL_export_keying_material(client, client_key.bytes.data(), client_key.bytes.size(),
                                       label.data(), label.size(), nullptr, 0, 0) == 1,
            "export client TLS keying material");
    require(SSL_export_keying_material(server, server_key.bytes.data(), server_key.bytes.size(),
                                       label.data(), label.size(), nullptr, 0, 0) == 1,
            "export server TLS keying material");
    require(CRYPTO_memcmp(client_key.bytes.data(), server_key.bytes.data(), client_key.bytes.size()) == 0,
            "client and server TLS exporters differ");
}

void exchange(SSL* from, SSL* to, std::string_view message) {
    std::size_t written = 0;
    require(SSL_write_ex(from, message.data(), message.size(), &written) == 1
                && written == message.size(),
            "write TLS application data");
    require(relay(from, to), "no TLS application records to relay");
    std::array<char, 64> received{};
    std::size_t received_size = 0;
    require(SSL_read_ex(to, received.data(), received.size(), &received_size) == 1,
            "read TLS application data");
    require(std::string_view(received.data(), received_size) == message,
            "received TLS application data differs from the sent message");
}

using Clock = std::chrono::steady_clock;

struct PhaseTiming {
    Clock::time_point client_hello{}, server_received_hello{}, server_hello{};
    Clock::duration cert_verify{};
    bool verified = false;
};

int phase_index() {
    static const int index = SSL_get_ex_new_index(0, nullptr, nullptr, nullptr, nullptr);
    return index;
}

int verify_certificate(X509_STORE_CTX* store, void*) {
    auto* ssl = static_cast<SSL*>(X509_STORE_CTX_get_ex_data(store, SSL_get_ex_data_X509_STORE_CTX_idx()));
    const auto index = phase_index();
    auto* phases = ssl && index >= 0 ? static_cast<PhaseTiming*>(SSL_get_ex_data(ssl, index)) : nullptr;
    if (!phases) return X509_verify_cert(store);
    const auto start = Clock::now();
    const int result = X509_verify_cert(store);
    phases->cert_verify += Clock::now() - start;
    phases->verified = true;
    return result;
}

void record_hello(int write, int, int content_type, const void* data,
                  std::size_t bytes, SSL*, void* arg) {
    if (content_type != SSL3_RT_HANDSHAKE || bytes == 0) return;
    const auto type = *static_cast<const unsigned char*>(data);
    auto& phases = *static_cast<PhaseTiming*>(arg);
    // Each context offers exactly one group, with the matching client key share.
    // The interval includes normal server-side key encapsulation and ASYNC waits.
    if (type == SSL3_MT_CLIENT_HELLO) {
        auto& stamp = write ? phases.client_hello : phases.server_received_hello;
        if (stamp == Clock::time_point{}) stamp = Clock::now();
    } else if (write && type == SSL3_MT_SERVER_HELLO && phases.server_hello == Clock::time_point{}) {
        phases.server_hello = Clock::now();
    }
}

void measure_phases(SSL* client, SSL* server, PhaseTiming& phases) {
    const auto index = phase_index();
    require(index >= 0 && SSL_set_ex_data(client, index, &phases) == 1, "attach TLS phase timings");
    for (auto* ssl : {client, server}) {
        SSL_set_msg_callback(ssl, record_hello);
        SSL_set_msg_callback_arg(ssl, &phases);
    }
}

double microseconds(Clock::duration value) {
    return std::chrono::duration<double, std::micro>(value).count();
}

}  // namespace

TlsHandshakeError::TlsHandshakeError(const std::string& message, int ssl_reason, long verify_result)
    : std::runtime_error(message), ssl_reason_(ssl_reason), verify_result_(verify_result) {}

TlsBioContexts::TlsBioContexts(std::string group, const std::string& cert_directory,
                               std::string server_name)
    : group_(std::move(group)), server_name_(std::move(server_name)),
      cert_directory_(std::filesystem::absolute(cert_directory).string()),
      client_(SSL_CTX_new(TLS_client_method()), SSL_CTX_free),
      server_(SSL_CTX_new(TLS_server_method()), SSL_CTX_free) {
    if (server_name_.empty() || server_name_.find('\0') != std::string::npos) {
        throw std::invalid_argument("TLS certificate hostname must be nonempty and contain no NUL");
    }
    const std::filesystem::path directory(cert_directory_);
    set_up_context(client_.get(), group_);
    set_up_context(server_.get(), group_);
    SSL_CTX_set_verify(client_.get(), SSL_VERIFY_PEER, nullptr);
    SSL_CTX_set_cert_verify_callback(client_.get(), verify_certificate, nullptr);
    require(X509_VERIFY_PARAM_set1_host(SSL_CTX_get0_param(client_.get()), server_name_.data(),
                                        server_name_.size()) == 1,
            "set TLS certificate hostname");
    require(SSL_CTX_load_verify_locations(client_.get(), (directory / "ca.pem").c_str(), nullptr) == 1,
            "load test CA certificate");
    load_server_identity(server_.get(), directory);
}

TlsBioContexts::Session TlsBioContexts::create_session(SSL_CTX* server_context) const {
    ERR_clear_error();
    Session session{{SSL_new(client_.get()), SSL_free}, {SSL_new(server_context), SSL_free}};
    SSL* client = session.client.get();
    SSL* server = session.server.get();
    attach_memory_bios(client);
    attach_memory_bios(server);
    SSL_set_connect_state(client);
    SSL_set_accept_state(server);
    require(SSL_set_tlsext_host_name(client, server_name_.c_str()) == 1, "set TLS server name");
    return session;
}

TlsBioContexts::Session TlsBioContexts::connect(TlsTamper tamper) const {
    auto session = create_session(server_.get());
    SSL* client = session.client.get();
    SSL* server = session.server.get();
    bool corrupt_record = tamper == TlsTamper::ServerHandshakeRecord;
    for (int step = 0; step < 16; ++step) {
        const bool client_done = advance_handshake(client, "client");
        const bool client_relayed = relay(client, server);
        const bool server_done = advance_handshake(server, "server");
        const bool server_relayed = relay(server, client, &corrupt_record);
        if (client_done && server_done) {
            verify_session(client, group_);
            verify_session(server, group_);
            require(SSL_get0_peer_certificate(client) != nullptr
                        && SSL_get_verify_result(client) == X509_V_OK,
                    "client did not verify the server certificate");
            return session;
        }
        require(client_relayed || server_relayed, "TLS memory BIO handshake made no progress");
    }
    throw std::runtime_error("TLS memory BIO handshake exceeded its progress bound");
}

void TlsBioContexts::handshake(TlsTamper tamper) const {
    connect(tamper);
}

void TlsBioContexts::check_application_data() const {
    const auto session = connect(TlsTamper::None);
    SSL* client = session.client.get();
    SSL* server = session.server.get();
    verify_exporters(client, server);
    exchange(client, server, "hykem client message");
    exchange(server, client, "hykem server reply");
}

TlsConcurrentStats TlsBioContexts::handshake_concurrent(
    std::size_t connections, std::chrono::microseconds timeout, std::chrono::microseconds poll_interval,
    TlsKemSubmit submit, std::function<bool()> progress, std::size_t max_in_flight, bool sample_phases,
    const TlsAsyncDrive& drive, std::chrono::microseconds rtt) const {
    if (connections == 0 || timeout.count() <= 0 || poll_interval.count() <= 0 || rtt.count() < 0 ||
        (submit && (!progress || !ASYNC_is_capable()))) {
        throw std::invalid_argument("invalid concurrent TLS or async provider configuration");
    }
    using LibCtx = std::unique_ptr<OSSL_LIB_CTX, decltype(&OSSL_LIB_CTX_free)>;
    using Provider = std::unique_ptr<OSSL_PROVIDER, decltype(&OSSL_PROVIDER_unload)>;
    LibCtx library(nullptr, OSSL_LIB_CTX_free);
    Provider defaults(nullptr, OSSL_PROVIDER_unload), async(nullptr, OSSL_PROVIDER_unload);
    Context async_server(nullptr, SSL_CTX_free);
    tls_detail::AsyncProvider* provider = nullptr;
    if (submit) {
        parse_group(group_);
        library.reset(OSSL_LIB_CTX_new());
        require(library != nullptr, "allocate isolated TLS server library context");
        require(OSSL_PROVIDER_add_builtin(library.get(),tls_detail::provider_name,tls_detail::provider_init)==1,
                "register HyKEM async server provider");
        defaults.reset(OSSL_PROVIDER_load(library.get(),"default"));
        async.reset(OSSL_PROVIDER_load(library.get(),tls_detail::provider_name));
        require(defaults && async, "load TLS server providers");
        provider = static_cast<tls_detail::AsyncProvider*>(OSSL_PROVIDER_get0_provider_ctx(async.get()));
        provider->submit = std::move(submit);
        async_server.reset(SSL_CTX_new_ex(library.get(),"?provider=hykem_async",TLS_server_method()));
        set_up_context(async_server.get(),group_);
        // Load EVP_PKEYs into this library context. Sharing a certificate
        // key object across contexts can leave cached provider exports on
        // the original synchronous context after this provider is unloaded.
        load_server_identity(async_server.get(), cert_directory_);
        SSL_CTX_set_mode(async_server.get(),SSL_MODE_ASYNC);
    }

    struct ConnectionPair {
        PhaseTiming phases;
        Session session;
        Clock::duration injected_link{};
        std::size_t pending_flights = 0;
        bool paused = false;
        bool runnable = true;
        bool complete = false;
    };
    struct Flight {
        Clock::time_point delivery;
        std::size_t id;
        SSL* peer;
        std::vector<char> records;
    };
    struct ReadyQueue {
        explicit ReadyQueue(std::size_t capacity, std::shared_ptr<WorkSignal> wake)
            : signal(std::move(wake)) { ids.reserve(capacity); }
        void push(std::size_t id) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                ids.push_back(id);
            }
            if (signal) signal->notify();
        }
        std::optional<std::size_t> pop() {
            std::lock_guard<std::mutex> lock(mutex);
            if (next == ids.size()) return {};
            return ids[next++];
        }
        std::mutex mutex;
        std::vector<std::size_t> ids;
        std::size_t next = 0;
        std::shared_ptr<WorkSignal> signal;
    };
    std::vector<ConnectionPair> sessions;
    std::deque<Flight> flights;
    const auto hop = std::chrono::duration_cast<Clock::duration>(rtt) / 2;
    const auto send_handshake = [&](SSL* from, SSL* peer, std::size_t id) {
        if (hop == Clock::duration::zero()) return relay(from, peer);
        BIO* output = SSL_get_wbio(from);
        char* pending = nullptr;
        const auto size = BIO_get_mem_data(output, &pending);
        require(size >= 0, "read pending TLS flight");
        if (size == 0) return false;
        std::vector<char> records(pending, pending + size);
        require(BIO_reset(output) == 1, "clear queued TLS flight from memory BIO");
        flights.push_back({Clock::now() + hop, id, peer, std::move(records)});
        ++sessions[id].pending_flights;
        return true;
    };
    const auto window = max_in_flight == 0 ? connections : std::min(connections, max_in_flight);
    sessions.reserve(window);
    auto* ctx = async_server ? async_server.get() : server_.get();
    const auto deadline = Clock::now() + timeout;
    TlsConcurrentStats stats;
    if (sample_phases) stats.samples.reserve(connections);
    const auto advance_scheduler = [&] {
        if (!progress) return false;
        const auto start = sample_phases ? current_thread_cpu_ns() : 0;
        const auto advanced = progress();
        if (sample_phases) stats.progress_cpu_ns += current_thread_cpu_ns() - start;
        return advanced;
    };
    try {
        while (stats.completed < connections) {
            const auto admitted = Clock::now();
            const auto count = std::min(window, connections - stats.completed);
            const auto window_end = stats.completed + count;
            std::deque<std::size_t> runnable;
            std::shared_ptr<ReadyQueue> ready;
            if (provider) {
                ready = std::make_shared<ReadyQueue>(count, drive.signal);
                provider->notify = [ready](std::size_t id) { ready->push(id); };
            }
            for (std::size_t i = 0; i < count; ++i) {
                auto& item = sessions.emplace_back(ConnectionPair{{}, create_session(ctx)});
                if (sample_phases) measure_phases(item.session.client.get(), item.session.server.get(), item.phases);
                runnable.push_back(i);
            }
            unsigned steps = 0;
            while (stats.completed < window_end) {
                const auto now = Clock::now();
                if (now >= deadline) throw std::runtime_error("concurrent TLS deadline expired");
                const auto ticket = drive.signal ? drive.signal->ticket() : 0;
                // Every flight has the same one-way delay, keeping the worker's
                // release queue in send order across independently paced peers.
                while (!flights.empty() && flights.front().delivery <= now) {
                    const auto& flight = flights.front();
                    auto& item = sessions[flight.id];
                    deliver_records(flight.peer, flight.records.data(), flight.records.size());
                    --item.pending_flights;
                    item.injected_link += hop;
                    if (!item.runnable) {
                        item.runnable = true;
                        runnable.push_back(flight.id);
                    }
                    flights.pop_front();
                }
                std::optional<std::size_t> id;
                if (ready) {
                    while ((id = ready->pop()) && !sessions[*id].paused) {}
                }
                const bool resuming = id.has_value();
                if (!id && !runnable.empty()) {
                    id = runnable.front();
                    runnable.pop_front();
                    sessions[*id].runnable = false;
                }
                if (!id) {
                    if (advance_scheduler()) continue;
                    ++stats.idle_waits;
                    auto wake = flights.empty() ? deadline : std::min(deadline, flights.front().delivery);
                    if (drive.signal) {
                        if (drive.next_wake) wake = std::min(wake, drive.next_wake());
                        drive.signal->wait_until(ticket, wake);
                    } else {
                        if (provider) wake = std::min(wake, Clock::now() + poll_interval);
                        std::this_thread::sleep_until(wake);
                    }
                    continue;
                }
                auto& item = sessions[*id];
                if (item.complete) continue;
                SSL* client = item.session.client.get();
                SSL* server = item.session.server.get();
                const auto client_done = advance_handshake(client,"client");
                const bool client_relayed = send_handshake(client, server, *id);
                bool server_done = false;
                if (!item.paused || resuming) {
                    if (provider) provider->connection = *id;
                    stats.async_resumes += item.paused;
                    server_done = advance_handshake(server,"server",provider ? &item.paused : nullptr);
                    stats.async_pauses += item.paused;
                }
                const bool server_relayed = send_handshake(server, client, *id);
                if (client_done && server_done) {
                    require(item.pending_flights == 0, "TLS finished with undelivered handshake flights");
                    verify_session(client,group_);
                    verify_session(server,group_);
                    require(SSL_get0_peer_certificate(client) && SSL_get_verify_result(client)==X509_V_OK,
                            "client did not verify server certificate");
                    verify_exporters(client,server);
                    exchange(client,server,"hykem client message");
                    exchange(server,client,"hykem server reply");
                    if (sample_phases) {
                        const auto verified = Clock::now();
                        const auto& phase = item.phases;
                        require(phase.verified && phase.client_hello != Clock::time_point{} &&
                                phase.server_received_hello >= phase.client_hello &&
                                phase.server_hello >= phase.server_received_hello, "missing TLS phase timing events");
                        stats.samples.push_back({microseconds(verified - admitted), microseconds(phase.cert_verify),
                                                 microseconds(phase.server_hello - phase.client_hello),
                                                 microseconds(phase.server_hello - phase.server_received_hello),
                                                 microseconds(item.injected_link)});
                    }
                    item.complete = true;
                    ++stats.completed;
                } else if (!item.paused) {
                    require(client_relayed || server_relayed || item.pending_flights != 0,
                            "TLS memory BIO handshake made no progress");
                    if (hop == Clock::duration::zero()) runnable.push_back(*id);
                }
                // Give the common pool a turn during a busy BIO window too.
                if (++steps == 4) {
                    advance_scheduler();
                    steps = 0;
                }
            }
            sessions.clear();
        }
    } catch (...) {
        // Parked frames are resumed only on their owner, even when aborting.
        if (provider) {
            provider->aborting = true;
            for (auto& item : sessions) if (item.paused) SSL_do_handshake(item.session.server.get());
        }
        throw;
    }
    stats.provider_submissions = provider ? provider->submissions : 0;
    if (provider && stats.provider_submissions != connections) {
        throw std::runtime_error("server TLS did not select the HyKEM KEM provider");
    }
    return stats;
}

TlsConcurrentStats TlsBioContexts::handshake_parallel(
    CpuWorkers& workers, std::size_t connections, std::size_t max_in_flight,
    std::chrono::microseconds timeout, bool sample_phases, const TlsKemSubmit& submit,
    const std::function<bool()>& progress, const TlsAsyncDrive& drive, std::chrono::microseconds rtt) const {
    const auto lanes = workers.size();
    if (connections < max_in_flight || max_in_flight < lanes || (submit && (!drive.signal || !drive.next_wake))) {
        throw std::invalid_argument("parallel TLS requires one connection per worker and cooperative async progress");
    }
    std::vector<TlsConcurrentStats> stats(lanes);
    workers.run_cooperative([&](std::size_t lane) {
        const auto share = [&](std::size_t total) { return total / lanes + (lane < total % lanes); };
        stats[lane] = handshake_concurrent(share(connections), timeout, std::chrono::microseconds(10),
                                           submit, progress, share(max_in_flight), sample_phases, drive, rtt);
    });
    TlsConcurrentStats total;
    if (sample_phases) total.samples.reserve(connections);
    for (const auto& lane : stats) {
        total.completed += lane.completed;
        total.provider_submissions += lane.provider_submissions;
        total.async_pauses += lane.async_pauses;
        total.async_resumes += lane.async_resumes;
        total.idle_waits += lane.idle_waits;
        total.progress_cpu_ns += lane.progress_cpu_ns;
        total.samples.insert(total.samples.end(), lane.samples.begin(), lane.samples.end());
    }
    return total;
}

}  // namespace hykem
