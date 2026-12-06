#pragma once

#include "hykem/spec.hpp"
#include "hykem/cpu_workers.hpp"

#include <openssl/ssl.h>

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace hykem {

inline constexpr char tls_cipher_suite[] = "TLS_AES_256_GCM_SHA384";
inline constexpr char tls_server_name[] = "hykem.test";

enum class TlsTamper { None, ServerHandshakeRecord };

class TlsHandshakeError : public std::runtime_error {
public:
    TlsHandshakeError(const std::string& message, int ssl_reason, long verify_result);

    int ssl_reason() const noexcept { return ssl_reason_; }
    long verify_result() const noexcept { return verify_result_; }

private:
    int ssl_reason_;
    long verify_result_;
};

struct TlsKemResult {
    Bytes share;
    SecretBytes shared_secret;
};

using TlsKemCompletion = std::function<void(std::optional<TlsKemResult>)>;
using TlsKemSubmit = std::function<void(Bytes, TlsKemCompletion)>;

struct TlsAsyncDrive {
    std::shared_ptr<WorkSignal> signal;
    std::function<WorkSignal::Time()> next_wake;
};

struct TlsHandshakeSample {
    // Admission to successful certificate, exporter and application record checks.
    double wall_us;
    // Time inside the built-in X.509 chain and hostname verification.
    double cert_verify_us;
    // Outgoing ClientHello to outgoing ServerHello, including server KEX and any ASYNC wait.
    double negotiation_us;
    // Server receipt of ClientHello to outgoing ServerHello. Excludes the
    // incoming link delay and includes server KEX, batching, and ASYNC wait.
    double server_negotiation_us;
    // Sum of nominal one-way delays for this connection's handshake flights.
    double injected_link_us;
};

struct TlsConcurrentStats {
    std::size_t completed = 0;
    std::size_t provider_submissions = 0;
    std::size_t async_pauses = 0;
    std::size_t async_resumes = 0;
    std::size_t idle_waits = 0;
    std::uint64_t progress_cpu_ns = 0;
    std::vector<TlsHandshakeSample> samples;
};

class TlsBioContexts {
public:
    TlsBioContexts(std::string group, const std::string& cert_directory,
                   std::string server_name = tls_server_name);

    // Each call starts two new TLS connections with fresh ephemeral keys.
    void handshake(TlsTamper tamper = TlsTamper::None) const;
    void check_application_data() const;

    // Optional RFC 10024 server provider. submit() must eventually call its
    // completion once; progress() drives the scheduler on this thread.
    // max_in_flight admits connections in bounded windows. Zero uses one window.
    // Each handshake flight reaches its peer after half the configured RTT.
    TlsConcurrentStats handshake_concurrent(std::size_t connections, std::chrono::microseconds timeout,
                                            std::chrono::microseconds poll_interval,
                                            TlsKemSubmit submit = {}, std::function<bool()> progress = {},
                                            std::size_t max_in_flight = 0, bool sample_phases = false,
                                            const TlsAsyncDrive& drive = {}, std::chrono::microseconds rtt = {}) const;

    // The workers share the scheduler, while a paused OpenSSL job stays on
    // its owning worker. Async parallel callers supply cooperative progress.
    TlsConcurrentStats handshake_parallel(CpuWorkers& workers, std::size_t connections,
                                          std::size_t max_in_flight, std::chrono::microseconds timeout,
                                          bool sample_phases, const TlsKemSubmit& submit = {},
                                          const std::function<bool()>& progress = {}, const TlsAsyncDrive& drive = {},
                                          std::chrono::microseconds rtt = {}) const;

private:
    using Context = std::unique_ptr<SSL_CTX, decltype(&SSL_CTX_free)>;
    using Connection = std::unique_ptr<SSL, decltype(&SSL_free)>;

    struct Session {
        Connection client;
        Connection server;
    };

    Session create_session(SSL_CTX* server_context) const;
    Session connect(TlsTamper tamper) const;

    std::string group_;
    std::string server_name_;
    std::string cert_directory_;
    Context client_;
    Context server_;
};

}  // namespace hykem
