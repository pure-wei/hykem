#pragma once

#include "hykem/spec.hpp"

#include <openssl/ssl.h>

#include <chrono>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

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

struct TlsConcurrentStats {
    std::size_t completed = 0;
    std::size_t provider_submissions = 0;
    std::size_t async_pauses = 0;
};

class TlsBioContexts {
public:
    TlsBioContexts(std::string group, const std::string& cert_directory,
                   std::string server_name = tls_server_name);

    // Each call starts two new TLS connections with fresh ephemeral keys.
    void handshake(TlsTamper tamper = TlsTamper::None) const;
    void check_application_data() const;

    // Optional Group A server provider. submit() must eventually call its
    // completion once; progress() drives the scheduler on this thread.
    TlsConcurrentStats handshake_concurrent(std::size_t connections, std::chrono::microseconds timeout,
                                            std::chrono::microseconds poll_interval,
                                            TlsKemSubmit submit = {}, std::function<bool()> progress = {}) const;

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
