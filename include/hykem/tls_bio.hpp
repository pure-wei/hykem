#pragma once

#include <openssl/ssl.h>

#include <memory>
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

class TlsBioContexts {
public:
    TlsBioContexts(std::string group, const std::string& cert_directory,
                   std::string server_name = tls_server_name);

    // Each call starts two new TLS connections with fresh ephemeral keys.
    void handshake(TlsTamper tamper = TlsTamper::None) const;
    void check_application_data() const;

private:
    using Context = std::unique_ptr<SSL_CTX, decltype(&SSL_CTX_free)>;
    using Connection = std::unique_ptr<SSL, decltype(&SSL_free)>;

    struct Session {
        Connection client;
        Connection server;
    };

    Session connect(TlsTamper tamper) const;

    std::string group_;
    std::string server_name_;
    Context client_;
    Context server_;
};

}  // namespace hykem
