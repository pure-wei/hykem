#include "hykem/tls_bio.hpp"

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/tls1.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <string_view>
#include <utility>
#include <vector>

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

bool advance_handshake(SSL* ssl, const char* endpoint) {
    if (SSL_is_init_finished(ssl)) {
        return true;
    }
    ERR_clear_error();
    const int result = SSL_do_handshake(ssl);
    if (result == 1) {
        return true;
    }
    const int error = SSL_get_error(ssl, result);
    if (error == SSL_ERROR_WANT_READ) {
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
    std::size_t written = 0;
    require(BIO_write_ex(SSL_get_rbio(to), data, static_cast<std::size_t>(size), &written) == 1
                && written == static_cast<std::size_t>(size),
            "relay TLS records to peer memory BIO");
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

}  // namespace

TlsHandshakeError::TlsHandshakeError(const std::string& message, int ssl_reason, long verify_result)
    : std::runtime_error(message), ssl_reason_(ssl_reason), verify_result_(verify_result) {}

TlsBioContexts::TlsBioContexts(std::string group, const std::string& cert_directory,
                               std::string server_name)
    : group_(std::move(group)), server_name_(std::move(server_name)),
      client_(SSL_CTX_new(TLS_client_method()), SSL_CTX_free),
      server_(SSL_CTX_new(TLS_server_method()), SSL_CTX_free) {
    if (server_name_.empty() || server_name_.find('\0') != std::string::npos) {
        throw std::invalid_argument("TLS certificate hostname must be nonempty and contain no NUL");
    }
    const std::filesystem::path directory(cert_directory);
    set_up_context(client_.get(), group_);
    set_up_context(server_.get(), group_);
    SSL_CTX_set_verify(client_.get(), SSL_VERIFY_PEER, nullptr);
    require(X509_VERIFY_PARAM_set1_host(SSL_CTX_get0_param(client_.get()), server_name_.data(),
                                        server_name_.size()) == 1,
            "set TLS certificate hostname");
    require(SSL_CTX_load_verify_locations(client_.get(), (directory / "ca.pem").c_str(), nullptr) == 1,
            "load test CA certificate");
    require(SSL_CTX_use_certificate_chain_file(server_.get(), (directory / "server.pem").c_str()) == 1,
            "load test server certificate");
    require(SSL_CTX_use_PrivateKey_file(server_.get(), (directory / "server.key").c_str(),
                                        SSL_FILETYPE_PEM) == 1,
            "load test server key");
    require(SSL_CTX_check_private_key(server_.get()) == 1, "match test server key to certificate");
    require(SSL_CTX_set_num_tickets(server_.get(), 0) == 1, "disable TLS session tickets");
}

TlsBioContexts::Session TlsBioContexts::connect(TlsTamper tamper) const {
    ERR_clear_error();
    Session session{{SSL_new(client_.get()), SSL_free}, {SSL_new(server_.get()), SSL_free}};
    SSL* client = session.client.get();
    SSL* server = session.server.get();
    attach_memory_bios(client);
    attach_memory_bios(server);
    SSL_set_connect_state(client);
    SSL_set_accept_state(server);
    require(SSL_set_tlsext_host_name(client, server_name_.c_str()) == 1, "set TLS server name");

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

}  // namespace hykem
