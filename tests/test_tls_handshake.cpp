#include "hykem/tls_bio.hpp"

#include <openssl/err.h>
#include <openssl/sslerr.h>
#include <openssl/x509_vfy.h>

#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check_record_rejection(const hykem::TlsBioContexts& contexts) {
    try {
        contexts.handshake(hykem::TlsTamper::ServerHandshakeRecord);
    } catch (const hykem::TlsHandshakeError& failure) {
        if (failure.ssl_reason() != SSL_R_DECRYPTION_FAILED_OR_BAD_RECORD_MAC) {
            throw;
        }
        if (ERR_peek_error() != 0) {
            throw std::runtime_error("TLS rejection left stale OpenSSL errors");
        }
        return;
    }
    throw std::runtime_error("client accepted a modified protected handshake record");
}

void check_hostname_verification(const std::string& cert_directory) {
    const hykem::TlsBioContexts contexts("X25519MLKEM768", cert_directory, "wrong.hykem.test");
    try {
        contexts.handshake();
    } catch (const hykem::TlsHandshakeError& failure) {
        if (failure.verify_result() != X509_V_ERR_HOSTNAME_MISMATCH) {
            throw;
        }
        return;
    }
    throw std::runtime_error("client accepted a certificate for the wrong hostname");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: test_tls_handshake CERT_DIRECTORY\n";
        return 2;
    }
    try {
        for (const char* group : {"X25519MLKEM768", "SecP256r1MLKEM768",
                                  "SecP384r1MLKEM1024"}) {
            const hykem::TlsBioContexts contexts(group, argv[1]);
            contexts.check_application_data();
            check_record_rejection(contexts);
            contexts.handshake();
            std::cout << group << " verified TLS 1.3, exporters, application data, and record rejection\n";
        }
        check_hostname_verification(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
