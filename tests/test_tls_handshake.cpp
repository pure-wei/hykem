#include "hykem/tls_bio.hpp"
#include "hykem/hybrid_cpu.hpp"

#include <openssl/err.h>
#include <openssl/sslerr.h>
#include <openssl/x509_vfy.h>

#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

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

void check_delayed_samples(const hykem::TlsConcurrentStats& stats) {
    if (stats.completed != 3 || stats.samples.size() != 3) {
        throw std::runtime_error("missing verified samples from delayed TLS connections");
    }
    for (const auto& sample : stats.samples) {
        // ClientHello, the server handshake flight, and client Finished each
        // cross one hop before both endpoints can verify the session.
        if (sample.injected_link_us != 15'000 || sample.wall_us < sample.injected_link_us ||
            sample.negotiation_us - sample.server_negotiation_us < 5'000) {
            throw std::runtime_error("TLS flights arrived before their link delays elapsed");
        }
    }
}

void check_link_delay(const hykem::TlsBioContexts& contexts) {
    using namespace std::chrono_literals;
    check_delayed_samples(contexts.handshake_concurrent(3, 1s, 10us, {}, {}, 3, true, {}, 10ms));
}

void check_async_link_delay(const std::string& cert_directory) {
    using namespace std::chrono_literals;
    constexpr auto group = hykem::Group::x25519_mlkem768;
    const hykem::TlsBioContexts contexts("X25519MLKEM768", cert_directory);
    std::deque<std::pair<hykem::Bytes, hykem::TlsKemCompletion>> pending;
    const auto stats = contexts.handshake_concurrent(3, 1s, 10us,
        [&](hykem::Bytes share, hykem::TlsKemCompletion completion) {
            pending.emplace_back(std::move(share), std::move(completion));
        }, [&] {
            if (pending.empty()) return false;
            auto [share, completion] = std::move(pending.front());
            pending.pop_front();
            auto response = hykem::respond(group, hykem::Backend::openssl, share);
            completion(hykem::TlsKemResult{std::move(response.share), std::move(response.shared_secret)});
            return true;
        }, 3, true, {}, 10ms);
    if (stats.provider_submissions != 3 || stats.async_pauses != 3 || stats.async_resumes != 3 || !pending.empty()) {
        throw std::runtime_error("delayed TLS did not interleave exactly one ASYNC job per handshake");
    }
    check_delayed_samples(stats);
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
            check_link_delay(contexts);
            std::cout << group << " verified TLS 1.3, exporters, application data, and record rejection\n";
        }
        check_hostname_verification(argv[1]);
        check_async_link_delay(argv[1]);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
