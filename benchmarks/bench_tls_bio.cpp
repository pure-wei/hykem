#include "bench_common.hpp"

#include <hykem/tls_bio.hpp>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void benchmark(const hykem::bench::Options& opts) {
    if (opts.backend != hykem::Backend::openssl) {
        throw std::invalid_argument("TLS BIO uses the OpenSSL TLS backend");
    }
    hykem::bench::allowed_cpus(opts.threads);
    const std::string group(hykem::spec(opts.group).name);
    std::vector<std::unique_ptr<hykem::TlsBioContexts>> contexts;
    contexts.reserve(opts.threads);
    for (std::size_t i = 0; i < opts.threads; ++i) {
        contexts.push_back(std::make_unique<hykem::TlsBioContexts>(group, opts.cert_dir));
    }
    hykem::bench::run(opts, "tls13_memory_bio_verified", true, [] { return nullptr; },
                      [&](auto, std::size_t worker) {
                          contexts[worker]->handshake();
                          return hykem::StageTimes{};
                      });
}

}  // namespace

int main(int argc, char** argv) {
    return hykem::bench::main_entry(argc, argv, benchmark);
}
