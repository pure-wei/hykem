#include "bench_common.hpp"

#include <utility>

namespace {

void benchmark(const hykem::bench::Options& opts) {
    using namespace hykem;
    const auto group = opts.group;
    const auto backend = opts.backend;
    const auto no_input = [] { return nullptr; };
    bench::run(opts, "mlkem_client_keygen", true, no_input, [&](auto, auto) {
        kem_keygen(group, backend);
        return StageTimes{};
    });
    bench::run(opts, "mlkem_server_encaps", true,
               [&] { return kem_keygen(group, backend).public_key; },
               [&](Bytes public_key, auto) {
                   kem_encaps(group, backend, public_key);
                   return StageTimes{};
               });
    bench::run(opts, "mlkem_client_decaps", false,
               [&] {
                   auto key = kem_keygen(group, backend);
                   auto encapsulation = kem_encaps(group, backend, key.public_key);
                   return std::make_pair(std::move(key), std::move(encapsulation.ciphertext));
               },
               [&](auto request, auto) {
                   kem_decaps(group, backend, request.first, request.second);
                   return StageTimes{};
               });
    bench::run(opts, "mlkem_complete_exchange", true, no_input, [&](auto, auto) {
        const auto key = kem_keygen(group, backend);
        const auto encapsulation = kem_encaps(group, backend, key.public_key);
        kem_decaps(group, backend, key, encapsulation.ciphertext);
        return StageTimes{};
    });
    if (backend == Backend::openssl) {
        bench::run(opts, "ecdhe_ephemeral_keygen", true, no_input, [&](auto, auto) {
            ecdhe_keygen(group);
            return StageTimes{};
        });
        bench::run(opts, "ecdhe_shared_secret", false,
                   [&] { return std::make_pair(ecdhe_keygen(group), ecdhe_keygen(group).public_key); },
                   [&](auto request, auto) {
                       ecdhe_derive(group, request.first, request.second);
                       return StageTimes{};
                   });
    }
}

}  // namespace

int main(int argc, char** argv) {
    return hykem::bench::main_entry(argc, argv, benchmark);
}
