#include "bench_common.hpp"

namespace {

void benchmark(const hykem::bench::Options& opts) {
    hykem::bench::run(opts, "hybrid_server_complete", true,
                      [&] { return hykem::generate_client(opts.group, opts.backend).share; },
                      [&](hykem::Bytes share, auto) {
                          hykem::StageTimes stages{};
                          hykem::respond(opts.group, opts.backend, share, &stages);
                          return stages;
                      });
}

}  // namespace

int main(int argc, char** argv) {
    return hykem::bench::main_entry(argc, argv, benchmark);
}
