#!/usr/bin/env bash
# Same TCP driver, separately linked servers. No TLS libraries share a process.
set -euo pipefail
cd "$(dirname "$0")/.."
build_server() {
    local name=$1 repo=$2 rev=$3
    local src=third_party/src/$name-ext b=third_party/$name-build
    local options=() libs=("$b/libssl.a" "$b/libcrypto.a")
    if [[ $name == aws ]]; then src=third_party/src/aws-lc-ext; fi
    if [[ ! -d "$src/.git" ]]; then
        git init -q "$src"
        git -C "$src" fetch --depth=1 "https://github.com/$repo.git" "$rev"
        git -C "$src" checkout --detach FETCH_HEAD
    fi
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" && -z $(git -C "$src" status --porcelain --untracked-files=no) ]] ||
        { echo "Expected clean $src at $rev" >&2; exit 1; }
    if [[ $name == aws ]]; then
        options=(-DDISABLE_GO=ON -DBUILD_TOOL=OFF)
        libs=("$b/ssl/libssl.a" "$b/crypto/libcrypto.a")
    fi
    cmake -S "$src" -B "$b" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF "${options[@]}"
    cmake --build "$b" --target ssl -j "${JOBS:-6}"
    "${CXX:-c++}" -std=c++17 -O3 -DNDEBUG -pthread -DHYKEM_EXTERNAL_TLS \
        "-DHYKEM_CERT_DIR=\"$PWD/configs/certs\"" -I"$src/include" -Iinclude \
        benchmarks/bench_tls_tcp.cpp src/scheduler/cpu_workers.cpp src/spec/spec.cpp \
        "${libs[@]}" -ldl -o "$b/bench_tls_tcp"
}
build_server boring google/boringssl baf9b7195fd3dd7550003659fb036d5d56a16af7
build_server aws aws/aws-lc f99c2bf7b0e1367a76aabb60488e176df34826dc
