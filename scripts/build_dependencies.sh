#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
deps="$root/third_party"
downloads=${HYKEM_DOWNLOAD_DIR:-"$deps/downloads"}
jobs=${HYKEM_BUILD_JOBS:-$(nproc)}
openssl_version=4.1.0
oqs_version=0.16.0
mkdir -p "$downloads" "$deps/src" "$deps/build" "$deps/install"

fetch() {
    local filename=$1 url=$2 sha256=$3
    if [[ ! -f "$downloads/$filename" ]]; then
        curl --fail --location --retry 2 --output "$downloads/$filename.part" "$url"
        mv -- "$downloads/$filename.part" "$downloads/$filename"
    fi
    printf '%s  %s\n' "$sha256" "$downloads/$filename" | sha256sum --check
}

build_openssl() {
    local archive="hykem-openssl-$openssl_version.tar.gz"
    local source="$deps/src/openssl-$openssl_version"
    local build="$deps/build/openssl-$openssl_version"
    local prefix="$deps/install/openssl"
    fetch "$archive" \
        "https://github.com/openssl/openssl/releases/download/openssl-$openssl_version/openssl-$openssl_version.tar.gz" \
        50c17baf54cb008f6ce42d50deb4b28050a1aad711636cabd4b241c7e90cc2fd
    if [[ ! -f "$source/Configure" ]]; then
        tar -xzf "$downloads/$archive" -C "$deps/src"
    fi
    mkdir -p "$build"
    cd "$build"
    "$source/Configure" linux-x86_64 --prefix="$prefix" --openssldir="$prefix/ssl" \
        --libdir=lib "-Wl,-rpath,$prefix/lib" no-tests no-docs
    make -j "$jobs" build_sw
    make install_sw
}

build_oqs() {
    local archive="hykem-liboqs-$oqs_version.tar.gz"
    local source="$deps/src/liboqs-$oqs_version"
    local build="$deps/build/liboqs"
    fetch "$archive" \
        "https://codeload.github.com/open-quantum-safe/liboqs/tar.gz/refs/tags/$oqs_version" \
        162d5b510518ee5f285f82fa1f16402a885176e818bf1b1a4c3c91c9a2f01eae
    if [[ ! -f "$source/CMakeLists.txt" ]]; then
        tar -xzf "$downloads/$archive" -C "$deps/src"
    fi
    cmake -S "$source" -B "$build" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$deps/install/liboqs" \
        -DCMAKE_INSTALL_LIBDIR=lib -DOQS_BUILD_ONLY_LIB=ON -DOQS_DIST_BUILD=ON \
        -DOQS_USE_OPENSSL=OFF '-DOQS_MINIMAL_BUILD=KEM_ml_kem_768;KEM_ml_kem_1024'
    cmake --build "$build" --parallel "$jobs"
    cmake --install "$build"
}

case ${1:-all} in
    openssl) build_openssl ;;
    liboqs) build_oqs ;;
    all) (build_openssl); build_oqs ;;
    *) printf 'Usage: %s [openssl|liboqs|all]\n' "$0" >&2; exit 2 ;;
esac
