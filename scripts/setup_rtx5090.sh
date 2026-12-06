#!/usr/bin/env bash
# Deploy HyKEM V8 on an AutoDL RTX 5090 (sm_120) container.
#
# Encodes the environment facts observed on the target host so the run is
# reproducible from a clean root disk:
#   * github.com is unreachable directly; codeload and release assets need the
#     AutoDL academic accelerator (/etc/network_turbo) or they stall/EOF.
#   * pip's configured Aliyun mirror does not carry scipy/pandas for CPython
#     3.12; the Tsinghua mirror does.
#   * ninja is absent from the base image.
#   * the OpenSSL release asset is slow from the server, so a pre-verified
#     archive is staged into third_party/downloads, which build_dependencies.sh
#     reuses and still hash-checks against the pin.
#   * ncu needs CAP_SYS_ADMIN (privileged container); see --check-only.
#
# Usage:
#   bash scripts/setup_rtx5090.sh [--check-only]
#
# Environment:
#   HYKEM_PYTHON       interpreter for the suite (default /root/miniconda3/bin/python)
#   HYKEM_OPENSSL_TGZ  pre-verified OpenSSL 4.1.0 archive; downloaded when absent
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

python=${HYKEM_PYTHON:-/root/miniconda3/bin/python}
openssl_version=4.1.0
openssl_sha256=50c17baf54cb008f6ce42d50deb4b28050a1aad711636cabd4b241c7e90cc2fd
downloads="$root/third_party/downloads"
openssl_archive="$downloads/hykem-openssl-$openssl_version.tar.gz"
openssl_tgz=${HYKEM_OPENSSL_TGZ:-https://github.com/openssl/openssl/releases/download/openssl-$openssl_version/openssl-$openssl_version.tar.gz}
pip_mirror=(-i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn)

say() { printf '\n== %s ==\n' "$*"; }

enable_accelerator() {
    # shellcheck disable=SC1091
    source /etc/network_turbo >/dev/null 2>&1 && echo "accelerator: enabled" || \
        echo "accelerator: /etc/network_turbo absent; direct access may time out"
}

check_only=0
[[ ${1:-} == --check-only ]] && check_only=1

say "target"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
nvcc --version | tail -1

say "ncu counter permission"
if [[ -r /proc/driver/nvidia/params ]]; then
    grep -i RmProfilingAdminOnly /proc/driver/nvidia/params || echo "  parameter not exposed"
fi
echo "  CapEff: $(grep CapEff /proc/self/status | awk '{print $2}')"
cat > /tmp/hykem_ncu_probe.cu <<'CU'
#include <cstdio>
__global__ void k(float* a) { a[threadIdx.x] *= 2.0f; }
int main() { float* d; cudaMalloc(&d, 4096); k<<<1, 256>>>(d); cudaDeviceSynchronize(); printf("ok\n"); return 0; }
CU
if nvcc -arch=sm_120 -o /tmp/hykem_ncu_probe /tmp/hykem_ncu_probe.cu >/dev/null 2>&1 &&
   ncu --metrics sm__cycles_elapsed.avg /tmp/hykem_ncu_probe >/tmp/hykem_ncu_probe.log 2>&1; then
    echo "  counters: ACCESSIBLE"
else
    echo "  counters: BLOCKED (expected outside privileged mode)"
    grep -o 'ERR_[A-Z_]*' /tmp/hykem_ncu_probe.log | head -1 || true
fi
[[ $check_only == 1 ]] && { echo "check-only: stopping here"; exit 0; }

say "build tooling"
command -v ninja >/dev/null || apt-get install -y -qq ninja-build
for tool in cmake ninja g++ perl taskset c++filt; do
    command -v "$tool" >/dev/null || { echo "missing build tool: $tool" >&2; exit 1; }
done

say "python requirements"
"$python" -m pip install --quiet --disable-pip-version-check "${pip_mirror[@]}" -r requirements.txt
"$python" - <<'PY'
import importlib.util, sys
missing = [m for m in ("numpy", "scipy", "pandas", "matplotlib", "yaml", "psutil")
           if importlib.util.find_spec(m) is None]
sys.exit(f"missing: {missing}" if missing else 0)
PY

say "pinned OpenSSL $openssl_version and liboqs"
if [[ ! -f $openssl_archive ]]; then
    mkdir -p "$downloads"
    enable_accelerator
    echo "fetching $openssl_tgz"
    curl --fail --location --retry 3 --output "$openssl_archive" "$openssl_tgz"
fi
printf '%s  %s\n' "$openssl_sha256" "$openssl_archive" | sha256sum --check
bash scripts/build_dependencies.sh all
third_party/install/openssl/bin/openssl version

say "sm_120 build and correctness gates"
cmake -S . -B build-v8-sm120 -G Ninja \
    -DHYKEM_TEST_CUDA=ON -DHYKEM_ENABLE_CUDA=ON -DBUILD_TESTING=ON \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCUDAToolkit_ROOT="$(dirname "$(dirname "$(command -v nvcc)")")" \
    -DHYKEM_CERT_DIR="$root/configs/certs" -DPython3_EXECUTABLE="$python" \
    -DCUPQC_ROOT= -DHYKEM_HAVE_CUPQC=OFF
cmake --build build-v8-sm120 --parallel "$(nproc)"
if [[ ! -f configs/certs/ca.pem ]]; then
    OPENSSL="$root/third_party/install/openssl/bin/openssl" bash scripts/gen_test_certs.sh configs/certs
fi
taskset -c 0,2,4,6 ctest --test-dir build-v8-sm120 --output-on-failure

cat <<EOF

== next ==
The suite needs performance counters. In a non-privileged container ncu exits
with ERR_NVGPUCTRPERM; enable AutoDL privileged mode, then:

  $python scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 \\
      --require-ncu --bootstrap \\
      --output-dir results/rtx5090 --cost-dir results/rtx5090/models
EOF
