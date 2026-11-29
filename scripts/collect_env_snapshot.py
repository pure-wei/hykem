#!/usr/bin/env python3
"""Record the host, TLS dependencies and dispatch profiles for a benchmark run."""

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile

from run_phase1_bench import CAP_MASKS


ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT / "third_party" / "install"
CPU_SYSFS = Path("/sys/devices/system/cpu")
HYBRID_GROUPS = ("X25519MLKEM768", "SecP256r1MLKEM768", "SecP384r1MLKEM1024")


def read_text(path):
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def probe(*args, env=None):
    executable = shutil.which(str(args[0])) if args[0] else None
    if executable is None:
        return {"command": [str(arg) for arg in args if arg], "error": "executable unavailable"}
    command = [executable, *args[1:]]
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                timeout=10, check=False, env=env)
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"command": command, "error": str(error)}
    output = {"command": command, "exit_code": result.returncode, "stdout": result.stdout.strip()}
    if result.stderr:
        output["stderr"] = result.stderr.strip()
    return output


def cmake_cache(path):
    cache = {}
    for line in (read_text(path) or "").splitlines():
        if not line or line.startswith(("#", "//")):
            continue
        key, separator, value = line.partition("=")
        name, _, _ = key.rpartition(":")
        if separator and name:
            cache[name] = value
    return cache


def build_configuration(path, prefixes):
    return {
        "path": str(path),
        "available": path.is_file(),
        "settings": {name: value for name, value in cmake_cache(path).items()
                     if name.startswith(prefixes)},
    }


def os_snapshot():
    kernel = platform.uname()
    try:
        os_release = platform.freedesktop_os_release()
    except OSError:
        os_release = {}
    signature = (kernel.release + " " + kernel.version).lower()
    wsl = "wsl" in signature or "microsoft" in signature
    wsl2 = wsl and ("wsl2" in signature or "microsoft-standard" in signature)
    return {
        "distribution": os_release,
        "system": kernel.system,
        "kernel_release": kernel.release,
        "kernel_version": kernel.version,
        "architecture": kernel.machine,
        "execution_environment": "wsl2" if wsl2 else "wsl" if wsl else "native",
        "wsl2": wsl2,
    }


def cpu_snapshot():
    cpuinfo = read_text(Path("/proc/cpuinfo")) or ""
    processors = []
    for block in cpuinfo.split("\n\n"):
        info = dict(tuple(part.strip() for part in line.split(":", 1))
                    for line in block.splitlines() if ":" in line)
        if info.get("processor", "").isdigit():
            processors.append(info)

    allowed = sorted(os.sched_getaffinity(0))
    flags = set.intersection(*(set(x.get("flags", "").split()) for x in processors)) if processors else set()
    topology = []
    for cpu in processors:
        number = int(cpu["processor"])
        sysfs = CPU_SYSFS / f"cpu{number}" / "topology"
        topology.append({
            "logical_cpu": number,
            "package_id": read_text(sysfs / "physical_package_id") or cpu.get("physical id"),
            "core_id": read_text(sysfs / "core_id") or cpu.get("core id"),
            "thread_siblings": read_text(sysfs / "thread_siblings_list"),
            "reported_mhz": cpu.get("cpu MHz"),
        })

    def physical_cores(entries):
        cores = {(cpu["package_id"], cpu["core_id"]) for cpu in entries
                 if cpu["package_id"] not in (None, "-1") and cpu["core_id"] not in (None, "-1")}
        return len(cores) or None

    frequency = CPU_SYSFS / "cpufreq"
    policies = {}
    for policy in sorted(frequency.glob("policy*")):
        policies[policy.name] = {
            metric: read_text(policy / metric)
            for metric in ("affected_cpus", "related_cpus", "scaling_driver", "scaling_governor",
                           "scaling_cur_freq", "scaling_min_freq", "scaling_max_freq",
                           "energy_performance_preference")
        }
    return {
        "models": sorted({cpu["model name"] for cpu in processors if "model name" in cpu}),
        "flags": sorted(flags),
        "avx2": "avx2" in flags,
        "avx512ifma": "avx512ifma" in flags,
        "logical_cpu_count": len(processors) or os.cpu_count(),
        "physical_core_count": physical_cores(topology),
        "affinity_logical_cpus": allowed,
        "affinity_physical_core_count": physical_cores(cpu for cpu in topology if cpu["logical_cpu"] in allowed),
        "topology": topology,
        "frequency_control": {
            "policy_frequency_unit": "kHz",
            "policies": policies,
            "boost": read_text(frequency / "boost"),
            "intel_pstate": read_text(CPU_SYSFS / "intel_pstate" / "status"),
            "intel_no_turbo": read_text(CPU_SYSFS / "intel_pstate" / "no_turbo"),
            "amd_pstate": read_text(CPU_SYSFS / "amd_pstate" / "status"),
        },
    }


def gpu_snapshot(project):
    fields = "index,name,driver_version,memory.total,compute_cap,pstate"
    query = probe("nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits")
    devices = []
    cuda_driver_api = None
    if query.get("exit_code") == 0:
        columns = ("index", "name", "driver_version", "memory_mib", "compute_capability", "pstate")
        for row in csv.reader(query["stdout"].splitlines(), skipinitialspace=True):
            devices.append(dict(zip(columns, (value.strip() for value in row))))
        banner = probe("nvidia-smi").get("stdout", "")
        version = re.search(r"CUDA Version:\s*([\d.]+)", banner)
        cuda_driver_api = version[1] if version else None
    configured_compiler = project.get("CMAKE_CUDA_COMPILER")
    return {
        "devices": devices,
        "driver_cuda_compatibility": cuda_driver_api,
        "nvidia_smi": query,
        "cuda_toolkit": probe(shutil.which(configured_compiler or "") or "nvcc", "--version"),
        "cupqc_root": project.get("CUPQC_ROOT") or os.environ.get("CUPQC_ROOT"),
    }


def openssl_snapshot(executable, project):
    version = probe(executable, "version", "-a")
    groups = probe(executable, "list", "-tls1_3", "-tls-groups")
    tls_group_names = groups.get("stdout", "").split(":") if groups.get("exit_code") == 0 else []
    profiles = {}
    for profile, mask in {"native": None, **CAP_MASKS}.items():
        environment = dict(os.environ)
        environment.pop("OPENSSL_ia32cap", None)
        if mask is not None:
            environment["OPENSSL_ia32cap"] = mask
        info = probe(executable, "version", "-c", env=environment)
        effective = re.search(r"OPENSSL_ia32cap=([^\s]+)", info.get("stdout", ""))
        profiles[profile] = {"configured_mask": mask,
                             "effective_mask": effective[1] if effective else None, "probe": info}
    return {
        "version": version,
        "tls_1_3_groups": groups,
        "hybrid_groups": [group for group in HYBRID_GROUPS if group in tls_group_names],
        "profiles": profiles,
        "inherited_ia32cap": os.environ.get("OPENSSL_ia32cap"),
        "linked_ssl_library": project.get("OPENSSL_SSL_LIBRARY"),
        "linked_crypto_library": project.get("OPENSSL_CRYPTO_LIBRARY"),
    }


def oqs_snapshot(project):
    header_suffix = Path("include/oqs/oqsconfig.h")
    cmake_package = project.get("liboqs_DIR")
    prefixes = list(Path(cmake_package).resolve().parents) if cmake_package else []
    prefixes.append(DEPS / "liboqs")
    header = next((prefix / header_suffix for prefix in prefixes if (prefix / header_suffix).is_file()),
                  DEPS / "liboqs" / header_suffix)
    contents = read_text(header) or ""
    defines = dict(re.findall(r"^#define[ \t]+(OQS_\w+)[ \t]+([^\n]+)", contents, flags=re.M))
    undefines = dict.fromkeys(re.findall(r"#undef[ \t]+(OQS_\w+)", contents))
    config = {name: value for name, value in (undefines | defines).items()
              if name.startswith(("OQS_DIST_", "OQS_USE_", "OQS_ENABLE_KEM_ml_kem",
                                  "OQS_COMPILE_BUILD_TARGET", "OQS_OPT_TARGET"))}
    return {
        "version": defines.get("OQS_VERSION_TEXT", "").strip('"') or None,
        "installed_header": str(header) if header.is_file() else None,
        "installed_features": config,
        "cmake_package": cmake_package,
        "local_build": build_configuration(ROOT / "third_party" / "build" / "liboqs" / "CMakeCache.txt",
                                           ("OQS_", "CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_C_FLAGS")),
    }


def python_snapshot():
    packages = {}
    for package in ("numpy", "scipy", "pandas", "matplotlib", "pyyaml", "pytest", "psutil"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {"version": platform.python_version(), "executable": sys.executable, "packages": packages}


def write_snapshot(destination, snapshot):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent,
                                     prefix=f".{destination.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(snapshot, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "env_snapshot.json")
    parser.add_argument("--openssl", help="OpenSSL executable for probes")
    args = parser.parse_args()

    build = build_configuration(args.build_dir.resolve() / "CMakeCache.txt",
                                ("HYKEM_", "CUPQC_", "cupqc_", "OPENSSL_", "liboqs_", "Python3_",
                                 "CMAKE_BUILD_TYPE", "CMAKE_GENERATOR", "CMAKE_MAKE_PROGRAM",
                                 "CMAKE_CXX_", "CMAKE_CUDA_"))
    settings = build["settings"]
    local_openssl = DEPS / "openssl" / "bin" / "openssl"
    openssl = args.openssl or os.environ.get("OPENSSL") or (local_openssl if local_openssl.is_file() else "openssl")
    snapshot = {
        "collected_at_utc": datetime.now(timezone.utc).isoformat(),
        "os": os_snapshot(),
        "cpu": cpu_snapshot(),
        "gpu": gpu_snapshot(settings),
        "python": python_snapshot(),
        "openssl": openssl_snapshot(openssl, settings),
        "liboqs": oqs_snapshot(settings),
        "project_build": build,
        "tools": {
            "gcc": probe("gcc", "--version"),
            "g++": probe("g++", "--version"),
            "clang": probe("clang", "--version"),
            "cmake": probe("cmake", "--version"),
            "ninja": probe("ninja", "--version"),
            "pkg-config": probe("pkg-config", "--version"),
            "numactl": probe("numactl", "--version"),
            "hwloc": probe("lstopo", "--version"),
            "taskset": probe("taskset", "--version"),
            "configured_build_tool": probe(settings.get("CMAKE_MAKE_PROGRAM"), "--version"),
            "configured_cxx": probe(settings.get("CMAKE_CXX_COMPILER"), "--version"),
        },
    }
    write_snapshot(args.output, snapshot)
    print(f"Environment snapshot written to {args.output}")


if __name__ == "__main__":
    main()
