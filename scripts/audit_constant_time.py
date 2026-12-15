#!/usr/bin/env python3
"""Check the reviewed CUDA ML-KEM source and native device code without starting a GPU."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
REVIEWED_REVISION = "V8 GPU review + V11 CPU response review (16bd3eb..4212fcc)"
# The source provenance discussion in render_report applies to these exact
# files. Changed source requires a new review, even if disassembly still passes.
REVIEWED_SHA256 = {
    "src/gpu/mlkem_cuda_v2.cu": "5363a3e15465d1ef82edb22461768298a7a9bb6e4b676832a47e8931f973ede8",
    "src/gpu/mlkem768_device.cuh": "43b542b69a6fd022be296e620a6080736284f5e4f5c0ab587810030fff060b2a",
    "src/gpu/gpu_batch.cu": "253f2638adfff2e46fccc57644d1d7d27243d7354e1332f18d58f4f584568391",
    "src/gpu/mlkem_cupqc.cu": "07035a44aae9ee5564b02e64631d56cab4ff8db5de17506468ece57ee4dcc38c",
    "src/gpu/gpu_backend.cu": "b262f9c02050d77c68f5b704853e1827dca5b48f9314d7a92159a7ab6d03949f",
    "src/gpu/gpu_internal.hpp": "e79f3b6fcb2a6b80c5de80e72c186a5c71d307e461340ba3235f256b5881671c",
    "src/gpu/mlkem_batch_validation.cpp": "d8b5cf1fcabb40c4ccaf079feaf72de0726a8631abf7e743488e31d5347edd57",
    "src/gpu/mlkem_batch_validation.hpp": "c5b5a3b5d91971415512040790c7266dfa50c41f5be9a57aa679140311a9359d",
    "include/hykem/gpu_backend.hpp": "8860f47c0f93ec0e3fdb5e11c91b5dbe68b75315d7def70834fe71d5d4b74318",
    "src/cpu/hybrid_cpu.cpp": "a52dd229b3cd618531838728a915c58b965476e0922f31b78ebc0d637e16d600",
}
STAGES = ("mlkem_warp_hash", "mlkem_matrix_gen_fused", "mlkem_noise_decode_fused", "mlkem_ntt_fused")
LAYOUTS = ("AoS", "SoA", "AoSoA", "Compact SoA")
VARIANTS = {(rank, layout, stage) for rank, layout in ((3, 0), (3, 1), (3, 2), (3, 3), (4, 1), (4, 3))
            for stage in STAGES}
LEGACY_VARIANTS = {variant for variant in VARIANTS if variant[1] != 3}
VARIANT = re.compile(f"({'|'.join(STAGES)})IL\\w*WorkspaceLayoutE([0-3])ELj([34])E")
SASS_ARCH = re.compile(r"(?m)^[ \t]*code for (sm_\w+)[ \t]*$")
SASS_FUNCTION = re.compile(r"(?m)^[ \t]*Function[ \t]*:[ \t]*(\w+)[ \t]*$")
SASS_INSTRUCTION = re.compile(
    r"(?m)^[ \t]*/\*([0-9a-fA-F]+)\*/[ \t]*(?:(@!?\w+)[ \t]+)?([A-Z0-9_.]+)[ \t]*([^;\n]*);"
)
SASS_WORD = re.compile(r"/\*\s+0x([0-9a-fA-F]{16})\s+\*/")
SASS_CONTROL_SUFFIX = re.compile(
    r"(?:\s+(?:\?trans\d+|\?WAIT\d+_END_GROUP|&(?:rd|wr)=0x[0-9a-fA-F]+|&req=\{\d+(?:,\d+)*\}))+\s*$"
)
PTX_TARGET = re.compile(r"(?m)^[ \t]*\.target[ \t]+(sm_\w+)[^\n]*$")
PTX_ENTRY = re.compile(r"(?m)^[ \t]*(?:\.visible[ \t]+)?\.entry[ \t]+(\w+)[ \t]*\(")
PTX_LOCAL = re.compile(r"(?m)^[ \t]*(?:@!?%\w+\s+)?(?:(?:ld|st)\.local\b|\.local\s|cvta(?:\.to)?\.local\b)")
RESOURCE_FUNCTION = re.compile(r"(?m)^[ \t]*Function[ \t]+(\w+):[ \t]*$")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def toolkit_tool(build_dir, explicit):
    if explicit:
        return explicit.resolve()
    cache = build_dir / "CMakeCache.txt"
    if cache.is_file():
        compiler = re.search(r"(?m)^CMAKE_CUDA_COMPILER:[^=\n]+=(.+)$", cache.read_text())
        if compiler:
            adjacent = Path(compiler[1]).resolve().with_name("cuobjdump")
            if adjacent.is_file():
                return adjacent
    fallback = shutil.which("cuobjdump")
    if not fallback:
        raise ValueError("cuobjdump unavailable. Pass the selected toolkit's binary with --cuobjdump.")
    return Path(fallback)


def dump(tool, archive, arch, flag):
    return subprocess.check_output([str(tool), "--gpu-architecture", arch, flag, str(archive)], text=True)


def sections(pattern, data):
    blocks = pattern.split(data)
    return zip(blocks[1::2], blocks[2::2])


def scoped_entries(arch_text, variant_heading, arch):
    for target, image in arch_text:
        if target != arch:
            continue
        for symbol, body in sections(variant_heading, image):
            match = VARIANT.search(symbol)
            if match:
                stage, layout, rank = match.groups()
                yield (int(rank), int(layout), stage), body


def collect_unique(sections_, label):
    entries = {}
    for key, text in sections_:
        if key in entries:
            raise ValueError(f"duplicate {label} entry {key}")
        entries[key] = text
    return entries


def sass_entries(data, arch):
    return collect_unique(scoped_entries(sections(SASS_ARCH, data), SASS_FUNCTION, arch), "SASS")


def ptx_entries(data, arch):
    return collect_unique(scoped_entries(sections(PTX_TARGET, data), PTX_ENTRY, arch), "PTX")


def resources(data, arch):
    architecture = re.compile(r"(?m)^[ \t]*arch = (sm_\w+)[ \t]*$")
    entries = scoped_entries(sections(architecture, data), RESOURCE_FUNCTION, arch)
    return {key: {name: int(count) for name, count in re.findall(r"\b(REG|STACK|SHARED|LOCAL):(\d+)\b", text)}
            for key, text in collect_unique(entries, "resource usage").items()}


def machine_words(data):
    return b"".join(bytes.fromhex(word) for word in SASS_WORD.findall(data))


def disassembly_metrics(sass, ptx):
    instructions = SASS_INSTRUCTION.findall(sass)
    addresses = {int(address, 16) for address, _, _, _ in instructions}
    branches = 0
    constant_loads = 0
    local_loads = 0
    shared_zero = 0
    bad_transfers = 0
    for _, predicate, operation, operands in instructions:
        # Blackwell prints instruction scheduling annotations after the operands.
        # Keep literal call-target and instruction-address checks below.
        operands = SASS_CONTROL_SUFFIX.sub("", operands)
        opcode = operation.split(".")[0]
        if predicate and opcode in {"BRA", "BRX", "JMP", "JMX", "EXIT", "CALL"}:
            branches += 1
        if opcode in {"BRX", "JMX", "BRXU", "JMXU"}:
            bad_transfers += 1
        if opcode == "CALL":
            target = re.fullmatch(r"0x([0-9a-fA-F]+)", operands.strip())
            if not target or int(target[1], 16) not in addresses:
                bad_transfers += 1
        # LDC is a regular constant-memory load. Its index provenance is
        # recorded by the source review, rather than inferred from its opcode.
        constant_loads += opcode in {"LDC", "ULDC"}
        local_loads += opcode in {"LDL", "STL"}
        shared_zero += opcode == "STS" and bool(re.search(r",\s*(?:RZ|URZ)\s*$", operands))
    return {
        "instructions": len(instructions), "local": local_loads, "branches": branches,
        "constants": constant_loads, "shared_zero": shared_zero, "bad_transfers": bad_transfers,
        "ptx_local": len(PTX_LOCAL.findall(ptx)) if ptx is not None else None,
    }


def variant_name(variant):
    rank, layout, stage = variant
    return f"ML-KEM-{768 if rank == 3 else 1024} {LAYOUTS[layout]} `{stage}`"


def render_report(arch, archive, cuobjdump_version, raw, baseline_raw):
    sass, ptx, resource = sass_entries(raw[0], arch), ptx_entries(raw[1], arch), resources(raw[2], arch)
    has_ptx = PTX_TARGET.search(raw[1]) is not None
    baseline = sass_entries(baseline_raw, arch) if baseline_raw is not None else None
    baseline_scope = VARIANTS if baseline and any(key[1] == 3 for key in baseline) else LEGACY_VARIANTS
    issues = []
    source_rows = []
    for name, expected in REVIEWED_SHA256.items():
        actual = digest((ROOT / name).read_bytes())
        source_rows.append(f"| `{name}` | `{actual}` | {'一致' if actual == expected else '需重新审计'} |")
        if actual != expected:
            issues.append(f"源代码与审计快照不一致 `{name}`")

    for label, found in (("SASS", sass), ("资源记录", resource), ("PTX", ptx), ("对照 SASS", baseline)):
        if found is None or (label == "PTX" and not has_ptx):
            continue
        scope = baseline_scope if label == "对照 SASS" else VARIANTS
        for variant in sorted(scope - found.keys()):
            issues.append(f"缺少目标架构的 {label} {variant_name(variant)}")
    rows = []
    words = []
    for variant in sorted(VARIANTS & sass.keys()):
        name = variant_name(variant)
        counters = disassembly_metrics(sass[variant], ptx.get(variant))
        machine = machine_words(sass[variant])
        if not counters["instructions"] or len(machine) != counters["instructions"] * 16:
            issues.append(f"SASS 指令或 128 位编码不完整 {name}")
        words.append(machine)
        usage = resource.get(variant, {})
        if usage.get("STACK") != 0 or usage.get("LOCAL") != 0 or counters["local"] or counters["ptx_local"]:
            issues.append(f"局部内存或栈门禁未通过 {name}")
        if not {"REG", "STACK", "LOCAL", "SHARED"} <= usage.keys():
            issues.append(f"资源记录不完整 {name}")
        if variant[1] == 3 and usage.get("REG", 41) > 40:
            issues.append(f"{arch} 紧凑路径超过每线程 40 个寄存器 {name}")
        if counters["bad_transfers"]:
            issues.append(f"存在间接跳转或未覆盖的辅助调用目标 {name}")
        if baseline is not None and variant in baseline and machine_words(baseline[variant]) != machine:
            issues.append(f"目标指令与对照不同 {name}")
        fields = [usage.get(key, "—") for key in ("REG", "STACK", "LOCAL", "SHARED")]
        fields.extend(counters[key] if counters[key] is not None else "—"
                      for key in ("local", "ptx_local", "branches", "constants", "shared_zero"))
        rows.append("| " + " | ".join(map(str, [name, *fields])) + " |")

    lines = [
        f"# HyKEM CUDA 常量时间静态审计 · {arch}", "",
        f"**{'需复核' if issues else '通过已定义的静态门禁'}**。源码审阅以 `{REVIEWED_REVISION}` 为基准。",
        f"反汇编对象为 `{archive.name}`，SHA-256 `{digest(archive.read_bytes())}`。",
        f"`{cuobjdump_version}`。", "",
        "范围覆盖生产紧凑 SoA 与 V7 SoA 对照的 ML-KEM-768 和 ML-KEM-1024，以及 ML-KEM-768 AoS / AoSoA 变体。",
        "相对 V8，CPU respond 在 16bd3eb 增加 HybridOutput，按公开调用模式选择原型派生或交给 TLS 派生。",
        "该选择与秘密无关，位于两原语和拼接之后。GPU 快照未改动。",
        "审阅包含 cuPQC 的开源适配层。闭源库内部实现、驱动、固件、寄存器残留和共租户侧信道在审计范围之外。",
        "静态审阅与未检出统计显著的时序差异均不能代替形式化侧信道证明。", "",
        "## 目标指令与资源", "",
        "| 变体 | REG | STACK B | LOCAL B | SHARED B | LDL/STL | PTX local | 谓词控制转移 | LDC/ULDC | STS 写零 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|", *rows, "",
        f"按稳定的 rank、layout、阶段顺序拼接 SASS 指令编码后的 SHA-256 为 `{digest(b''.join(words))}`。",
        "计数范围包括同一内核体内的编译器辅助块。控制转移计数含带谓词的退出，LDC/ULDC 是常量空间访问。",
        "计数只记录指令形状，操作数来源由对应源码审阅确定。`LOP3.LUT` 用立即数描述布尔函数。", "",
    ]
    if not has_ptx:
        lines.extend(["构建未嵌入目标架构 PTX。上表的 PTX 列留空，原生 SASS 与资源门禁仍执行。", ""])
    if baseline is None:
        lines.extend(["本次未提供同架构基准反汇编。源码门禁和当前二进制检查仍执行。", ""])
    else:
        comparison_issues = bool(baseline_scope - (sass.keys() & baseline.keys())) or any("对照" in issue for issue in issues)
        lines.extend([f"提供的对照 SASS 文本 SHA-256 `{digest(baseline_raw.encode())}`。",
                      f"{len(baseline_scope)} 个对照变体的原生指令逐字节对照{'有差异或缺少条目' if comparison_issues else '一致'}。", ""])
    if issues:
        lines.extend(["## 待处理项", "", *[f"- {issue}" for issue in issues], ""])
    lines.extend([
        "## 分支与访存来源", "",
        "| 实现 | 观察到的控制与索引来源 | 秘密处理 |",
        "|---|---|---|",
        "| `mlkem_warp_hash` 与 `KeccakWarp::permute` | `actual`、项号、lane、块号和固定回合，`rotations` 由 lane 索引，`round_constants` 由回合索引 | `coins` 参与异或、旋转、shuffle 与固定位置写入 |",
        "| `mlkem_matrix_gen_fused` | `used`、`a/b < q` 与压紧写地址由封装公钥末尾 32 B 的公开 `rho` 及多项式坐标导出 | 允许 FIPS 203 `SampleNTT` 公开拒绝采样的分支与循环 |",
        "| `mlkem_noise_decode_fused` | 由公开的项号、rank、lane、多项式号与循环计数选择噪声生成或公钥解码 | 私有 PRF seed 与采样位只进入算术，写地址由系数序号计算 |",
        "| `mlkem_ntt_fused`、`field`、`compress` | NTT `zetas` 由公开的蝶形层次与线程序号索引，密文地址由公开的布局和编码位置计算 | 系数参与模算术与位打包，`r/u` 共享内存由 volatile 写零 |",
        "| `KernelArgs` 与 `Workspace` | 指针、公开容量、stride、字段号和项号计算地址 | 布局不使用秘密作索引 |",
        "| `Compact SoA` | PRF 地址只由公开的项号、poly、lane 和系数号计算，所有 Warp 读完 seed 后使用 block barrier | 第零个 PRF 输出覆盖 seed，原始 4-bit 噪声由 NTT 固定算术解码，公钥直接读入 |",
        "| cuPQC `encapsulate_kernel` 适配层 | 公开 `actual`、项号、stride、线程号与描述符尺寸 | 通过同一 slot 传入新鲜 coins，`execute` 完成后同步并用 volatile 清零显式 shared scratch |", "",
        "## 槽位清理与退出", "",
        "| 路径 | 可复核的源码行为 |",
        "|---|---|",
        "| 封装提交 | `submit_batch_impl` 在 `acquire` 前校验公钥，正式路径通过 `RAND_priv_bytes` 产生新鲜 coins。紧凑布局在填入上传记录后擦除临时 RNG 区域 |",
        "| 紧凑布局正常完成 | 同一 stream 在 D2H 和 `done_event` 后排入工作区与 device slot 清零，随后记录 `clean_event`。`wait_batch` 拷贝有效输出并调用 `cleanse_host`，复用前由 `wait_clean` 等待上一次清零 |",
        "| 非紧凑布局正常完成 | `wait_batch` 调用 `SlotBuffer::cleanse`，等待 device slot 与 workspace 清零后擦除 host slot |",
        "| 封装与消费异常 | 进入传输 `try` 后抛错会尝试 `slot.cleanse()`；失败则保留 busy 状态，阻止提前复用。对无效 token 或不足的输出容量，拒绝操作并保留原所有权以供原持有者重试或销毁 |",
        "| 回收和析构 | `release_batches` 先同步 stream。`release` 对仍 busy 的 slot 和存在的 workspace 发出清零，尝试同步后释放，host 全部经 `OPENSSL_cleanse`。析构为 noexcept，设备或上下文发生不可恢复错误时仅能尽力清理 |",
        "| Generation 与检查 | `pending` / `completed_slot` 校验 slot、batch ID 与 generation。GPU 回归测试检查设备和 host 清零、旧 token、非规范公钥、尾批及 Graph 新鲜随机量 |", "",
        "这项检查记录已审阅源码的身份，并检查目标指令的局部内存访问、资源登记和跳转范围。",
        "审计的擦除范围是 CUDA 后端的工作区与 staging 缓冲，复制给调用者的输出由调用者管理。",
        "它不构成二进制污点分析，也不认证任何无法完成的 CUDA 写入。", "",
        "| 审阅文件 | SHA-256 | 与审阅快照比较 |", "|---|---|---|", *source_rows, "",
        "依据在 [NIST FIPS 203](https://csrc.nist.gov/pubs/fips/203/final) 与 "
        "[NVIDIA CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html)。", "",
    ])
    return "\n".join(lines), issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--arch", choices=("sm_89", "sm_120"), required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cuobjdump", type=Path, help="CUDA toolkit binary, inferred from CMake by default")
    parser.add_argument("--baseline-sass", type=Path, help="optional same-target cuobjdump --dump-sass output")
    args = parser.parse_args()
    destination = args.output or ROOT / f"results/v8_{args.arch.replace('_', '')}_constant_time_audit.md"
    try:
        build_dir = args.build_dir.resolve()
        archive = build_dir / "libhykem_gpu.a"
        if not archive.is_file():
            raise ValueError(f"CUDA archive unavailable at {archive}")
        tool = toolkit_tool(build_dir, args.cuobjdump)
        version = subprocess.check_output([str(tool), "--version"], text=True).splitlines()
        version = next((line.strip() for line in version if "release" in line), version[0].strip())
        raw = [dump(tool, archive, args.arch, flag) for flag in ("--dump-sass", "--dump-ptx", "--dump-resource-usage")]
        baseline_raw = args.baseline_sass.read_text() if args.baseline_sass else None
        report, issues = render_report(args.arch, archive, version, raw, baseline_raw)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(f"{'Audit needs review' if issues else 'Audit gates passed'} ({len(issues)} findings). {destination}")
    return bool(issues)


if __name__ == "__main__":
    raise SystemExit(main())
