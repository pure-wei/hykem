#!/usr/bin/env python3
"""Summarize matched V8 measurements using paired round bootstrap intervals."""

import csv
from collections import defaultdict
from random import Random
from statistics import median


GROUPS = {
    "A": "X25519MLKEM768", "B": "SecP256r1MLKEM768", "C": "SecP384r1MLKEM1024",
}
BACKENDS = ("cuda_v2_legacy", "cuda_v2", "cupqc_async")
POLICIES = ("cpu_avx2_mt", "raw_cupqc_fixed", "hykem_sla_cupqc", "hykem_sla_cuda_v2")
TLS_MODES = ("native_openssl_tls", "raw_cupqc_tls", "hykem_async_tls_sla_cupqc", "hykem_async_tls_sla_cuda_v2")
RTT_MODES = (TLS_MODES[0], *TLS_MODES[2:])


def rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def group_by(records, *fields):
    index = defaultdict(list)
    for row in records:
        index[tuple(row[field] for field in fields)].append(row)
    return index


def mid(records, field):
    return median(float(row[field]) for row in records)


def interval(before, after, field, inverse=False):
    control = group_by(before, "round")
    treatment = group_by(after, "round")
    if control.keys() != treatment.keys() or len(control) not in (5, 7):
        raise ValueError(f"unmatched benchmark rounds for {field}")
    paired = [(mid(control[key], field), mid(treatment[key], field)) for key in sorted(control)]
    ratios = [a / b if inverse else b / a for a, b in paired]
    rng = Random(10024)
    draws = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(20_000))
    return f"{median(ratios):.3f}× [{draws[499]:.3f}, {draws[19_499]:.3f}]"


def row(*cells):
    return "| " + " | ".join(map(str, cells)) + " |"


def comparison_metrics(samples, throughput="goodput"):
    return f"{mid(samples, throughput)/1000:.2f} / {mid(samples, 'p99_us')/1000:.2f}"


def workspace_lines(data):
    index = group_by(data, "group", "batch", "implementation")
    lines = ["## Scratch allocation and isolated CUDA events", "",
             "Each kernel cell shows the median of seven round medians in µs, followed by global scratch bytes per request. "
             "Speedups divide the reference interval by the compact interval within each round.", "",
             row("Group", "Batch", "V7 SoA", "Compact SoA", "cuPQC", "Compact vs V7, 95% CI", "Compact vs cuPQC, 95% CI"),
             "|---|---:|---:|---:|---:|---:|---:|"]
    for letter, group in GROUPS.items():
        for batch in (1, 4, 8, 16, 32, 64, 128):
            samples = [index[group, str(batch), impl] for impl in BACKENDS]
            cells = [f"{median(mid(r, 'kernel_us') for r in group_by(s, 'round').values()):.2f} / "
                     f"{mid(s, 'workspace_bytes_per_request'):.0f}" for s in samples]
            lines.append(row(letter, batch, *cells, interval(samples[0], samples[1], "kernel_us", inverse=True),
                             interval(samples[2], samples[1], "kernel_us", inverse=True)))
    return lines + [""]


def colocation_lines(data):
    index = group_by(data, "group", "streams", "batch", "implementation")
    lines = ["## Stream co-location", "",
             "Cells give successful throughput in k requests/s and p99 in ms. Batch latency starts before validation, RNG "
             "and Eager submission, and ends after host and device cleanup. Both routes enqueue all streams in a wave before waiting. "
             "The measured wall interval includes host service and stream competition.", "",
             row("Group", "Batch", "Streams", "cuda_v2", "cuPQC", "CUDA / cuPQC rate, 95% CI", "p99 speedup, 95% CI"),
             "|---|---:|---:|---:|---:|---:|---:|"]
    for letter, group in GROUPS.items():
        if not any(key[0] == group for key in index):
            continue
        for batch in (16, 32):
            for streams in (1, 2, 4, 8):
                native = index[group, str(streams), str(batch), "cuda_v2"]
                vendor = index[group, str(streams), str(batch), "cupqc_async"]
                lines.append(row(letter, batch, streams, comparison_metrics(native, "requests_per_s"),
                                 comparison_metrics(vendor, "requests_per_s"), interval(vendor, native, "requests_per_s"),
                                 interval(vendor, native, "p99_us", inverse=True)))
    return lines + [""]


def open_loop_lines(data):
    index = group_by(data, "group", "scenario", "sla_us", "policy", "target_rate")
    lines = ["## Four-way open-loop system comparison", "",
             "Maximum tested rate requires all seven rounds to pass the frozen sustainability gate. Each cell gives "
             "offered k/s, then successful k/s / p99 ms / successful GPU share at that route's selected rate. "
             "A dash marks no qualifying rate.", "",
             row("Group", "Scenario", "SLA ms", *POLICIES), "|---|---|---:|---:|---:|---:|---:|"]
    comparable = []
    for letter in ("A", "B"):
        for scenario in ("Steady", "Burst"):
            for sla in ("1000", "2000", "5000"):
                prefix = GROUPS[letter], scenario, sla
                policies = {policy: {} for policy in POLICIES}
                for (*key, policy, rate), samples in index.items():
                    if tuple(key) == prefix and len(samples) == 7 and all(s["sustainable"] == "1" for s in samples):
                        policies[policy][int(rate)] = samples
                cells = []
                for policy in POLICIES:
                    passing = policies[policy]
                    best = max(passing, default=None)
                    cells.append(f"{best/1000:g} · {comparison_metrics(passing[best])} / "
                                 f"{mid(passing[best], 'gpu_success_ratio'):.1%}" if best else "—")
                lines.append(row(letter, scenario, int(sla)//1000, *cells))
                raw = policies[POLICIES[1]]
                for treatment in POLICIES[2:]:
                    other = policies[treatment]
                    rate = max(raw.keys() & other.keys(), default=None)
                    result = ("—", "—", "—")
                    if rate is not None:
                        result = (f"{rate/1000:g}", interval(raw[rate], other[rate], "goodput"),
                                  interval(raw[rate], other[rate], "p99_us", inverse=True))
                    comparable.append(row(letter, scenario, int(sla)//1000, treatment, *result))
    return lines + ["", "### Changes relative to raw cuPQC at the same offered rate", "",
                    "Each pair uses its highest shared all-pass rate. This comparison keeps offered load fixed.", "",
                    row("Group", "Scenario", "SLA ms", "Treatment", "Offered k/s", "Goodput speedup, 95% CI", "p99 speedup, 95% CI"),
                    "|---|---|---:|---|---:|---:|---:|", *comparable, ""]


def tls_lines(data, rtt_data):
    index = group_by(data, "group", "concurrency", "mode")
    lines = ["## Full TLS with raw cuPQC control", "",
             "Five paired rounds use the same certificate, cipher suite, four-core budget, exporter and verified application records. "
             "The raw treatment uses a single fixed Eager flight with serial GPU then CPU key agreement.", "",
             row("Group", "Concurrency", "Path", "Handshakes/s", "p50 / p99 ms", "GPU share", "Throughput vs raw, 95% CI",
                 "p99 speedup vs raw, 95% CI"), "|---|---:|---|---:|---:|---:|---:|---:|"]
    for letter in ("A", "B"):
        for concurrent in (64, 128):
            raw = index[GROUPS[letter], str(concurrent), TLS_MODES[1]]
            for mode in TLS_MODES:
                samples = index[GROUPS[letter], str(concurrent), mode]
                ratios = ("—", "—") if mode == TLS_MODES[1] else (interval(raw, samples, "handshakes_per_s"),
                                                                   interval(raw, samples, "p99_us", inverse=True))
                offloaded = median(float(r["gpu_requests"]) / float(r["connections"]) for r in samples)
                lines.append(row(letter, concurrent, mode, f"{mid(samples, 'handshakes_per_s'):.0f}",
                                 f"{mid(samples, 'p50_us')/1000:.2f} / {mid(samples, 'p99_us')/1000:.2f}",
                                 f"{offloaded:.1%}", *ratios))

    rtt = group_by(rtt_data, "group", "rtt_ms", "mode")
    lines.extend(["", "## Full TLS with per-connection link delay", "",
                  "128 concurrent connections and five interleaved rounds per point. Each handshake BIO flight waits for RTT/2. "
                  "The server phase spans receipt of ClientHello through emission of ServerHello and excludes artificial transit. "
                  "Phase/wall is the median of per-connection shares. Phase/RTT uses nominal RTT, with no ratio at zero RTT.", "",
                  row("Group", "RTT ms", "Path", "Handshakes/s", "p50 / p99 ms", "Server phase p50 µs", "Phase / wall",
                      "Phase / RTT", "Injected p50 ms", "Process CPU µs/handshake"),
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for letter in ("A", "B"):
        for delay in (0, 1, 10):
            for mode in RTT_MODES:
                samples = rtt[GROUPS[letter], str(delay), mode]
                ratio = f"{mid(samples, 'server_negotiation_rtt_p50_pct'):.2f}%" if delay else "—"
                lines.append(row(letter, delay, mode, f"{mid(samples, 'handshakes_per_s'):.0f}",
                                 f"{mid(samples, 'p50_us')/1000:.2f} / {mid(samples, 'p99_us')/1000:.2f}",
                                 f"{mid(samples, 'server_negotiation_p50_us'):.1f}",
                                 f"{mid(samples, 'server_negotiation_share_p50_pct'):.2f}%", ratio,
                                 f"{mid(samples, 'injected_link_p50_us')/1000:.2f}",
                                 f"{mid(samples, 'process_cpu_us_per_handshake'):.0f}"))
    return lines + [""]


def v8_sections(directory, tag):
    names = ("cupqc_events", "gpu_colocation", "system_open_loop", "system_tls", "tls_rtt")
    files = [directory / f"{tag}_{name}.csv" for name in names]
    events, colocation, open_loop, tls, rtt = map(rows, files)
    return [*workspace_lines(events), *colocation_lines(colocation), *open_loop_lines(open_loop), *tls_lines(tls, rtt),
            " · ".join(f"[{name} CSV]({file.name})" for name, file in zip(names, files)), ""]
