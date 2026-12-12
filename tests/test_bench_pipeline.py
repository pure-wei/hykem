import csv
import json
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_interleaving_keeps_both_profiles_adjacent_and_reverses_order():
    from run_phase1_bench import profile_order

    assert profile_order(1) == ("openssl_generic", "openssl_avx2")
    assert profile_order(2) == ("openssl_avx2", "openssl_generic")
    assert profile_order(7) == ("openssl_generic", "openssl_avx2")


def test_physical_core_selection_intersects_process_affinity(tmp_path):
    from run_phase1_bench import physical_cpus

    for cpu, siblings in {1: "0-1", 2: "2-3", 3: "2-3", 8: "8,12"}.items():
        topology = tmp_path / f"cpu{cpu}" / "topology"
        topology.mkdir(parents=True)
        (topology / "thread_siblings_list").write_text(siblings)

    assert physical_cpus({1, 2, 3, 8}, tmp_path) == [1, 2, 8]


def test_analyzer_pairs_rounds_before_estimation_and_reports_slo(tmp_path):
    runs = tmp_path / "runs.csv"
    stage_fields = ("t_pre", "t_x", "t_kem", "t_k", "t_post")
    data = []
    for round_id in range(1, 8):
        for backend in ("openssl_avx2", "openssl_generic"):
            is_baseline = backend == "openssl_generic"
            throughput = 100 * round_id * (1 if is_baseline else 2)
            row = {"group": "X25519MLKEM768", "backend": backend, "threads": 1,
                   "batch": 1, "timing_scope": "hybrid_server_complete", "include_rng": 1,
                   "round": round_id, "requests": 10, "throughput_rps": throughput,
                   "wall_ns": 10_000_000_000 // throughput, "cpu_ns_per_request": 1000,
                   "p50_ns": 1000, "p95_ns": 2000, "p99_ns": 3001 if is_baseline else 3000,
                   "p99_limit_ns": 3000,
                   "request_timeout_ns": 4000, "request_timeouts": 0,
                   "within_limits": 0 if is_baseline else 1}
            row.update({f"{field}_mean_ns": 2000 for field in stage_fields})
            data.append(row)
    with runs.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=data[0])
        writer.writeheader()
        writer.writerows([*data[::2], *reversed(data[1::2])])

    proc = subprocess.run([sys.executable, str(ROOT / "scripts/analyze_stats.py"),
                           "--input", str(runs), "--output-dir", str(tmp_path)],
                          text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    results = json.loads((tmp_path / "confidence_intervals.json").read_text())
    speedup, = results["paired_speedups"]
    assert speedup["rounds"] == 7
    assert speedup["estimate"] == pytest.approx(2.0)
    assert speedup["ci95_low"] == pytest.approx(2.0)
    assert speedup["ci95_high"] == pytest.approx(2.0)
    assert {row["backend"]: row["runs_within_limits"] for row in results["runs"]} == {
        "openssl_avx2": 7, "openssl_generic": 0,
    }
    assert (tmp_path / "summary.md").is_file()
    assert (tmp_path / "stage_breakdown.png").is_file()


def test_v9_figures_render_the_archived_experiments(tmp_path):
    out = tmp_path / "figures_sm89"
    proc = subprocess.run([sys.executable, str(ROOT / "scripts/generate_paper_figures.py"),
                           "--arch", "sm_89", "--revision", "v9", "--results-dir", str(ROOT / "results"),
                           "--out-dir", str(out)], text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr
    assert {p.name for p in out.iterdir()} == {
        f"{stem}.{suffix}"
        for stem in ("fig7_v9_scalar_avx2_reverse_split", "fig8_v9_open_loop_5ms_and_tls")
        for suffix in ("pdf", "png")
    }
    tex = (tmp_path / "tables/table_v9_ablation.tex").read_text()
    for expected in (
        r"\textbf{Reverse split relative to same-round AVX2 CPU (95\% CI)}",
        r"Scalar ($\mu$s) & AVX2 ($\mu$s)",
        "128 & 846.8 & 200.4 & 4.23 & 55.7 & 81.3",
        "Reverse split & 128 & 587.9 & 213.74",
        "Full offload & 128 & 977.5 & 112.09",
        "128 & 2.470 [1.812, 2.484]",
        "Burst & Reverse split & 72 & 72.34 & 1.327 & 58.7",
        "Load-Shift & Reverse split & 72 & 72.23 & 1.754 & 61.4",
        "0 & 0.818 & 1.0049",
        "1 & 0.597 & 1.0036",
    ):
        assert expected in tex
