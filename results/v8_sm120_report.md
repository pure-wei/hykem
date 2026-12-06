# HyKEM V8 · sm_120

GPU **NVIDIA GeForce RTX 5090**, driver 580.76.05, four physical CPU cores `0,2,4,6`. Source `1b11754` and the measured working tree. Measurements use the same fixed TLS certificate and `TLS_AES_256_GCM_SHA384`.
Server certificate PEM SHA-256 `d1fcb73e4a1d28d791f5f863b4ef7e36606bd74e47c615b63f940ab66cdbc1bb`.
CTest and 20 repeated scheduler/TLS stress runs completed before timing.
[Environment](v8_sm120_env.json) · [CTest](v8_sm120_ctest.log) · [Stress CTest](v8_sm120_stress_ctest.log) · [Device resources](v8_sm120_cuda_resources.log)

## Default CUDA kernels

| k | Kernel | Registers/thread | Stack B | Local B | Shared B/block |
|---:|---|---:|---:|---:|---:|
| 3 | Hash | 31 | 0 | 0 | 0 |
| 3 | MatrixGen | 34 | 0 | 0 | 0 |
| 3 | NoiseDecode | 30 | 0 | 0 | 0 |
| 3 | NTT-Fused | 40 | 0 | 0 | 4608 |
| 4 | Hash | 31 | 0 | 0 | 0 |
| 4 | MatrixGen | 34 | 0 | 0 | 0 |
| 4 | NoiseDecode | 30 | 0 | 0 | 0 |
| 4 | NTT-Fused | 40 | 0 | 0 | 5632 |

Group A/B use ML-KEM-768. Group C uses ML-KEM-1024.

## Closed batches

Seven paired rounds per bucket. End-to-end p50 and p99 cover CPU ECDHE, GPU transport, KEM and cleanup. Speedup is the median of same-round ratios. A crossover requires both p50 and throughput to improve.

| Group | B | CPU p50/p99 µs | Graph p50/p99 µs | CPU/Graph k req/s | Graph p50/throughput speedup | Graph Tx/Tg/kernel µs |
|---|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | 1 | 79.7/82.1 | 117.9/124.8 | 12.5/8.4 | 0.677×/0.673× | 75.7/62.7/47.9 |
| X25519MLKEM768 | 4 | 170.2/408.3 | 197.7/393.6 | 21.6/19.0 | 0.861×/0.878× | 159.3/62.4/47.7 |
| X25519MLKEM768 | 8 | 656.2/683.1 | 695.1/708.6 | 12.1/11.5 | 0.948×/0.945× | 561.2/64.2/48.6 |
| X25519MLKEM768 | 16 | 1294.4/1377.5 | 1177.1/1255.0 | 13.0/14.0 | 1.104×/1.131× | 1010.7/67.8/51.7 |
| X25519MLKEM768 | 32 | 1291.6/1551.2 | 1171.1/1320.3 | 25.1/27.8 | 1.109×/1.080× | 1022.8/65.4/51.6 |
| X25519MLKEM768 | 64 | 1970.2/2819.5 | 1576.7/2909.0 | 32.2/39.0 | 1.373×/1.329× | 1399.4/67.7/53.5 |
| X25519MLKEM768 | 128 | 3570.9/5712.5 | 2560.9/4399.8 | 32.6/48.9 | 1.398×/1.509× | 2215.8/74.9/54.1 |
| SecP256r1MLKEM768 | 1 | 101.2/107.5 | 146.0/151.6 | 9.8/6.9 | 0.692×/0.699× | 101.2/63.1/47.9 |
| SecP256r1MLKEM768 | 4 | 842.9/1118.5 | 813.3/831.8 | 4.7/4.9 | 1.029×/1.034× | 721.4/62.4/47.8 |
| SecP256r1MLKEM768 | 8 | 777.1/1161.5 | 708.9/885.8 | 9.6/10.5 | 1.070×/1.016× | 660.7/64.2/48.6 |
| SecP256r1MLKEM768 | 16 | 886.1/1199.5 | 815.0/1043.0 | 17.4/19.5 | 1.018×/1.015× | 726.1/64.6/48.9 |
| SecP256r1MLKEM768 | 32 | 1680.2/2292.1 | 1535.0/2041.0 | 18.1/20.9 | 1.256×/1.282× | 1392.5/67.2/53.2 |
| SecP256r1MLKEM768 | 64 | 2871.8/3662.5 | 1647.1/3197.9 | 21.9/37.8 | 1.761×/1.727× | 1459.2/69.1/53.8 |
| SecP256r1MLKEM768 | 128 | 4074.9/6561.4 | 3216.2/5085.2 | 29.5/39.1 | 1.270×/1.344× | 2861.5/75.0/53.8 |
| SecP384r1MLKEM1024 | 1 | 1331.0/1345.5 | 1377.9/1396.6 | 0.8/0.7 | 0.967×/0.967× | 1327.4/78.8/67.4 |
| SecP384r1MLKEM1024 | 4 | 10708.7/11251.5 | 10657.2/12394.7 | 0.4/0.4 | 1.005×/0.998× | 10529.7/87.3/67.8 |
| SecP384r1MLKEM1024 | 8 | 4289.8/9745.6 | 2726.3/5006.2 | 1.7/2.3 | 1.580×/1.454× | 3441.3/82.6/68.9 |
| SecP384r1MLKEM1024 | 16 | 8018.4/12537.1 | 5450.9/11311.7 | 1.9/2.1 | 1.005×/1.071× | 7607.4/83.2/69.7 |
| SecP384r1MLKEM1024 | 32 | 10737.1/17843.1 | 10679.9/13434.4 | 2.8/2.9 | 1.004×/1.058× | 10770.9/85.3/70.0 |
| SecP384r1MLKEM1024 | 64 | 21431.3/25324.9 | 21290.1/27053.1 | 2.9/2.9 | 1.006×/0.995× | 21651.5/88.8/69.7 |
| SecP384r1MLKEM1024 | 128 | 42859.4/47183.0 | 42531.6/45874.5 | 2.9/3.0 | 1.009×/1.015× | 42662.2/96.8/69.6 |

Confidence bounds use 20,000 bootstrap resamples of the seven paired rounds.

- X25519MLKEM768 first point-estimate crossover B=16. First bucket with both paired 95% lower bounds above 1× none.
- SecP256r1MLKEM768 first point-estimate crossover B=4. First bucket with both paired 95% lower bounds above 1× none.
- SecP384r1MLKEM1024 first point-estimate crossover B=8. First bucket with both paired 95% lower bounds above 1× B=128.

[Closed CSV](v8_sm120_groups_overlap.csv) · [Group A profile](v8_sm120_group_a_ncu.md) · [Group B profile](v8_sm120_group_b_ncu.md) · [Group C profile](v8_sm120_group_c_ncu.md)

## Open-loop migration

A sustainable test point passes the pre-set success, p99, timeout and queue growth gates in all three repetitions. Each cell shows the highest sustainable offered rate / goodput in k req/s, then p99 in ms and median successful GPU share. Policies share each offered trace and the configured thresholds. Group A uses its original load grid. B/C grids bracket each group's measured B=16 CPU throughput. [B arrivals](v8_sm120_group_b_open.conf) · [C arrivals](v8_sm120_group_c_open.conf)

| Group | Scenario | SLA ms | CPU | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | — | — | — |
| X25519MLKEM768 | Steady | 2 | 12/11.83 · 1.176 · 0.0% | — | 24/23.45 · 0.835 · 47.1% |
| X25519MLKEM768 | Steady | 5 | 40/39.63 · 2.261 · 0.0% | 40/39.52 · 1.108 · 100.0% | 40/39.59 · 3.655 · 50.8% |
| X25519MLKEM768 | Burst | 1 | — | — | — |
| X25519MLKEM768 | Burst | 2 | — | — | — |
| X25519MLKEM768 | Burst | 5 | 12/11.73 · 2.911 · 0.0% | 12/11.71 · 3.139 · 100.0% | — |
| X25519MLKEM768 | Load-Shift | 1 | — | — | — |
| X25519MLKEM768 | Load-Shift | 2 | — | — | — |
| X25519MLKEM768 | Load-Shift | 5 | — | — | — |
| SecP256r1MLKEM768 | Steady | 1 | 3.5/3.53 · 0.974 · 0.0% | 1.75/1.80 · 0.301 · 0.0% | 1.75/1.80 · 0.269 · 0.0% |
| SecP256r1MLKEM768 | Steady | 2 | 8.7/8.90 · 1.236 · 0.0% | 20.9/20.98 · 1.114 · 44.9% | 15.65/16.15 · 1.405 · 1.5% |
| SecP256r1MLKEM768 | Steady | 5 | 20.9/20.65 · 2.803 · 0.0% | 20.9/21.00 · 1.128 · 44.5% | 20.9/20.99 · 1.705 · 2.6% |
| SecP256r1MLKEM768 | Burst | 1 | 0.85/0.93 · 0.574 · 0.0% | — | — |
| SecP256r1MLKEM768 | Burst | 2 | 1.75/1.70 · 0.835 · 0.0% | 1.75/1.69 · 1.314 · 2.0% | 1.75/1.70 · 0.930 · 0.0% |
| SecP256r1MLKEM768 | Burst | 5 | 8.7/9.04 · 3.376 · 0.0% | 8.7/9.01 · 3.435 · 13.7% | 8.7/9.04 · 3.756 · 2.7% |
| SecP256r1MLKEM768 | Load-Shift | 1 | 1.75/1.67 · 0.387 · 0.0% | 1.75/1.67 · 0.401 · 0.0% | 1.75/1.67 · 0.521 · 0.0% |
| SecP256r1MLKEM768 | Load-Shift | 2 | 3.5/3.42 · 1.059 · 0.0% | 3.5/3.42 · 1.236 · 4.9% | 1.75/1.67 · 0.963 · 0.0% |
| SecP256r1MLKEM768 | Load-Shift | 5 | 3.5/3.42 · 1.909 · 0.0% | 3.5/3.42 · 1.983 · 5.8% | 3.5/3.42 · 1.991 · 0.0% |
| SecP384r1MLKEM1024 | Steady | 1 | — | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | 0.1/0.07 · 1.394 · 0.0% | 0.1/0.07 · 1.391 · 0.0% | 0.1/0.07 · 1.402 · 0.0% |
| SecP384r1MLKEM1024 | Steady | 5 | 0.2/0.17 · 3.358 · 0.0% | 0.2/0.17 · 3.368 · 0.0% | 0.2/0.17 · 3.343 · 0.0% |
| SecP384r1MLKEM1024 | Burst | 1 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | 0.1/0.07 · 3.867 · 0.0% | — | 0.1/0.07 · 2.703 · 0.0% |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | — | — | — |

Effective GPU offload points had positive successful GPU share in all three passing rounds.
Values are tested offered rates in k req/s.

| Group | Scenario | SLA ms | Fixed (A) / Reuse A (B/C) | Group calibration |
|---|---|---:|---:|---:|
| X25519MLKEM768 | Steady | 1 | — | — |
| X25519MLKEM768 | Steady | 2 | — | 24 |
| X25519MLKEM768 | Steady | 5 | 12, 40 | 12, 24, 40 |
| X25519MLKEM768 | Burst | 1 | — | — |
| X25519MLKEM768 | Burst | 2 | — | — |
| X25519MLKEM768 | Burst | 5 | 12 | — |
| X25519MLKEM768 | Load-Shift | 1 | — | — |
| X25519MLKEM768 | Load-Shift | 2 | — | — |
| X25519MLKEM768 | Load-Shift | 5 | — | — |
| SecP256r1MLKEM768 | Steady | 1 | — | — |
| SecP256r1MLKEM768 | Steady | 2 | 8.7, 12.2, 20.9 | 15.65 |
| SecP256r1MLKEM768 | Steady | 5 | 6.1, 8.7, 12.2, 15.65, 20.9 | 12.2, 15.65, 20.9 |
| SecP256r1MLKEM768 | Burst | 1 | — | — |
| SecP256r1MLKEM768 | Burst | 2 | — | — |
| SecP256r1MLKEM768 | Burst | 5 | 3.5, 6.1, 8.7 | 6.1, 8.7 |
| SecP256r1MLKEM768 | Load-Shift | 1 | — | — |
| SecP256r1MLKEM768 | Load-Shift | 2 | 3.5 | — |
| SecP256r1MLKEM768 | Load-Shift | 5 | 3.5 | — |
| SecP384r1MLKEM1024 | Steady | 1 | — | — |
| SecP384r1MLKEM1024 | Steady | 2 | — | — |
| SecP384r1MLKEM1024 | Steady | 5 | — | — |
| SecP384r1MLKEM1024 | Burst | 1 | — | — |
| SecP384r1MLKEM1024 | Burst | 2 | — | — |
| SecP384r1MLKEM1024 | Burst | 5 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 1 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 2 | — | — |
| SecP384r1MLKEM1024 | Load-Shift | 5 | — | — |

[Open-loop CSV](v8_sm120_open_loop.csv) · [Group A costs](../configs/cost_model_v8_sm120_group_a.yaml) · [Group B costs](../configs/cost_model_v8_sm120_group_b.yaml) · [Group C costs](../configs/cost_model_v8_sm120_group_c.yaml)

## Complete TLS 1.3 handshake

Medians across five interleaved rounds. Four pinned workers run the same original certificate validation, exporter and application-record checks on all paths. Each async worker owns its paused OpenSSL jobs. Negotiation spans ClientHello through ServerHello and the percentage divides phase p50 by verified session p50. TLS uses a 5 ms soft KEM routing target and an independent 10 s failure timeout.

| Group | Concurrent | Path | Handshakes/s | p50/p95/p99 µs | CPU µs/handshake | Cert p50 µs | Negotiation p50 µs (% of wall) | Scheduler CPU µs/handshake | GPU share |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| X25519MLKEM768 | 64 | native_openssl_tls | 5775 | 8181/10623/10753 | 681.0 | 81.5 | 138.8 (1.7%) | 0.0 | 0.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_fixed | 5414 | 8203/12094/14258 | 721.0 | 82.2 | 2548.2 (31.1%) | 90.0 | 100.0% |
| X25519MLKEM768 | 64 | hykem_async_tls_sla | 5616 | 8119/10822/11094 | 700.2 | 82.3 | 2279.3 (28.1%) | 94.4 | 30.5% |
| X25519MLKEM768 | 128 | native_openssl_tls | 5905 | 15784/20736/21132 | 673.3 | 81.2 | 138.8 (0.9%) | 0.0 | 0.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_fixed | 5674 | 16036/21030/21521 | 680.9 | 81.5 | 3467.4 (21.6%) | 83.8 | 100.0% |
| X25519MLKEM768 | 128 | hykem_async_tls_sla | 5718 | 15835/20892/21371 | 689.7 | 81.6 | 2702.8 (17.1%) | 90.7 | 16.4% |
| X25519MLKEM768 | 256 | native_openssl_tls | 5842 | 31347/41327/42127 | 674.5 | 81.0 | 139.6 (0.4%) | 0.0 | 0.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_fixed | 5672 | 31737/41757/42711 | 679.3 | 81.2 | 3541.6 (11.2%) | 83.0 | 100.0% |
| X25519MLKEM768 | 256 | hykem_async_tls_sla | 5760 | 31112/41211/42082 | 687.7 | 81.5 | 3423.7 (11.0%) | 89.0 | 7.8% |
| SecP256r1MLKEM768 | 64 | native_openssl_tls | 5475 | 8681/11305/11919 | 727.4 | 81.5 | 160.6 (1.9%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_fixed | 5306 | 8580/11331/11665 | 734.5 | 82.3 | 2900.9 (33.8%) | 111.5 | 100.0% |
| SecP256r1MLKEM768 | 64 | hykem_async_tls_sla | 5290 | 8624/11468/11716 | 742.3 | 82.3 | 2487.8 (28.8%) | 117.2 | 41.4% |
| SecP256r1MLKEM768 | 128 | native_openssl_tls | 5552 | 16694/22017/22460 | 717.2 | 81.2 | 159.4 (1.0%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_fixed | 5310 | 17029/22444/23006 | 729.0 | 81.5 | 3705.3 (21.8%) | 108.2 | 100.0% |
| SecP256r1MLKEM768 | 128 | hykem_async_tls_sla | 5363 | 16937/22300/22838 | 738.0 | 81.7 | 2784.5 (16.4%) | 115.3 | 20.5% |
| SecP256r1MLKEM768 | 256 | native_openssl_tls | 5473 | 33034/43780/44831 | 719.3 | 81.1 | 160.4 (0.5%) | 0.0 | 0.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_fixed | 5232 | 33969/45060/46267 | 730.0 | 81.4 | 3695.9 (10.9%) | 107.1 | 100.0% |
| SecP256r1MLKEM768 | 256 | hykem_async_tls_sla | 5444 | 32985/43741/44708 | 727.8 | 81.5 | 3447.1 (10.5%) | 113.5 | 10.7% |
| SecP384r1MLKEM1024 | 64 | native_openssl_tls | 1226 | 44540/51467/52542 | 3248.2 | 81.9 | 1405.7 (3.2%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_fixed | 1215 | 43330/51431/53055 | 3261.7 | 83.0 | 16914.1 (39.0%) | 1348.8 | 100.0% |
| SecP384r1MLKEM1024 | 64 | hykem_async_tls_sla | 1217 | 42498/51492/53174 | 3269.2 | 83.1 | 12232.1 (28.8%) | 1359.4 | 0.0% |
| SecP384r1MLKEM1024 | 128 | native_openssl_tls | 1226 | 88041/102077/103692 | 3240.4 | 81.5 | 1403.8 (1.6%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_fixed | 1226 | 86757/101097/104037 | 3233.8 | 81.9 | 19547.5 (22.5%) | 1343.4 | 100.0% |
| SecP384r1MLKEM1024 | 128 | hykem_async_tls_sla | 1230 | 86831/101025/103399 | 3236.8 | 82.0 | 16147.8 (18.6%) | 1351.7 | 0.0% |
| SecP384r1MLKEM1024 | 256 | native_openssl_tls | 1216 | 176033/204610/207304 | 3263.5 | 81.4 | 1407.6 (0.8%) | 0.0 | 0.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_fixed | 1216 | 175652/204085/206702 | 3263.2 | 81.7 | 23201.5 (13.2%) | 1340.5 | 100.0% |
| SecP384r1MLKEM1024 | 256 | hykem_async_tls_sla | 1217 | 175372/203941/207541 | 3268.6 | 81.9 | 17404.6 (9.9%) | 1353.5 | 0.0% |

[Full TLS CSV](v8_sm120_tls_handshake.csv)

## RTX 5090 reproduction

Use CUDA 12.8 or later on the sm_120 host. An optional cuPQC package must support the selected toolkit and device targets. [CUDA 12.8 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)

```bash
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --bootstrap
# Optional dual-architecture binary with the same sm_120 measurements
python3 scripts/run_arch_suite.py --arch sm_120 --cpus 0,2,4,6 --cuda-architectures '89;120'
```

## Cross-generation comparison (Ada sm_89 versus Blackwell sm_120)

Both sides use `path=gpu_overlap_graph`, `implementation=cuda_v2`, B=128, and the
same closed-batch instrument. Transfer and kernel improve by 45–95%; absolute
end-to-end throughput does not, because this run executes on a shared AutoDL
container whose four-core CPU baseline is roughly 0.45× the archived WSL2 host.

| Metric | 4070 Ti SUPER (sm_89) | RTX 5090 (sm_120) | Change |
|---|---:|---:|---:|
| A H2D B=128 | 44.3 µs | 10.1 µs | −77.2% |
| A D2H B=128 | 41.1 µs | 7.7 µs | −81.3% |
| A kernel B=128 | 97.9 µs | 54.1 µs | −44.7% |
| B H2D B=128 | 44.6 µs | 11.5 µs | −74.3% |
| B D2H B=128 | 44.8 µs | 7.2 µs | −83.9% |
| B kernel B=128 | 99.3 µs | 53.8 µs | −45.8% |
| C H2D B=128 | 56.9 µs | 14.4 µs | −74.7% |
| C D2H B=128 | 49.9 µs | 10.4 µs | −79.2% |
| C kernel B=128 | 1324.2 µs | 69.6 µs | −94.7% |

[Fig 7](figures_sm120/fig7_arch_scaling_sm89_vs_sm120.pdf) ·
[Fig 6](figures_sm120/fig6_tls_rtt.pdf) ·
[PAPER_SUMMARY_SM120.md](PAPER_SUMMARY_SM120.md)

### Missing inputs

`cuPQC-PK 0.6.0` has no `sm_120` support, so the build runs with
`HYKEM_HAVE_CUPQC=OFF` and the paired vendor comparison (Fig 5) and the system
stack ablation (Fig 6 of the V8 archive) are not produced. Nsight Compute
counters are unavailable (`RmProfilingAdminOnly: 1`; the container lacks
`CAP_SYS_ADMIN`), so every timing here is a CUDA Event measurement and the
counter tables are omitted rather than substituted.
