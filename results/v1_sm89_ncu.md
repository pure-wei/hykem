# Group A GPU profile

Backend `cuda_baseline`, CPU set `0,2,4,6`. [Profiler log](v1_sm89_ncu.log)

## Counter availability

- B=1: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=4: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=8: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=16: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=32: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=64: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=128: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.

[CUDA Event samples](v1_sm89_ncu_events.csv)

### CUDA Graph event intervals

Each row uses arithmetic means across diagnostic batches. Percentages use the stage sum plus transfer and cleanup intervals as the denominator.

| B | Samples | SHA3/SHAKE | Matrix sampling | NTT/multiply/INTT | CBD/decode/encode | H2D/D2H/cleanup and graph boundary | Total (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 333.81 µs (63.5%) | 18.31 µs (3.5%) | 26.47 µs (5.0%) | 20.60 µs (3.9%) | 126.47 µs (24.1%) | 525.67 |
| 4 | 48 | 391.53 µs (58.8%) | 19.02 µs (2.9%) | 20.94 µs (3.1%) | 17.31 µs (2.6%) | 216.94 µs (32.6%) | 665.74 |
| 8 | 48 | 370.00 µs (60.8%) | 18.95 µs (3.1%) | 28.85 µs (4.7%) | 22.12 µs (3.6%) | 168.58 µs (27.7%) | 608.50 |
| 16 | 48 | 371.03 µs (57.1%) | 58.75 µs (9.0%) | 12.34 µs (1.9%) | 56.47 µs (8.7%) | 151.21 µs (23.3%) | 649.79 |
| 32 | 48 | 395.50 µs (58.1%) | 56.97 µs (8.4%) | 12.84 µs (1.9%) | 58.46 µs (8.6%) | 156.87 µs (23.0%) | 680.65 |
| 64 | 48 | 537.34 µs (62.6%) | 65.62 µs (7.6%) | 17.21 µs (2.0%) | 45.46 µs (5.3%) | 192.57 µs (22.4%) | 858.20 |
| 128 | 48 | 753.68 µs (67.3%) | 66.32 µs (5.9%) | 22.56 µs (2.0%) | 16.14 µs (1.4%) | 260.46 µs (23.3%) | 1119.16 |

Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. Stage intervals include each kernel's memory accesses and timing markers. The last category includes wall-clock slot cleansing and the graph event boundary. CUDA Events do not expose hardware counters or isolate launch and memory stalls.
