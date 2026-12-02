# Group A GPU profile

Backend `cuda_v2`, CPU set `0,2,4,6`. [Profiler log](v2_sm89_ncu.log)

## Counter availability

- B=1: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=4: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=8: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=16: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=32: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=64: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=128: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.

[CUDA Event samples](v2_sm89_ncu_events.csv)

### CUDA Graph event intervals

Each row uses arithmetic means across diagnostic batches. Percentages use the stage sum plus transfer and cleanup intervals as the denominator.

| B | Samples | Hash | MatrixGen | Noise | NTT-Fused | Transfer / device cleanup / event boundary | Total (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 48 | 26.62 µs (24.6%) | 15.27 µs (14.1%) | 6.97 µs (6.4%) | 8.22 µs (7.6%) | 51.20 µs (47.3%) | 108.28 |
| 4 | 48 | 27.26 µs (26.8%) | 15.45 µs (15.2%) | 7.02 µs (6.9%) | 8.59 µs (8.5%) | 43.21 µs (42.6%) | 101.54 |
| 8 | 48 | 27.09 µs (26.4%) | 15.47 µs (15.1%) | 7.17 µs (7.0%) | 8.01 µs (7.8%) | 44.79 µs (43.7%) | 102.53 |
| 16 | 48 | 41.30 µs (17.1%) | 35.77 µs (14.8%) | 16.08 µs (6.7%) | 15.40 µs (6.4%) | 132.71 µs (55.0%) | 241.26 |
| 32 | 48 | 46.90 µs (18.5%) | 32.56 µs (12.8%) | 15.73 µs (6.2%) | 13.88 µs (5.5%) | 144.81 µs (57.0%) | 253.89 |
| 64 | 48 | 25.46 µs (23.8%) | 17.78 µs (16.6%) | 7.26 µs (6.8%) | 8.06 µs (7.5%) | 48.39 µs (45.2%) | 106.95 |
| 128 | 48 | 52.13 µs (26.4%) | 28.45 µs (14.4%) | 10.17 µs (5.1%) | 8.53 µs (4.3%) | 98.22 µs (49.7%) | 197.50 |

Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. Stage intervals include each kernel's memory accesses and timing markers. The last category includes transfer, slot cleansing and the graph event boundary. CUDA Events do not expose hardware counters or isolate launch and memory stalls.
