# SecP256r1MLKEM768 GPU profile

Backend `cuda_v2`, CPU set `0,2,4,6`. [Profiler log](v4_sm89_group_b_ncu.log)

## Counter availability

- B=128: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.

[CUDA Event samples](v4_sm89_group_b_ncu_events.csv)

### CUDA Graph event intervals

Each row uses arithmetic means across diagnostic batches. Percentages use the stage sum plus transfer and cleanup intervals as the denominator.

| B | Samples | Hash | MatrixGen | Noise | NTT-Fused | Transfer / device cleanup / event boundary | Total (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 48 | 52.31 µs (26.6%) | 28.59 µs (14.5%) | 10.15 µs (5.2%) | 8.52 µs (4.3%) | 96.96 µs (49.3%) | 196.53 |

Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. Stage intervals include each kernel's memory accesses and timing markers. The last category includes transfer, slot cleansing and the graph event boundary. CUDA Events do not expose hardware counters or isolate launch and memory stalls.
