# X25519MLKEM768 GPU profile

Backend `cuda_v2`, CPU set `0,2,4,6`. [Profiler log](v6_sm89_group_a_ncu.log)

## Counter availability

- B=128: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.

[CUDA Event samples](v6_sm89_group_a_ncu_events.csv)

### CUDA Graph event intervals

Each row uses arithmetic means across diagnostic batches. Percentages use the stage sum plus transfer and cleanup intervals as the denominator.

| B | Samples | Hash | MatrixGen | Noise | NTT-Fused | Transfer / device cleanup / event boundary | Total (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 48 | 66.27 µs (21.1%) | 33.61 µs (10.7%) | 11.14 µs (3.6%) | 26.19 µs (8.4%) | 176.44 µs (56.3%) | 313.66 |

Matrix sampling includes the public rejection loop and any continuation SHAKE blocks. Stage intervals include each kernel's memory accesses and timing markers. The last category includes transfer, slot cleansing and the graph event boundary. CUDA Events do not expose hardware counters or isolate launch and memory stalls.
