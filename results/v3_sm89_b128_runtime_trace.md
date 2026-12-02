# B=128 CUDA runtime trace

Diagnostic only. Nsight Systems 2024.4.2, taskset 0,2,4,6, CUDA node tracing, closed B=128.

| Host API | Calls | Median µs | p99 µs |
|---|---:|---:|---:|
| `cudaGraphLaunch` | 460 | 26.21 | 291.94 |
| `cudaMemcpyAsync` | 2760 | 10.38 | 74.67 |
| `cudaMemsetAsync` | 2766 | 6.48 | 73.74 |

The CUPTI export contains runtime and CUDA event tables. It has no GPU kernel execution activity table.
Nsight Systems reported an unsupported installed driver version and used CUDA 12.6 trace libraries. Host API durations are not device kernel timings.
