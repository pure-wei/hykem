# X25519MLKEM768 GPU profile

Backend `cupqc_async`, CPU set `0,2,4,6`. [Profiler log](v7_sm89_cupqc_async_ncu.log)

## Counter availability

- B=128: ==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to access NVIDIA GPU Performance Counters on the target device 0. For instructions on enabling permissions and to get more information see https://developer.nvidia.com/ERR_NVGPUCTRPERM.
- B=128: per-stage Event attribution is available for native CUDA backends.
