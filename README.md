# leetgpu-rms-normalization

A local stand-in for the LeetGPU [RMS Normalization](https://leetgpu.com/challenges/rms-normalization)
judge, for iterating without using the daily submission limit.

```bash
./run.sh solutions/v1.cu      # like "Run": compile + the example test
./submit.sh solutions/v1.cu   # like "Submit": 7 functional tests, the performance test, occupancy, resource usage
./debug.sh solutions/v1.cu functional memcheck   # compute-sanitizer: faulting source line
```

Put each version of your code in `solutions/`. `submit.sh` also saves its output to
`results/<name>-<timestamp>.txt`.

## What matches LeetGPU

Taken from the challenge definition (`challenges/medium/50_rms_normalization/challenge.py` in
[AlphaGPU/leetgpu-challenges](https://github.com/AlphaGPU/leetgpu-challenges)):

- Signature `extern "C" void solve(const float* input, float gamma, float beta, float* output, int N, float eps)`;
  `gamma` and `beta` are scalars.
- Reference `rms = sqrt(mean(input^2) + eps)`, `output = gamma * input / rms + beta`. Every element
  must pass `|got - ref| <= 1e-5 + 1e-5 * |ref|` (`torch.allclose`).
- The 7 functional tests: `[1,2,3]`; `[5]` with gamma = 2, beta = -1; 4 zeros; `[-1..-5]`;
  `[0,1,2]` with gamma = 0.5, beta = -1; 8 values in U(-100, 100) with gamma = 1.5;
  2,000 values in U(-100, 100) with gamma = 1.3. eps = 1e-5 everywhere.
- Performance test: N = 100,000 in U(-10, 10), gamma = 1.5, beta = 0. It has been 100,000 in every
  version of the challenge definition.
- CUDA 12.8, compiled with `-O3 -arch=sm_80 -rdc=true`, so register counts match what LeetGPU
  shows. Override with `NVCC_FLAGS="..." ./submit.sh ...`.

## Where it differs

- **GPU**: A100 PCIe 40GB (1,555 GB/s) instead of LeetGPU's A100 80GB (1,935-2,039 GB/s).
  The performance test only moves 800 KB (400 KB in, 400 KB out), well under a microsecond at
  peak bandwidth, so its time is mostly kernel launches and the synchronization needed for the
  global sum of squares; the memory difference should matter little.
- **Reference**: torch computes it in FP32 on the GPU; here it is computed in double on the CPU
  and rounded to float. They differ by about 1e-7 relative, far below the tolerance.
- **Random values**: generated with `std::mt19937_64`, not torch, so the numbers differ
  but the sizes and distributions are the same.
- **Output**: LeetGPU allocates it with `torch.empty(N)`. Here it is set to NaN before every
  call, so an element that is never written always fails.
- **Out-of-bounds guards**: `input` is followed by 1 MB of NaN, so reading past N makes the sum of
  squares, and with it every output, NaN. On LeetGPU the memory after a tensor usually holds other
  tensors, so such reads give wrong answers there even if they are harmless on a fresh machine.
  `output` is followed by 255 sentinel floats that are checked after every call, so writing past
  `output[N - 1]` fails too. `debug.sh` turns the guards off (`HARNESS_GUARDS=0`) so that
  compute-sanitizer sees the real buffer bounds.
- **Timing**: LeetGPU's exact method is not public. Each call to `solve()` is timed with CUDA
  events on the default stream (5 warmup calls, median of 20), twice:
  - *L2 warm*: repeated calls; the data stays in the 40 MB L2.
  - *L2 cold*: L2 is flushed before every call, so the input comes from DRAM.
- **Shared Mem** in the resource table is static shared memory from ptxas; dynamic shared
  memory requested at launch is not included.
- **Occupancy** (not shown by LeetGPU): after the timing runs, `solve()` is called 5 more times
  with CUPTI launch tracing (what nsys uses). For each kernel it launches, the report shows the
  grid, block and dynamic shared memory, the theoretical occupancy from
  `cudaOccupancyMaxActiveBlocksPerMultiprocessor` and which resource limits it, the number of
  waves, and the kernel's GPU time (L2 warm). Achieved occupancy needs Nsight Compute performance
  counters, which rented containers usually do not allow (`ERR_NVGPUCTRPERM`). The report is
  skipped under compute-sanitizer, which does not allow a second CUPTI subscriber.

## Self-check

```bash
./submit.sh solutions/starter.cu       # official empty starter: must fail
./submit.sh solutions/sanity_host.cu   # computes on the CPU: must pass (timing meaningless)
```
