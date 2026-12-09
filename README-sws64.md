# llama.cpp for Sunway SW64 (SW8A)

This branch (`sw64`) adds SIMD acceleration and platform fixes for the Sunway
SW64 / SW8A processor. It is based on upstream llama.cpp **v1.1.1** and keeps
all SW64 changes as three separate, rebase-friendly commits.

## Patches on top of upstream

| Commit | Files | What it does |
|---|---|---|
| `sw64: 32-byte alignment for SW8A SIMD` | 6 | `GGML_MEM_ALIGN=32`; pad `GGML_TENSOR_SIZE`; aligned alloc/free for the scheduler context buffer, CPU `work_data` and the graph meta buffer. SW8A `VLDD` needs 32-byte alignment — without this the BF16 SIMD kernels never execute. |
| `sw64: BF16/f32 SIMD dot kernels (VMAS)` | `vec.cpp` | BF16 dot via `VFCVTHS` (BF16→f32, a free identity conversion) and `VMAS` f32 multiply-accumulate: 16 elements/iter, 4 accumulators, ~11× scalar. f32 dot via `VMAS`, ~12× scalar. Sets the FPCR HFP bit once per thread. |
| `sw64: Q8_0 dot 16-way unroll` | `quants.c` | SW8A has no integer vector multiply, so the Q8_0 dot stays scalar; unrolled to 16 elements with 4 independent accumulators, ~1.40× the plain loop, decode +18–21%. |

Diagnostic knob:

- `GGML_SW64_Q8_SCALAR=1` — restore the plain Q8_0 scalar loop at runtime
  (useful for same-binary A/B measurements).

## Build

Tested with GCC 10.3.1 for `sw_64` (UOS Server 20):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_FLAGS="-march=sw8a -msimd" \
  -DCMAKE_CXX_FLAGS="-march=sw8a -msimd" \
  -DGGML_NATIVE=ON -DGGML_OPENMP=ON \
  -DGGML_BLAS=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF \
  -DLLAMA_CURL=OFF

cmake --build build -j"$(nproc)" --target llama-bench llama-server
```

Production-like runtime (48 decode threads, up to 192 prefill threads, NUMA
node 0):

```bash
env -u OMP_PROC_BIND -u OMP_PLACES GOMP_CPU_AFFINITY=0-255 \
  numactl --membind=0 ./build/bin/llama-server \
  -m Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf \
  -t 48 -tb 192 -c 8192 --poll 0 --poll-batch 1 --metrics --port 8081
```

## Measured results

Sunway SW64, shared machine, same-binary A/B comparisons only. Numbers are
ranges because machine load varies.

| Weight format | Decode (tg32, `-t 48`) | Prefill (pp256, `-tb 192`) |
|---|---|---|
| **Q8_K_XL (recommended)** | **~5.0–7.7 t/s** | **~31–36 t/s** |
| BF16 / FP16 | −12~39% | ≈ +75% |
| Q4_K_XL | −38% | −58% |

Why Q8 wins on decode:

- Decode is memory-bound. Q8 uses 1 byte/weight; BF16/FP16 use 2 bytes/weight.
  The BF16 SIMD dot is fast, but doubling the weight traffic costs more than
  the scalar Q8 dot saves.
- SW8A has **no integer vector multiply** and **no byte-widening instruction**,
  so int8 dot products cannot be SIMD-ized (verified against the SW64 Core4
  ISA manual). Scalar unrolling is the practical ceiling.
- BF16 and FP16 share the same H-float conversion path (`VFCVTHS`, selected by
  FPCR[3]). There is no native half-precision arithmetic and no fp8 support.

## Syncing with upstream

```bash
git remote add upstream https://github.com/ggml-org/llama.cpp   # once
git fetch upstream --tags
git rebase v1.1.2                  # replay the three SW64 commits
# resolve conflicts, rebuild, re-run the A/B benchmarks
git tag sw64-v1.1.2
git push --force-with-lease origin sw64
```

Keep the SW64 changes as three separate commits so rebases remain reviewable.
Avoid squashing them into upstream commits.

## License

MIT, same as upstream llama.cpp.
