# P01 SGEMM

*Weeks 2–3 · Global mem → shared mem → beat cuBLAS — Difficulty: Starter*

**Project 01: Tiled SGEMM — Reach 60–70% of Your 3050's Peak TFLOPS**

Write a raw CUDA matrix multiply without cuBLAS. Naive version first — it will be 10× slower than it should be. Profile, understand why, fix it.

### Week 2 — Naive kernel + profiling baseline

- [ ] Write naive GEMM: one thread = one output element, global memory only → `src/sgemm_naive.cu`
- [ ] Test correctness vs numpy matmul (fp32, tolerance 1e-4) → `make run-check`
- [ ] Profile with ncu — identify it as "memory bound", record L2 cache hit rate → `reports/`
- [ ] Compute arithmetic intensity of your naive kernel (FLOPS / bytes moved)

### Week 3 — Tiled kernel + benchmark table

- [ ] Implement tiled GEMM: load tiles into `__shared__` memory, compute locally → `src/sgemm_tiled.cu`
- [ ] Fix bank conflicts: pad shared memory arrays, verify with ncu bank conflict counter
- [ ] Benchmark table: naive vs tiled vs cuBLAS at sizes 512², 1024², 4096² → `make run-bench`
- [ ] README: annotated diagram of the tiling strategy + your TFLOPS numbers

### 🔽 Week 3+ — Read the PTX your kernel generates *(lower-level, optional)*

- [ ] Dump PTX for both naive and tiled kernels → `make ptx` (dumps to `reports/ptx/`)
- [ ] Find `ld.global` vs `ld.shared` — confirm shared memory loads appear in inner loop
- [ ] Look for `st.local` / `ld.local` — if present, you have a register spill, fix it
- [ ] Check `bar.sync` count — matches your `__syncthreads()` calls
- [ ] Add `const __restrict__` to kernel args, redump PTX — spot `ld.global.nc` appearing (L1 texture cache for read-only)
- [ ] Use Godbolt with CUDA NVCC + flag `--ptx` to browse PTX interactively

`make ptx` / `make sass` print an opcode histogram for exactly these instructions, so
the before/after of each change is one line rather than a manual grep.

### Results

Target is 60–70% of peak. The tiled kernel reaches **88% of cuBLAS at 4096²**.

| Size | Kernel | Block (threads) | Grid (blocks) | Time (ms) | TFLOPS | % of peak | % of cuBLAS |
|---|---|---|---|---|---|---|---|
| 512² | naive | 16×16 | 32×32 | 0.621 | 0.43 | 11% | 13% |
| 512² | tiled, `PATCH=1` | 16×16 | 32×32 | 0.473 | 0.57 | 14% | 17% |
| 512² | **tiled, `PATCH=8`** | 16×16 | 4×4 | 0.121 | 2.22 | 54% | 67% |
| 512² | cuBLAS | — | — | 0.082 | 3.28 | 80% | 100% |
| 1024² | naive | 16×16 | 64×64 | 5.419 | 0.40 | 10% | 10% |
| 1024² | tiled, `PATCH=1` | 16×16 | 64×64 | 3.730 | 0.58 | 14% | 13% |
| 1024² | **tiled, `PATCH=8`** | 16×16 | 8×8 | 0.702 | 3.06 | 74% | 71% |
| 1024² | cuBLAS | — | — | 0.499 | 4.30 | 104% | 100% |
| 4096² | naive | 16×16 | 256×256 | 436.9 | 0.32 | 8% | 11% |
| 4096² | tiled, `PATCH=1` | 16×16 | 256×256 | 309.3 | 0.44 | 11% | 16% |
| 4096² | **tiled, `PATCH=8`** | 16×16 | 32×32 | 56.0 | 2.46 | 60% | 88% |
| 4096² | cuBLAS | — | — | 49.0 | 2.81 | 68% | 100% |

With `PATCH=8` a 16×16 block covers 128×128 elements of C instead of 16×16, so the grid is
8 times smaller in each direction. cuBLAS does not publish its launch sizes.

Each thread of the tiled kernel computes a `PATCH` × `PATCH` patch of C. With `PATCH=1`,
every multiply-add needs two shared-memory reads, and that is what limits it. With
`PATCH=8`, 16 reads feed 64 multiply-adds. `TILE_DIM` is 16 in both tiled rows, and a plain
`make` builds `PATCH=8`.

**How it was measured.** Each kernel was timed on its own, right after cuBLAS, with
`make run-probe ARGS="--only tiled --sizes 512,1024,4096 --reps 10"` (best of 10 after 1
warmup). The table shows the median of three such runs. Time the kernels separately: in a
combined run the long naive launches come first, and the tiled kernel then measured only
about 55% of cuBLAS at 1024².

**Read "% of cuBLAS" first; it is the steadier column.** It compares against cuBLAS from the
same run, and stayed within about 1 percentage point across the three runs. The GPU clock is
not locked, so absolute times can move much more.

"% of peak" is against the 4.12 TFLOPS measured in P00 (4.33 theoretical at 1.057 GHz, see
[`docs/hardware-spec-sheet.md`](../../docs/hardware-spec-sheet.md)). The GPU can run well
above 1.057 GHz, which is how cuBLAS shows more than 100% at 1024². The 4096² runs are
much longer and probably limited by the 35 W power cap.

### Layout

| Path | What |
|---|---|
| `src/sgemm.cuh` | the row-major convention, the shared `SgemmLauncher` signature, `TILE_DIM`, host helpers |
| `src/sgemm_naive.cu` | Week 2 kernel — **your** code |
| `src/sgemm_tiled.cu` | Week 3 kernel — **your** code |
| `bench/sgemm_bench.cu` | timing harness + cuBLAS baseline, emits the markdown table above |
| `correctness/check_sgemm.cu` | simple check against a CPU reference — **your** code |
| `correctness/check_sgemm_full.cu` | full checker: rel-tol 1e-4 against a CPU or numpy reference, any shape, variant and block options |
| `correctness/reference.py` | numpy matmul reference → raw float32 dumps for `--data` |
| `reports/ptx/`, `reports/sass/` | `make ptx` / `make sass` output |

Both kernels compile into objects that the benchmark and the checker link against, so there
is one copy of each kernel and the same code is what gets timed and what gets verified.

### Commands

```sh
make                                  # build bench + checker
make run-check                        # simple checker
make run-check-full                   # full checker, CPU reference, 512³
make run-check-full ARGS="1024 1024 1024"  # bigger CPU reference (slower)
make reference SHAPE="1024 1024 1024" # numpy reference → correctness/data/
make run-check-full ARGS="--data correctness/data"
make run-bench                        # 512², 1024², 4096²
make run-bench SIZES="2048"           # one size
make clean && make TILE=32 PATCH=4    # other tile / patch size (clean needed)
make ptx                              # PTX dump + opcode histogram
make sass                             # SASS dump + register/spill report
```

`reference.py` needs numpy, which is not currently installed in this machine's default
python — `pip install numpy` (P08+ will want it regardless). Until then `make run-check-full`
uses the built-in CPU reference, which needs nothing.

Correctness is checked at two tolerances on purpose: `correctness/` uses 1e-4 against a
double-accumulated reference (the roadmap's requirement), while `bench/` uses 1e-3 against
cuBLAS, because cuBLAS reorders the K accumulation and fp32 results legitimately diverge in
the last bits as K grows. The bench check is a guard against timing a kernel that computes
garbage, not the real correctness test.

**You'll need to figure out:** thread/block/grid hierarchy, `__shared__` memory lifetime, `__syncthreads()`, memory coalescing, shared memory bank conflicts, occupancy vs register count, roofline model, PTX `ld.global` vs `ld.shared`, register spill → `st.local`

**Resources:**
- [CUDA Guide — Shared Memory](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory)
- [Simon Boehm — How to Optimize CUDA Matmul](https://siboehm.com/articles/22/CUDA-MMM)
- [NVIDIA Blog — Using Shared Memory](https://developer.nvidia.com/blog/using-shared-memory-cuda-cc/)
- [CUDA by Example — Ch3–5](https://developer.nvidia.com/cuda-example)
- [PTX ISA Reference (use as dictionary)](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
- [Godbolt — Compiler Explorer (CUDA NVCC + --ptx)](https://godbolt.org/)
