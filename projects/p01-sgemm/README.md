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
- [x] Fix bank conflicts: pad shared memory arrays, verify with ncu bank conflict counter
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

The tiled kernel **matches cuBLAS at 4096²** (102%) and reaches 88–96% of it at the smaller
sizes. It is about 9× faster than the naive kernel at 4096², and its 65–70% of peak meets the
60–70% target.

| Size | Kernel | Grid (blocks) | Time (ms) | TFLOPS | % of peak | % of cuBLAS |
|---|---|---|---|---|---|---|
| 512² | naive | 32×32 | 0.715 | 0.38 | 9% | 13% |
| 512² | tiled, `PATCH=1` | 32×32 | 0.527 | 0.51 | 12% | 17% |
| 512² | **tiled, final** | 4×4 | 0.093 | 2.88 | 70% | **88%** |
| 512² | cuBLAS | — | 0.082 | 3.28 | 80% | 100% |
| 1024² | naive | 64×64 | 6.681 | 0.32 | 8% | 10% |
| 1024² | tiled, `PATCH=1` | 64×64 | 4.907 | 0.44 | 11% | 13% |
| 1024² | **tiled, final** | 8×8 | 0.801 | 2.68 | 65% | **93%** |
| 1024² | cuBLAS | — | 0.740 | 2.90 | 70% | 100% |
| 2048² | naive | 128×128 | 53.85 | 0.32 | 8% | 9% |
| 2048² | tiled, `PATCH=1` | 128×128 | 40.28 | 0.43 | 10% | 12% |
| 2048² | **tiled, final** | 16×16 | 5.989 | 2.87 | 70% | **96%** |
| 2048² | cuBLAS | — | 5.756 | 2.98 | 72% | 100% |
| 4096² | naive | 256×256 | 441.8 | 0.31 | 8% | 12% |
| 4096² | tiled, `PATCH=1` | 256×256 | 319.0 | 0.43 | 10% | 16% |
| 4096² | **tiled, final** | 32×32 | 48.72 | 2.82 | 68% | **102%** |
| 4096² | cuBLAS | — | 49.53 | 2.77 | 67% | 100% |

Every kernel uses 16×16-thread blocks. "Tiled, final" is what a plain `make` builds
(`TILE_DIM=16`, `PATCH=8`). One of its blocks covers 128×128 elements of C instead of 16×16,
so its grid is 8 times smaller in each direction. cuBLAS does not publish its launch sizes.

### Why the naive kernel is slow

![Naive kernel at 0.31 TFLOPS against cuBLAS at 2.77, with the L1 memory pipeline 99.6% full](docs/images/naive-vs-cublas.png)

Every multiply-add needs two global memory reads, so one 2048² multiply sends 537 million read
requests. 92% of them hit the L1 cache, but each one still has to go through the L1 memory
pipeline, which is 99.6% full. Shared memory gets no requests at all:

![ncu memory chart of the naive kernel: 537 M global requests, 0 shared memory requests](reports/naive-32x16-memory-chart.png)

| What | Value | ncu metric |
|---|---|---|
| L1 memory pipeline in use | 99.60% | `l1tex__throughput.avg.pct_of_peak_sustained_active` |
| ↳ the part that is full: requests coming in | 99.58% | `l1tex__lsuin_requests.avg.pct_of_peak_sustained_elapsed` |
| Global read requests | 537,001,984 | `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` |
| L1 hit rate | 92.44% | `l1tex__t_sector_hit_rate.pct` |
| L2 in use | 13.47% | `lts__throughput.avg.pct_of_peak_sustained_elapsed` |
| GPU memory (DRAM) in use | 13.93% | `gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed` |
| Shared memory reads | 0 | `l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` |

So the limit is the number of requests, not the amount of data: L2 and DRAM are mostly idle.

The profile is from a 2048² run with 32×16 blocks. Details are in
[`reports/naive-bottleneck.md`](reports/naive-bottleneck.md). The
report file itself is not in the repo; create it with the command in those notes, then list these
values with:

```sh
ncu --import reports/data/naive-32x16.ncu-rep --print-details all --print-metric-name name
```

### What made it faster

![TFLOPS at 4096² after each step, from 0.31 to 2.82, with cuBLAS at 2.77](docs/images/tiled-steps.png)

Each row adds one change to the row above. Speeds are % of cuBLAS, timed with CUDA events.
Bank conflicts are the ncu metric `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum` for one
1024² launch.

| Step | 512² | 1024² | 2048² | 4096² | Bank conflicts |
|---|---|---|---|---|---|
| Tiles in shared memory (`PATCH=1`) | 17% | 13% | 12% | 16% | not measured |
| 1. Each thread computes 8×8 of C, `k` loop unrolled | 65% | 70% | 71% | 79% | 6,291,456 |
| 2. New layout for the B tile | 70% | 78% | 80% | 88% | 1,048,576 |
| 3. New layout for the A tile, with padding | 72% | 82% | 84% | 92% | 1,572,864 |
| 4. Write the tiles 4 floats at a time | 77% | 88% | 91% | 98% | **0** |
| 5. Prefetch the next tile | **88%** | **93%** | **96%** | **102%** | 0 |

**1. More math per read.** With `PATCH=1`, every multiply-add needs two shared memory reads,
and that is what limits it. With `PATCH=8`, 16 reads feed 64 multiply-adds.

**2–4. No bank conflicts.** Shared memory has 32 banks, each one float wide, so a float's bank is
`index % 32`. When two threads of a warp want different floats from the same bank, one has to
wait. In the B tile, threads used to sit 8 floats apart, so `tx = 0` and `tx = 4` collided:

```
before:  tx * 8 + p      tx = 0, 1, 2, 3, 4  ->  banks 0, 8, 16, 24, 0    conflict
after:   bslot(tx, p)    tx = 0, 1, 2, 3, 4  ->  banks 0, 4,  8, 12, 16
```

![Reading the B tile: 4 trips with half the banks idle before, 2 full trips after](docs/images/memory-banks.png)

- `bslot()` splits each thread's 8 values into two groups of 4 and puts all the threads' first
  groups side by side. Each thread reads 4 neighbouring floats at once, which fills the gaps.
- The A tile is stored as `[k][row]` so that it can use `bslot()` too. Its rows would then be 128
  floats apart, a multiple of 32, so threads writing different rows would collide. `PAD = 4`
  makes them 132 apart.
- After step 3 only the writes still conflicted, because each one stored a single float and left
  the gaps empty. That is also why the count rises in step 3 while the kernel gets faster. Writing
  a `float4` fills the gaps, and is why `PATCH` must now be a multiple of 4.

**5. Less waiting on global memory.** A GPU load does not stop the thread; only using the value
does. The kernel therefore loads the next tile into registers just before multiplying the current
one, so the data travels while the math runs. This helps most at 512², where there is only one
block per SM and no other block to switch to while it waits.

The final kernel uses 125 registers per thread. Above 128, only one block would fit on each SM
instead of two.

To count the bank conflicts:

```sh
ncu --kernel-name sgemmTiledKernel --launch-skip 1 --launch-count 1 \
  --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum \
  ./bin/sgemm_probe --only tiled --sizes 1024
```

### How it was measured

Each kernel was timed against cuBLAS with the two launched alternately, so both see the same GPU
clock and temperature. Times are medians of 150 launches each at 512² and 1024², 40 at 2048² and
16 at 4096². A second run gave the same percentages to within about 2 points at 512² and 1 point
at the other sizes. The cuBLAS rows come from the run against the final kernel. The timing program
is not in the repo.

`make run-probe` is handy for a quick look, but it times all the cuBLAS launches before the tiled
ones. At 4096² that made the tiled kernel look about 7 points better than it is.

**Read "% of cuBLAS" first; it is the steadier column.** The GPU clock is not locked, so absolute
times can move much more.

"% of peak" is against the 4.12 TFLOPS measured in P00 (4.33 theoretical at 1.057 GHz, see
[`docs/hardware-spec-sheet.md`](../../docs/hardware-spec-sheet.md)). The GPU can run well
above 1.057 GHz, so this column is only a rough guide.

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
| `docs/images/` | charts used in this README |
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
make clean && make PATCH=4            # other patch size: a multiple of 4 (clean needed)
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
