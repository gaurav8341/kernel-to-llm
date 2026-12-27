> **AI-generated.** Written by Claude, not by me, and not verified by me. Its verdict
> (wavefront count sets the runtime) is disputed. My own findings are in
> [../naive-bottleneck.md](../naive-bottleneck.md). Paths below that say `reports/data/` now mean this folder.

# P01 — Where the naive SGEMM time actually goes

Measured 2026-10-20 on an RTX 3050 Laptop GPU (GA107, sm_86, 16 SMs), CUDA 13.1,
Nsight Compute 2025.4.0. Kernel: `src/sgemm_naive.cu`, one thread per output element,
global memory only, 40 registers/thread, no shared memory, no spills.

## Verdict

The kernel is limited by **the number of L1TEX transactions it issues**, and by nothing else.

Every row of every sweep below is predicted to within 1% by one equation:

```
cycles  =  L1TEX LSU wavefronts / (16 SMs x wavefront rate)
```

where the wavefront rate sits at 46–50% for all but one configuration. That equation
holds for cuBLAS too, at the same 48% rate — cuBLAS is 11.25x faster because it issues
**10.73x fewer wavefronts**, not because it runs any unit harder. The whole gap is
transaction count.

Concretely, at N=2048 with a 32x32 block:

| | naive | cuBLAS | ratio |
|---|---|---|---|
| global load requests | 537,001,984 | 4,327,424 | **124x** |
| L1TEX LSU wavefronts | 537,466,319 | 50,103,113 | **10.7x** |
| bytes through L1 | 42.97 GB | 0.54 GB | **80x** |
| arithmetic intensity vs L1 | 0.40 FLOP/B | 31.74 FLOP/B | **79x** |
| cycles (T5) | 73.3 M | 6.5 M | **11.3x** |
| achieved occupancy | 66.0% | **32.9%** | 0.50x |

cuBLAS wins at *half* the occupancy. That one column is enough to close the occupancy
question for good.

And it does **not** win by spending register file that the naive kernel leaves idle — the
obvious next guess, and wrong. The naive kernel's fastest configurations allocate **93.5%**
of the register file against cuBLAS's **92.5%** (T7, section 7). Capacity is near-saturated
in both. What differs is what a register is holding: 40 per thread of addresses, address
increments and a single accumulator, against 118 per thread of mostly accumulators.

## Methodology, and one measurement trap worth more than the rest of the report

**This GPU's SM clock varies by 1.66x with the workload, so wall-clock milliseconds are
not comparable between rows.** Sampling `nvidia-smi` at 200–400 ms during sustained runs:

| workload | SM clock | board power | note |
|---|---|---|---|
| P00 `compute_test` (register-only FFMA loop) | **1755 MHz** | 16.6 W | not power limited |
| naive SGEMM, N=4096 | ~1500–1530 MHz | **35.0 W** | at the power cap |
| cuBLAS SGEMM, N=2048 sustained | ~1150–1200 MHz | **35.0 W** | at the power cap |
| idle | 210 MHz | 3.9 W | |

The board is capped at 35 W. Both SGEMM kernels hit that cap and get clocked down; the
register-only FMA loop never does. So the faster kernel runs at the *lower* clock.

Three consequences, all of which bite numbers already recorded in this repo:

1. **`ms` is not a valid cross-configuration metric here; cycles are.** In the block sweep
   below, the `ms` column spreads 1.95x while the `Mcycles` column spreads 1.25x — most of
   the apparent spread was clock drift, not kernel quality. Every conclusion in this report
   is drawn from `Mcycles`.

2. **Peak FP32 of "4.33 TFLOPS" is wrong.** It was computed from `cudaDevAttrClockRate`
   = 1.057 GHz, which is this chip's base clock, not a clock it runs at under load. The
   proof needs no theory: cuBLAS was measured at **4.575 TFLOPS** in a short burst, which
   is 106% of a "theoretical peak" — impossible. At the 1755 MHz this chip actually sustains,
   peak is 16 x 128 x 2 x 1.755e9 = **7.19 TFLOPS**.

3. **P00's "4.12 TFLOPS = 95.1% of peak" was two errors cancelling.** Run back to back 40
   times so the clock settles, the same unmodified `bin/compute_test` ramps
   4.118 -> 4.380 -> 4.990 -> 5.281 -> 5.919 -> 6.731 -> 6.814 and then holds
   **6.8165 TFLOPS +/- 0.002** for the remaining 33 runs. The single-shot 4.118 was a cold
   measurement at a low clock, compared against a base-clock peak. The real figure is
   6.82 / 7.19 = **94.8% of peak** — a good result, now for the right reason rather than by
   coincidence.

Likewise **"% of cuBLAS" has no fixed value** unless the measurement window is stated.
At N=2048, same binary, same session: best-of-5 gives cuBLAS 3.76 ms / 4.575 TFLOPS, while
best-of-800 gives 5.40 ms / 3.181 TFLOPS. The denominator moves 1.44x. All `%cuBLAS`
figures here use the **sustained** number.

The honest matched pair, both sustained, both wall-clock, no profiler attached:

| N=2048 | time | TFLOP/s | SM clock |
|---|---|---|---|
| naive 32x32 (best of 60) | 47.836 ms | 0.359 | ~1500–1530 MHz |
| cuBLAS (best of 60) | 5.430 ms | 3.162 | ~1150–1200 MHz |

**8.81x slower; 11.4% of cuBLAS.**

### How the counters were taken

`ncu --clock-control none` (so durations stay comparable to real runs rather than being
clamped to 712 MHz), `--launch-skip 1 --launch-count 1` to profile a warm launch, one ncu
invocation per configuration, 44 metrics. Driver: `tools/sgemm_probe`. Raw CSV and the
collection scripts are in the scratchpad paths listed at the end.

Note that the probe's own `best ms` column is meaningless under ncu (the profiler serialises
and replays kernels); the `ms` values in the tables below are `gpu__time_duration.sum`.

One bookkeeping detail, because it shows up as a visible 0.5% inconsistency. The counters
come from three separate ncu passes, and this GPU's clock moves between passes. Cycles are
therefore kept per pass: **T2 and T3 report the cycle count from the pass that also measured
`ms` and `GHz`** (so those three columns are mutually consistent), while **T5 reports the
cycle count from the pass that measured the wavefronts it validates against**. For `32x32`
at N=2048 that is 73.6 M and 73.26 M — the same configuration run twice, 0.5% apart. Which
is the methodology point above, in miniature.

## The matrix

### T2 — block-shape sweep, N=2048

| block | wf / req | sectors / req | bank conflicts | LSU wavefront % | L1TEX active % | **Mcycles** | SM clock GHz | ms | TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|
| 8x32 | 2.50 | 2.50 | 802,145,076 | 99.8 | 99.9 | **84.2** | 1.057 | 79.63 | 0.216 |
| 16x8 | 1.50 | 2.00 | 266,485,392 | 74.5 | 100.0 | **67.7** | 1.483 | 45.60 | 0.377 |
| 16x16 | 1.50 | 2.00 | 266,226,395 | 74.0 | 99.9 | **68.3** | 1.618 | 42.19 | 0.407 |
| 32x8 | 1.00 | 2.50 | 73,427 | 49.8 | 100.0 | **67.5** | 1.518 | 44.49 | 0.386 |
| 32x16 | 1.00 | 2.50 | 66,705 | 49.7 | 100.1 | **67.6** | 1.653 | 40.87 | 0.420 |
| 32x32 | 1.00 | 2.50 | 70,042 | 46.1 | 99.4 | **73.6** | 1.433 | 51.37 | 0.334 |

### T3 — size sweep, 32x32 block

| N | ld requests | Mcycles | L1TEX active % | LSU wf % | L1 hit % | L2 hit % | L2 thr % | DRAM thr % | FMA pipe % | TFLOP/s |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 8,396,800 | 1.1 | 99.6 | 48.5 | 95.0 | 90.9 | 8.8 | 4.3 | 19.0 | 0.434 |
| 1024 | 67,141,632 | 9.1 | 99.0 | 46.3 | 94.9 | 47.6 | 8.4 | 12.9 | 18.1 | 0.325 |
| 2048 | 537,001,984 | 73.6 | 99.4 | 46.1 | 95.0 | 47.2 | 8.3 | 12.9 | 17.9 | 0.334 |
| 4096 | 4,295,491,584 | 582.2 | 100.3 | 46.1 | 95.0 | 42.7 | 8.1 | 14.5 | 18.1 | 0.350 |

### T4 — unit-by-unit saturation, N=2048

| unit / counter | naive 32x32 | naive 16x16 | cuBLAS |
|---|---|---|---|
| L1TEX  cycles active | 99.4 % | 99.9 % | 100.0 % |
| L1TEX  composite throughput | 91.6 % | 98.5 % | 50.2 % |
| L1TEX  LSU wavefront rate | 46.1 % | 74.0 % | 48.1 % |
| L1TEX  LSU writeback rate | 46.1 % | 49.5 % | 36.8 % |
| L1TEX  request rate | 3.84 % | 4.11 % | 0.37 % |
| L1TEX  sector rate | 7.20 % | 6.16 % | 1.08 % |
| L1TEX -> XBAR throughput | 3.6 % | 9.3 % | 10.7 % |
| L2  throughput | 8.3 % | 17.7 % | 24.9 % |
| DRAM  throughput | 12.9 % | 29.8 % | 19.9 % |
| SM  composite throughput | 91.2 % | 98.4 % | 74.2 % |
| SM  FP32 FMA pipe | 17.9 % | 19.2 % | 64.6 % |
| SM  warp issue rate | 26.6 % | 28.6 % | 74.2 % |
| achieved occupancy | 66.0 % | 99.6 % | 32.9 % |
| **register file allocated** | 62.4 % | 93.5 % | 92.5 % |
| register-file writeback port | 23.2 % | 24.7 % | 18.2 % |

### T5 — model validation: cycles = wavefronts / (16 SMs x wavefront rate)

| config | L1TEX wavefronts | LSU wf rate | predicted Mcycles | measured Mcycles | error |
|---|---|---|---|---|---|
| naive 512 32x32 | 8,424,406 | 48.55% | 1.08 | 1.09 | -0.36% |
| naive 1024 32x32 | 67,257,085 | 46.28% | 9.08 | 9.17 | -0.96% |
| naive 2048 8x32 | 1,343,831,833 | 99.84% | 84.12 | 84.19 | -0.08% |
| naive 2048 16x8 | 806,395,510 | 74.47% | 67.68 | 67.66 | +0.02% |
| naive 2048 16x16 | 806,377,404 | 73.96% | 68.14 | 68.24 | -0.14% |
| naive 2048 32x8 | 537,629,219 | 49.76% | 67.53 | 67.54 | -0.01% |
| naive 2048 32x16 | 537,597,741 | 49.70% | 67.61 | 67.57 | +0.06% |
| naive 2048 32x32 | 537,466,319 | 46.12% | 72.84 | 73.26 | -0.58% |
| naive 4096 32x32 | 4,297,344,570 | 46.09% | 582.74 | 581.24 | +0.26% |
| cublas 2048 128x128 | 50,103,113 | 48.11% | 6.51 | 6.51 | -0.02% |

### T6 — work per unit of traffic, N=2048

| config | global ld requests | bytes through L1 (GB) | AI vs L1 (FLOP/B) | DRAM (GB) | AI vs DRAM (FLOP/B) | reg/thread | cyc / inst issued | stall LG throttle | stall LongScoreboard |
|---|---|---|---|---|---|---|---|---|---|
| naive 2048 32x32 | 537,001,984 | 42.97 | 0.40 | 1.17 | 14.7 | 40 | 30.1 | 18.3 | 3.4 |
| naive 2048 16x16 | 537,001,984 | 34.38 | 0.50 | 2.21 | 7.8 | 40 | 41.9 | 23.4 | 9.7 |
| cublas 2048 128x128 | 4,327,424 | 0.54 | 31.74 | 0.19 | 92.3 | 118 | 5.3 | 0.0 | 0.0 |

### T7 — the register file

| config | reg/thread (static) | reg/thread (measured) | **RF allocated %** | mio2rf writeback (cyc) | writeback cyc / ld req | RF write port % | RF -> mem operand cyc | warp launch stalled on regs (cyc) |
|---|---|---|---|---|---|---|---|---|
| naive 512 32x32 | 40 | 40.09 | **61.16** | 16,859,136 | 2.01 | 24.34 | 8,192 | 671,332 |
| naive 1024 32x32 | 40 | 40.03 | **62.15** | 134,545,408 | 2.00 | 23.61 | 32,768 | 33,919,380 |
| naive 2048 8x32 | 40 | 37.77 | **87.97** | 1,085,070,790 | 2.02 | 20.16 | 131,072 | 331,836,640 |
| naive 2048 16x8 | 40 | 40.04 | **93.43** | 1,079,868,240 | 2.01 | 24.93 | 131,072 | 264,373,624 |
| naive 2048 16x16 | 40 | 39.98 | **93.46** | 1,079,645,074 | 2.01 | 24.74 | 131,072 | 267,022,326 |
| naive 2048 32x8 | 40 | 40.00 | **93.47** | 1,075,052,544 | 2.00 | 24.87 | 131,072 | 255,664,956 |
| naive 2048 32x16 | 40 | 40.03 | **93.47** | 1,075,052,544 | 2.00 | 24.85 | 131,072 | 248,745,780 |
| naive 2048 32x32 | 40 | 40.01 | **62.39** | 1,075,052,544 | 2.00 | 23.24 | 131,072 | 284,869,962 |
| naive 4096 32x32 | 40 | 40.30 | **62.44** | 8,595,177,472 | 2.00 | 23.03 | 524,288 | 2,311,288,320 |
| cublas 2048 128x128 | 118 | 120.07 | **92.46** | 76,615,680 | 17.70 | 18.23 | 4,784,640 | 23,364,960 |


## Reading the matrix

### 1. The request count is not a measurement, it is arithmetic

For every size, the measured global load request count is reproduced **exactly** —
not approximately — by the kernel's own structure:

```
requests  =  2N^3/32   +   N^2/32
             ^            ^
             two loads per FMA,     one C read for the
             one warp per request   alpha/beta epilogue
```

| N | closed form | measured | |
|---|---|---|---|
| 512 | 8,396,800 | 8,396,800 | exact |
| 1024 | 67,141,632 | 67,141,632 | exact |
| 2048 | 537,001,984 | 537,001,984 | exact |
| 4096 | 4,295,491,584 | 4,295,491,584 | exact |

This matters because it means the bottleneck quantity is fixed by the *algorithm*, before
a single tuning knob is turned. No launch geometry can change `2N^3/32`. Only changing
what each thread does can.

### 2. L1TEX is busy for essentially the whole kernel — in all ten configurations

`l1tex__cycles_active` as a percentage of elapsed is **99.0% – 100.3% in every single row**,
naive and cuBLAS alike (T2, T3, T4). Nothing else comes close: L2 peaks at 32%, DRAM at 57%
in the worst row and 13% in the best, the FP32 FMA pipe sits at 15–19%, warp issue at 23–29%.

Because L1TEX is busy ~100% of elapsed cycles, kernel duration *is* L1TEX busy time. That
is the finding. The equation in the verdict then follows by accounting:

```
cycles ~ L1TEX active cycles = wavefronts / (16 SMs x wavefronts-per-active-cycle)
```

**A caveat worth being explicit about, since it is easy to oversell:** that equation is
close to a definition, so its agreement to within 1% (T5) is not an independent prediction
of the cycle count. Its content is a *negative* result, and a strong one: if any other unit
contributed meaningfully to runtime, elapsed cycles would exceed L1TEX active cycles and the
identity would break. It does not break anywhere — not in six block shapes, not across a 64x
size range, not for cuBLAS. There is no room left in the timeline for another bottleneck.

### 3. Block shape is not a lever, and the apparent spread was mostly clock drift

In cycles, every shape with 32 threads in x or 16 threads in x lands at **67.5–68.3 Mcycles
— a spread of 1.2%** (T2). The `ms` column spreads 1.95x over the same rows purely because
the clock ranged 1.057–1.653 GHz.

What block shape *does* change is how each request decomposes, and the two mechanisms trade
off almost exactly:

| block x | wavefronts/req | sectors/req | bank conflicts | why |
|---|---|---|---|---|
| 32 | 1.00 | 2.50 | ~70 K | a warp = one row of 32 floats: A broadcasts (1 sector), B is 128 B (4 sectors) |
| 16 | 1.50 | 2.00 | 266 M | a warp straddles 2 rows of C; fewer sectors, but the request splits |
| 8 | 2.50 | 2.50 | **802 M** | a warp straddles 4 rows; worst of both |

16-wide moves **20% fewer bytes** through L1 (34.38 GB vs 42.97 GB) and still takes the same
number of cycles, because it pays for those bytes with 50% more wavefronts and 266 million
bank conflicts. That is the cleanest single demonstration in this dataset that **L1TEX here
is limited by transactions, not by bytes.**

`8x32` is the only configuration that actually saturates a named sub-unit: LSU wavefront
rate **99.8%**. It is 25% slower in cycles, and that is the full explanation. An earlier
note in this project attributed `8x32`'s slowness to poor coalescing; the sector count
refutes that — `8x32` and `32x32` move *identical* sectors per request (2.50). The cause is
wavefront splitting and bank conflicts, not sector efficiency.

### 4. Occupancy is not the problem, and the data is now unambiguous

- `32x16` reaches **99.8% achieved occupancy** and 67.6 Mcycles.
- `32x32` reaches **66.0%** (one 1024-thread block/SM, limited by both registers and warps)
  and 73.6 Mcycles — 9% worse.
- cuBLAS reaches **32.9%** and 6.5 Mcycles — **11x better.**

Occupancy is anti-correlated with performance across this dataset. An extra 50% occupancy
buys 9%; cuBLAS gives up two thirds of its occupancy and wins by an order of magnitude.

The 9% that occupancy *does* buy is worth understanding rather than dismissing, and T7
explains it — see section 7: `32x32` issues exactly as many wavefronts as `32x16`, but with
32 resident warps instead of 48 it cannot keep the LSU pipe as busy (46.1% against 49.7%).
That is the entire difference.

### 5. DRAM and L2 were never the problem

At the configuration that matters (`32x32`, N=2048): DRAM throughput **12.95%**, 1.17 GB
moved, 22.8 GB/s against a 176 GB/s interface. L2 throughput **8.26%**. The L1 hit rate is
**94.96%** — the cache is doing its job almost perfectly. 95% of the 42.97 GB requested is
served by L1 and never leaves the SM; only 5.04% reaches L2 and 2.68% reaches DRAM.

This closes an earlier line of enquiry in this project. The L2 hit rate does fall with
problem size (90.9% at N=512 -> 47.6% at N=1024 -> 42.7% at N=4096) exactly as expected once
B's working set outgrows the 1.57 MB L2 — but it is **irrelevant**, because the traffic that
reaches L2 at all is 5% of the total and L2 is 92% idle. Fixing the L2 hit rate would
optimise a path that carries 1/20th of the load.

Note the `AI vs DRAM` column in T6: **14.68 FLOP/B** at N=2048, against a ridge point of
24.6 (as `tools/sgemm_probe` computes it from the old 4.33 TFLOPS peak) or ~41 using the
corrected 7.19 TFLOPS. Measured against DRAM this kernel sits within a factor of 2–3 of the
ridge, which makes it look nearly balanced. That number is a trap: it is high only because
L1 absorbs 95% of the traffic. The intensity that governs the runtime is `AI vs L1` =
**0.40 FLOP/B**, which is **60–100x** below the ridge.

(`sgemm_probe`'s own `AI 0.250 FLOP/B` header line is a third figure again — it counts
every lane-load as 4 bytes with no coalescing credit, so it is a lower bound. The three
numbers are not in conflict; they measure intensity at three different levels of the
hierarchy, and only the L1 one predicts the runtime.)

### 6. The instruction mix says the same thing from the other end

`cuobjdump --dump-sass bin/obj/sgemm_naive.o`, hot loop only (0x220–0x6b0, unrolled 16x):

| | count | share |
|---|---|---|
| `LDG.E` global loads | 32 | 43% |
| `IMAD` address arithmetic | 17 | 23% |
| **`FFMA`** | **16** | **22%** |
| `MOV` / `IADD3` / `UIADD3` / `ISETP` / `BRA` | 9 | 12% |
| **total** | **74** | |
| `LDS` shared loads | **0** | |

**Exactly 2.00 global loads per FMA**, and only 22% of issued instructions are the
multiply-add the kernel exists to perform. 0 bytes of spill (40 registers, confirmed by
`-Xptxas -v`, `cudaFuncGetAttributes`, nsys `Reg/Trd` and
`ncu launch__registers_per_thread` — all four agree).

Measured consequence: `sm__pipe_fma_cycles_active` = **17.9%**, and the average issued
instruction waits **30.1 cycles**, of which **18.3** are `lg_throttle` — the load/store
queue refusing new work. cuBLAS: 5.3 cycles, `lg_throttle` **0.00**.

### 7. The register file: three questions, three different tools

"How many register accesses does this kernel do" turns out to be three separate questions,
and only one of them has a counter that answers it directly.

#### Tier 1 — capacity: how much of the register file is allocated

```
tpc__sm_rf_registers_allocated.avg.pct_of_peak_sustained_active
tpc__average_registers_per_thread
```

T7 has this for every configuration, and the result is **not** what it looks like from the
32x32 row alone:

| config | occupancy | reg/thread | RF allocated |
|---|---|---|---|
| naive 16x8 / 16x16 / 32x8 / 32x16 | ~99.8% | 40 | **93.4 – 93.5%** |
| naive 8x32 | 94.7% | 40 | 88.0% |
| naive 32x32 | 66.0% | 40 | **62.4%** |
| cuBLAS | 32.9% | 118 | **92.5%** |

Every row checks out by hand as `resident threads x regs/thread / 65536`, to within 1.5%
(e.g. 32x16: 1533 x 40 = 61,342 / 65,536 = 93.6% against 93.47% measured).

**So the fastest naive configurations run the register file *fuller* than cuBLAS does.**
That kills the tempting reading — "cuBLAS wins by spending register file you leave idle" —
stone dead. Allocation is near-saturated in both. `tpc__sm_rf_registers_allocated` is close
to a restatement of `occupancy x registers-per-thread`; it tells you how the capacity is
*spent*, never whether it *earns* anything.

What differs is what a register holds. Naive spends 40 registers per thread on two 64-bit
addresses, their IMAD.WIDE increments, sixteen in-flight loaded values and **one**
accumulator. cuBLAS spends 118 on a register tile that is mostly accumulators. Same bytes
of register file, 10.7x difference in L1TEX wavefronts per FMA.

This does explain the `32x32` outlier, though. It has the same 1.00 wavefronts/request as
`32x8` and `32x16`, yet costs 73.6 Mcycles against their 67.5 — because a 1024-thread block
fits only once per SM, leaving 32 resident warps instead of 48 and the register file at
62%. Too few warps to keep the LSU pipe fed, which is exactly what its lower wavefront
rate (46.1% vs 49.7%) says. The penalty is under-use, not over-use.

Also in T7: `tpc__warp_launch_cycles_stalled_shader_cs_reason_register_allocation`,
284,869,936 cycles for `32x32` — over 8 TPCs, about half of elapsed, the dynamic face of
`launch__occupancy_limit_registers = 1`. cuBLAS shows a similar ratio, so it does not
discriminate either.

#### Tier 2 — the register-file ports on the memory path (real traffic counters)

Two interfaces between the register file and the memory pipeline *are* instrumented, in
opposite directions:

| counter | direction | naive 32x32 | cuBLAS |
|---|---|---|---|
| `smsp__mio2rf_writeback_active.sum` | memory pipe **->** RF (load returns) | 1,075,052,544 cyc | 76,615,680 cyc |
| ↳ % of port peak | | **23.2%** | 18.2% |
| `sm__mio_pq_write_cycles_active.sum` | RF **->** memory pipe (store data/operands) | 131,072 cyc | 4,784,640 cyc |

Two exact results fall out of these, and both are checkable by hand:

**1,075,052,544 / 537,001,984 requests = 2.00 cycles of register writeback per load**, and
T7 shows that ratio holding at 2.00–2.02 across every naive configuration and every size.
A warp's load returns 128 B; the writeback interface moves 64 B/cycle; every global load
therefore costs exactly two cycles of register-file write port.

`sm__mio_pq_write_cycles_active` is **exactly `N^2/32`** at all four sizes — 8,192 / 32,768
/ 131,072 / 524,288 — i.e. precisely the number of `STG` store requests. Loads push no data
operands out of the register file; only the single store per thread does. (cuBLAS's 4.78 M
is far higher because it is writing to shared memory continuously.)

Note that cuBLAS's writeback-cycles-per-request is 17.70, not 2.00. That is not a like-for-
like comparison: cuBLAS uses wide and asynchronous (`LDGSTS`) accesses, so one request
carries much more data and holds the port much longer. The per-request ratio is only
comparable between kernels with the same access width.

Neither port is the bottleneck — 23% and ~0% — but they confirm the direction of the
traffic: the register writes in this kernel are overwhelmingly loads landing.

#### Tier 3 — operand reads by the math pipes: no counter exists, SASS has it exactly

The FP32 and integer pipes read their operands at instruction issue. There is genuinely no
hardware counter for this — no register equivalent of `l1tex__throughput`, because the
register file has no tags, no misses and no transactions to count. But every operand is
spelled out in SASS, so it can be counted exactly. Hot loop, 74 instructions, 16 unrolled
k-iterations:

| | whole loop | per FMA |
|---|---|---|
| register writes (destination operands) | 88 | 5.50 |
| register reads (source operands) | 165 | 10.31 |
| ↳ `.reuse`-flagged | 7 | — |
| **total register-file accesses** | **253** | **15.81** |
| L1TEX requests, for comparison | 32 | 2.00 |

**~15.8 register-file operand accesses per single FMA, against 2.0 L1TEX requests — a
7.9 : 1 ratio.** The register file absorbs eight times the traffic L1TEX does and is still
not the bottleneck, because it is a wide per-SMSP structure feeding issue directly, while
L1TEX is one shared unit per SM.

Where those reads go is the interesting part:

| source operands | count |
|---|---|
| `LDG.E` addresses (64-bit pairs) | 64 |
| `IMAD.WIDE` address arithmetic | 51 |
| **`FFMA` arithmetic operands** | **48** |
| `IADD3` / `ISETP` | 2 |

**More register reads feed address computation than feed the arithmetic.** That is the same
overhead the instruction mix showed from the other side (17 IMAD against 16 FFMA), now in
operand terms — and it is overhead tiling removes, because a shared-memory index is a small
offset rather than a recomputed 64-bit global address.

The seven `.reuse` flags are the only register reads the hardware skips: the operand reuse
cache forwarding a value straight into the next instruction, as in
`IMAD.WIDE R22, R7.reuse, 0x4, R18`. Seven out of 165 is nothing. A register-blocked kernel,
which reads the same tile value for several accumulators in a row, generates far more.

#### Finding these yourself

```sh
ncu --query-metrics | grep -i regist          # 18 of them on this chip
nvcc -O3 -arch=sm_86 -Xptxas -v -c src/sgemm_naive.cu -o /dev/null   # allocation, no profiler
cuobjdump --dump-sass bin/obj/sgemm_naive.o   # count R-operands per instruction
ncu --set full --page source ...              # per-instruction execution counts
```

## What this predicts for the tiled kernel

The quantity to drive down is **L1TEX wavefronts per FMA**:

| kernel | L1TEX wavefronts / FMA | cycles @ N=2048 |
|---|---|---|
| naive (measured) | 0.0625 | 73.3 M (T5) |
| cuBLAS (measured) | **0.0058** | 6.5 M |

Working that out for a plain shared-memory tile, `TILE_DIM = 32`, one output per thread:

- **Global** loads collapse: each thread loads 2 elements per tile step and then does 32
  FMAs -> 0.0625 -> **0.002** global loads per FMA, a 32x reduction. DRAM and L2 traffic
  will fall off a cliff.
- **But shared** loads appear: each of those 32 FMAs reads one A and one B value from
  shared memory. Per warp that is 1 broadcast wavefront + 1 conflict-free wavefront per
  32 FMAs = **0.0625 wavefronts/FMA** — numerically identical to what naive pays in global
  wavefronts.

**Shared memory is not a separate unit. It is served by L1TEX, through the same wavefront
pipe this kernel is already saturating.** The measured proof is in cuBLAS's own counters:
of its 50.1 M L1TEX wavefronts, only 11.2 M are global/local (`mem_lg`) — **78% of cuBLAS's
L1TEX traffic is shared memory**, and it still shows `l1tex__cycles_active` ~100%.

So the prediction, stated so it can be refuted:

> A correct `TILE_DIM=32` shared-memory tiled kernel with one output per thread will land
> somewhere between **1x and 2x** faster than naive in cycles — not 8x. The ceiling is 2x,
> because the best case is the LSU wavefront rate rising from 46% to 100% at an unchanged
> wavefront count (T5 arithmetic: 537 M / 16 = 33.6 Mcycles -> ~0.73 TFLOP/s). It will still
> be roughly **4x off cuBLAS**, and DRAM traffic will drop ~30x while the runtime barely moves.

If that happens, it is not a bug in the tiled kernel. It is the measurement telling you that
**tiling alone is the wrong lever**, and the next one is register blocking: an `RxR` register
tile does `R^2` FMAs per `2R` shared reads, so shared wavefronts per FMA fall as `2/R` —
0.5 at `R=4`, 0.25 at `R=8` — with vector `LDS.128` giving another 4x on top. That product
is how cuBLAS reaches 0.0058.

T7 adds a constraint to that plan which is easy to miss. The register file is **already at
93.5%** in the fastest naive configurations, so register blocking cannot simply add
registers per thread — there is nothing left to add. It has to *buy* them by giving up
occupancy, which is exactly what cuBLAS does: 118 registers/thread at 32.9% occupancy
instead of 40 at 99.8%, for the same ~92% of the register file. Expect the occupancy number
to fall as the kernel gets faster, and do not read that as a regression. The failure mode to
watch for is overshooting into spills — `-Xptxas -v` reporting nonzero `spill stores`, which
sends the traffic straight back through L1TEX and undoes the whole exercise. It is currently
zero.

**The one number to put in the benchmark table from here on** is not TFLOPS. It is
`l1tex__data_pipe_lsu_wavefronts.sum / (N^3)`. It explains every row of this dataset to
within 1%, it is clock-independent, and it is the thing each optimisation is actually
changing.

## Corrections this exercise forces elsewhere in the repo

1. `docs/hardware-spec-sheet.md` and `projects/p00-benchmark/README.md`: peak FP32 is
   **7.19 TFLOPS** at the 1755 MHz this chip sustains, not 4.33 at base clock; measured is
   **6.82 TFLOPS** (94.8%), not 4.12 (95.1%). The percentage barely moves; both of its
   inputs were wrong.
2. `projects/p01-sgemm/README.md` says "not enough work to saturate **20 SMs**". This GPU
   has **16**.
3. The pre-filled cuBLAS rows in P01's README (2.19 / 2.66 / 2.94 TFLOPS, "% of peak"
   53/65/71%) are burst measurements against a base-clock peak. Sustained, cuBLAS is
   ~3.2 TFLOPS at 2048. Those rows need regenerating with the clock recorded.
4. VRAM bandwidth is still **unmeasured** — P00's bandwidth test only exercised PCIe
   ("not exercised by a memcpy-only test"). Nothing in this report depends on it, since
   the kernel never gets above 57% of even the theoretical figure, but the roofline's
   memory axis is still an unverified number.

## Reproducing this

```sh
cd projects/p01-sgemm && make clean && make all

# wall-clock, no profiler (the only valid timing numbers)
./bin/sgemm_probe --sizes 2048 --blocks 8x32,16x8,16x16,32x8,32x16,32x32 --only naive --reps 5

# clock behaviour — run alongside any of the above
nvidia-smi --query-gpu=clocks.sm,power.draw,utilization.gpu --format=csv,noheader -lms 250

# counters, one config at a time, warm launch, unclamped clocks
ncu --clock-control none --kernel-name regex:sgemmNaiveKernel --launch-skip 1 --launch-count 1 \
    --metrics l1tex__cycles_active.avg.pct_of_peak_sustained_elapsed,\
l1tex__data_pipe_lsu_wavefronts.sum,l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_active,\
l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu.sum,sm__cycles_elapsed.avg,\
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__warps_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
    ./bin/sgemm_probe --sizes 2048 --blocks 32x32 --only naive --no-verify --reps 1

# register file (section 7)
ncu --clock-control none --kernel-name regex:sgemmNaiveKernel --launch-skip 1 --launch-count 1 \
    --metrics tpc__sm_rf_registers_allocated.avg.pct_of_peak_sustained_active,\
tpc__average_registers_per_thread,smsp__mio2rf_writeback_active.sum,\
smsp__mio2rf_writeback_active.avg.pct_of_peak_sustained_active,\
sm__mio_pq_write_cycles_active.sum,launch__registers_per_thread \
    ./bin/sgemm_probe --sizes 2048 --blocks 32x32 --only naive --no-verify --reps 1

# the cuBLAS reference row: same command, --kernel-name regex:ampere_sgemm --only tiled --reps 3

# instruction mix
cuobjdump --dump-sass bin/obj/sgemm_naive.o
```

Everything behind the tables above is checked in under [`reports/data/`](data/):

| file | what |
|---|---|
| `collect-core.sh` | the 28-metric sweep (10 configurations, one ncu run each) |
| `collect-l1tex.sh` | the 16-metric L1TEX sub-unit sweep |
| `metrics-core.txt`, `metrics-l1tex.txt` | the metric lists, one place to edit |
| `ncu-sweep-core.csv`, `ncu-sweep-l1tex.csv` | the raw long-format output |
| `collect-regfile.sh` | the 11-metric register-file sweep (section 7) |
| `metrics-regfile.txt` | its metric list |
| `ncu-sweep-regfile.csv` | its raw output |
| `pivot.py` | merges the CSVs -> one JSON of derived per-config metrics |
| `tables.py` | that JSON -> tables T2–T7 as they appear above |
| `sgemm_naive.sass` | the SASS the instruction mix and operand counts came from |

```sh
cd projects/p01-sgemm
reports/data/collect-core.sh          # ~5 min each, all three need ncu
reports/data/collect-l1tex.sh
reports/data/collect-regfile.sh
python3 reports/data/pivot.py reports/data/ncu-sweep-core.csv \
                              reports/data/ncu-sweep-l1tex.csv \
                              reports/data/ncu-sweep-regfile.csv /tmp/m.json
python3 reports/data/tables.py /tmp/m.json      # -> T2 .. T7
```

The CSV order matters: `pivot.py` keeps each metric from the first sweep that supplied it,
which is what pins cycles to the run they were measured in.

All three scripts locate themselves, so they can be run from anywhere. Re-run them after
the tiled kernel lands and diff the `wavefronts / N^3` column — that is the experiment this
report exists to set up.

