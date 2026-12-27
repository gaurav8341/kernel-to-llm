## My own notes

- [ ] Make sense of all the metrics.
- [ ] Verify the findings on my own.
- [ ] Write the findings on my own.

---

### How I collected this

Run from `projects/p01-sgemm`, on an RTX 3050 Laptop GPU, N = 2048, block 32x16.

**1. Build**

```sh
make all
```

**2. Create the ncu report**

```sh
ncu --set full -o reports/data/naive-32x16 \
  --kernel-name regex:sgemmNaiveKernel --launch-count 1 \
  ./bin/sgemm_probe --sizes 2048 --blocks 32x16 --only naive --no-verify --reps 1
```

- `--set full`: collect all the main sections
- `-o`: save to `reports/data/naive-32x16.ncu-rep`
- `--kernel-name`, `--launch-count 1`: profile only the naive kernel, one launch

**3. Open it**

```sh
ncu-ui reports/data/naive-32x16.ncu-rep
```

The values below are in the **Details** tab ([full screenshot](naive-32x16-ncu-details.png)). The diagram is **Memory Workload Analysis → Memory Chart**.

---

### `l1tex__throughput.avg.pct_of_peak_sustained_elapsed`: **99.58**

This means the memory access throughput percentage is **99%**. It means **memory is the bottleneck**.

---

### `smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio`: **26**

- This is a streaming multiprocessor subpartition (`smsp`) metric. The value of `average_data_bytes_per_sector` is usually capped at **32**.
- `_mem_global_op_ld`: filtered to load operations targeting global memory, so we are using **26/32 bytes** from global memory.

> This means that out of every 32 bytes read from the L1 cache, a request uses only about 26 on average. The other 6 are not used by that request, but later loop steps can still use them.

- The gap comes from `A`: all 32 threads need the same 4-byte value, but a full 32-byte sector is read.
- `B` has no gap: 32 threads read 32 neighbouring values, so all 128 bytes (4 sectors) are used.
- Average: (4 + 128) / 5 sectors = **26.4 bytes per sector**

---

### `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`: **537,001,984**

- Each loop step does 2 global loads: one from `A`, one from `B`.
- 32 threads (one warp) make 1 request together.
- `2N³/32 + N²/32` = 536,870,912 + 131,072 = **537,001,984** (N = 2048)
- The `N²/32` part is the single read of `C` at the end.

---

The image below also shows that all **537 M requests** are to global memory. Each request checks the L1TEX cache first, then the L2 cache, and then device memory (VRAM), and it stops at the first place that has the data:

- **L1TEX:** 92.44% hit rate, so most of them stop here.
- **L2:** gets only the L1 misses (about 7.6%), and 31.61% of those hit.
- **Device memory (VRAM):** serves what L2 does not have.

**Not a single request goes to shared memory.**

![ncu memory chart, naive 32x16, N=2048](naive-32x16-memory-chart.png)
