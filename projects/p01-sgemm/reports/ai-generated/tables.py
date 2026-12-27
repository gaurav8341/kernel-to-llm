#!/usr/bin/env python3
"""Render the markdown tables T2-T7 of reports/naive-bottleneck.md from pivot.py's JSON.

  python3 pivot.py  ncu-sweep-*.csv  m.json
  python3 tables.py m.json > tables.md

Mcycles in T2/T3 comes from the core sweep, paired with the ms and GHz measured in that
same ncu run. T5 uses Mcyc_wf, the cycle count from the l1tex sweep, so that the cycles
it validates sit in the same run as the wavefront counts. The two differ by ~0.5% on
32x32 -- two executions of one configuration at slightly different clocks, which is the
report's methodology point in miniature.
"""
import json, sys

R = json.load(open(sys.argv[1]))
g = lambda v, n, b: R[f"{v}|{n}|{b}"]
A = [g('naive', 2048, b) for b in ('8x32', '16x8', '16x16', '32x8', '32x16', '32x32')]
B = [g('naive', n, '32x32') for n in (512, 1024, 2048, 4096)]
C = g('cublas', 2048, '128x128')
n32, n16 = g('naive', 2048, '32x32'), g('naive', 2048, '16x16')
ALL = sorted(R.values(), key=lambda r: (r['variant'] != 'naive', r['N'],
                                        int(r['block'].split('x')[0]) * 1000 + int(r['block'].split('x')[1])))

def t(cols, rows):
    print("| " + " | ".join(c[0] for c in cols) + " |")
    print("|" + "|".join("---" for _ in cols) + "|")
    for r in rows:
        print("| " + " | ".join(c[1](r) for c in rows and [r]) if False else
              "| " + " | ".join(c[1](r) for c in cols) + " |")
    print()

num = lambda key, fmt: (lambda r: format(r[key], fmt))
com = lambda key: (lambda r: f"{r[key]:,.0f}")

print("### T2 — block-shape sweep, N=2048\n")
t([("block", lambda r: r['block']),
   ("wf / req", num('wpr', '.2f')),
   ("sectors / req", num('spr', '.2f')),
   ("bank conflicts", com('bc')),
   ("LSU wavefront %", num('wf_pct', '.1f')),
   ("L1TEX active %", num('l1_act', '.1f')),
   ("**Mcycles**", lambda r: f"**{r['Mcyc']:.1f}**"),
   ("SM clock GHz", num('GHz', '.3f')),
   ("ms", num('ms', '.2f')),
   ("TFLOP/s", num('tflops', '.3f'))], A)

print("### T3 — size sweep, 32x32 block\n")
t([("N", lambda r: str(r['N'])),
   ("ld requests", com('req')),
   ("Mcycles", num('Mcyc', '.1f')),
   ("L1TEX active %", num('l1_act', '.1f')),
   ("LSU wf %", num('wf_pct', '.1f')),
   ("L1 hit %", num('l1_hit', '.1f')),
   ("L2 hit %", num('l2_hit', '.1f')),
   ("L2 thr %", num('l2_thr', '.1f')),
   ("DRAM thr %", num('dram_thr', '.1f')),
   ("FMA pipe %", num('fma', '.1f')),
   ("TFLOP/s", num('tflops', '.3f'))], B)

print("### T4 — unit-by-unit saturation, N=2048\n")
rows = [("L1TEX  cycles active", 'l1_act', '.1f'),
        ("L1TEX  composite throughput", 'l1_thr', '.1f'),
        ("L1TEX  LSU wavefront rate", 'wf_pct', '.1f'),
        ("L1TEX  LSU writeback rate", 'wb_pct', '.1f'),
        ("L1TEX  request rate", 'req_pct', '.2f'),
        ("L1TEX  sector rate", 'sec_pct', '.2f'),
        ("L1TEX -> XBAR throughput", 'xbar_pct', '.1f'),
        ("L2  throughput", 'l2_thr', '.1f'),
        ("DRAM  throughput", 'dram_thr', '.1f'),
        ("SM  composite throughput", 'sm_thr', '.1f'),
        ("SM  FP32 FMA pipe", 'fma', '.1f'),
        ("SM  warp issue rate", 'issue', '.1f'),
        ("achieved occupancy", 'occ', '.1f'),
        ("**register file allocated**", 'rf_pct', '.1f'),
        ("register-file writeback port", 'mio2rf_pct', '.1f')]
print("| unit / counter | naive 32x32 | naive 16x16 | cuBLAS |")
print("|---|---|---|---|")
for lbl, key, fmt in rows:
    print(f"| {lbl} | {format(n32[key], fmt)} % | {format(n16[key], fmt)} % | {format(C[key], fmt)} % |")
print()

print("### T5 — model validation: cycles = wavefronts / (16 SMs x wavefront rate)\n")
t([("config", lambda r: r['cfg']),
   ("L1TEX wavefronts", com('wf')),
   ("LSU wf rate", lambda r: f"{r['wf_pct']:.2f}%"),
   ("predicted Mcycles", lambda r: f"{r['wf'] / (r['wf_pct'] / 100 * 16) / 1e6:.2f}"),
   ("measured Mcycles", num('Mcyc_wf', '.2f')),
   ("error", lambda r: f"{100 * ((r['wf'] / (r['wf_pct'] / 100 * 16) / 1e6) - r['Mcyc_wf']) / r['Mcyc_wf']:+.2f}%")], ALL)

print("### T6 — work per unit of traffic, N=2048\n")
t([("config", lambda r: r['cfg']),
   ("global ld requests", com('req')),
   ("bytes through L1 (GB)", num('l1_GB', '.2f')),
   ("AI vs L1 (FLOP/B)", num('ai_l1', '.2f')),
   ("DRAM (GB)", num('dram_GB', '.2f')),
   ("AI vs DRAM (FLOP/B)", num('ai_dram', '.1f')),
   ("reg/thread", num('reg', '.0f')),
   ("cyc / inst issued", num('lat', '.1f')),
   ("stall LG throttle", num('lg', '.1f')),
   ("stall LongScoreboard", num('ls', '.1f'))], [n32, n16, C])

print("### T7 — the register file\n")
t([("config", lambda r: r['cfg']),
   ("reg/thread (static)", num('reg', '.0f')),
   ("reg/thread (measured)", num('rf_regs', '.2f')),
   ("**RF allocated %**", lambda r: f"**{r['rf_pct']:.2f}**"),
   ("mio2rf writeback (cyc)", com('mio2rf')),
   ("writeback cyc / ld req", lambda r: f"{r['mio2rf'] / r['req']:.2f}"),
   ("RF write port %", num('mio2rf_pct', '.2f')),
   ("RF -> mem operand cyc", com('mio_pq_w')),
   ("warp launch stalled on regs (cyc)", com('wl_stall'))], ALL)
