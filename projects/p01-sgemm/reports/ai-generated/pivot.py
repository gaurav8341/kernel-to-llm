#!/usr/bin/env python3
"""Merge the ncu sweep CSVs into one JSON of derived per-configuration metrics.

  python3 pivot.py ncu-sweep-core.csv ncu-sweep-l1tex.csv ncu-sweep-regfile.csv out.json

Then reports/data/tables.py turns that JSON into the markdown tables in
reports/naive-bottleneck.md.

Merge rules, both load-bearing:

  * WITHIN one file a key may legitimately appear twice -- 32x32 @2048 is measured in both
    the block sweep and the size sweep. The later row wins.

  * ACROSS files the FIRST file listed wins for any metric it already supplied. Each sweep
    is a separate ncu run, and this GPU's SM clock moves between runs (see the report's
    methodology section), so a metric must stay paired with the cycle count from its own
    run rather than silently borrowing another run's.

  * sm__cycles_elapsed.avg is deliberately collected in every sweep and kept per sweep as
    cycles@<file index>. Mcyc comes from the core sweep (paired with ms and GHz); Mcyc_wf
    comes from the l1tex sweep (paired with the wavefront counts T5 validates against).
"""
import csv, sys, json, collections

CYC = 'sm__cycles_elapsed.avg'

def load(paths):
    d = collections.defaultdict(dict)
    src = {}
    for fi, f in enumerate(paths):
        for r in csv.DictReader(open(f)):
            key = (r['variant'], int(r['N']), r['block'])
            m, v = r['metric'], float(r['value'])
            if m == CYC:
                d[key][f'cycles@{fi}'] = v
                continue
            if src.get((key, m), fi) == fi:
                d[key][m] = v
                src[(key, m)] = fi
    return d

def derive(key, m):
    v, N, b = key
    flops = 2.0 * N**3
    sec = m['gpu__time_duration.sum'] / 1e9
    cyc = m.get('cycles@0', float('nan'))
    cyc_wf = m.get('cycles@1', cyc)
    req = m['l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum']
    s1 = m['l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum']
    wf = m.get('l1tex__data_pipe_lsu_wavefronts.sum', float('nan'))
    l2r = m['lts__t_sectors_srcunit_tex_op_read.sum']
    dram = m['dram__bytes_read.sum'] + m['dram__bytes_write.sum']
    g = m.get
    return dict(
        cfg=f"{v} {N} {b}", variant=v, N=N, block=b,
        ms=sec * 1e3, Mcyc=cyc / 1e6, Mcyc_wf=cyc_wf / 1e6,
        GHz=cyc / (sec * 1e9), tflops=flops / sec / 1e12,
        # launch / occupancy
        reg=m['launch__registers_per_thread'],
        occ_th=m['sm__maximum_warps_per_active_cycle_pct'],
        occ=m['sm__warps_active.avg.pct_of_peak_sustained_active'],
        # which unit is the wall
        l1_act=g('l1tex__cycles_active.avg.pct_of_peak_sustained_elapsed', float('nan')),
        l1_thr=m['l1tex__throughput.avg.pct_of_peak_sustained_active'],
        wf_pct=g('l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_active', float('nan')),
        wb_pct=g('l1tex__lsu_writeback_active.avg.pct_of_peak_sustained_active', float('nan')),
        req_pct=g('l1tex__t_requests.avg.pct_of_peak_sustained_active', float('nan')),
        sec_pct=g('l1tex__t_sectors.avg.pct_of_peak_sustained_active', float('nan')),
        xbar_pct=g('l1tex__m_l1tex2xbar_throughput.avg.pct_of_peak_sustained_elapsed', float('nan')),
        # transaction accounting
        req=req, sectors=s1, wf=wf, spr=s1 / req, wpr=wf / req,
        bc=g('l1tex__data_bank_conflicts_pipe_lsu.sum', float('nan')),
        wf_lg=g('l1tex__data_pipe_lsu_wavefronts_mem_lg.sum', float('nan')),
        # hierarchy traffic
        l1_hit=m['l1tex__t_sector_hit_rate.pct'], l2_hit=m['lts__t_sector_hit_rate.pct'],
        l1_GB=s1 * 32 / 1e9, l2_GB=l2r * 32 / 1e9, dram_GB=dram / 1e9,
        l2_thr=m['lts__throughput.avg.pct_of_peak_sustained_elapsed'],
        dram_thr=m['dram__throughput.avg.pct_of_peak_sustained_elapsed'],
        dram_GBs=dram / sec / 1e9,
        ai_l1=flops / (s1 * 32), ai_dram=flops / dram,
        # compute and stalls
        fma=m['sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active'],
        sm_thr=m['sm__throughput.avg.pct_of_peak_sustained_elapsed'],
        issue=m['smsp__issue_active.avg.pct_of_peak_sustained_active'],
        inst=m['smsp__inst_executed.sum'],
        lat=m['smsp__average_warp_latency_per_inst_issued.ratio'],
        lg=m['smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio'],
        ls=m['smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio'],
        mio=m['smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio'],
        # register file
        rf_pct=g('tpc__sm_rf_registers_allocated.avg.pct_of_peak_sustained_active', float('nan')),
        rf_regs=g('tpc__average_registers_per_thread.ratio', float('nan')),
        mio2rf=g('smsp__mio2rf_writeback_active.sum', float('nan')),
        mio2rf_pct=g('smsp__mio2rf_writeback_active.avg.pct_of_peak_sustained_active', float('nan')),
        mio_pq_w=g('sm__mio_pq_write_cycles_active.sum', float('nan')),
        wl_stall=g('tpc__warp_launch_cycles_stalled_shader_cs_reason_register_allocation.sum', float('nan')),
    )

if __name__ == '__main__':
    d = load(sys.argv[1:-1])
    out = {f"{k[0]}|{k[1]}|{k[2]}": derive(k, m) for k, m in d.items()}
    json.dump(out, open(sys.argv[-1], 'w'), indent=1, sort_keys=True)
    print(f"{len(out)} configurations -> {sys.argv[-1]}", file=sys.stderr)
