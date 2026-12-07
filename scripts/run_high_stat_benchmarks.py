"""
High-statistics live Stim 1.16 benchmark suite for koszul4d-qec:
  - 4D-Koszul [[144, 12, 8]] (Depth-12 Interleaved, 4-cyc = 0, w <= 8)
  - 4D-Koszul [[126, 12, 7]] (Depth-12 Interleaved, 4-cyc = 0, w <= 8)
  - MS 4D-Hadamard [[96, 6, 8]] (Depth-8 Interleaved, 0 data idle ticks)
  - IBM Gross [[144, 12, 12]] (Depth-7 Interleaved, Bravyi et al. Nature 2024)
  - IBM BB [[72, 12, 6]] (Depth-7 Interleaved, Bravyi et al. Nature 2024)

Measures:
  - High-statistics logical error rates (default 50,000 shots) with exact 95% Wilson CIs
  - Contention-free single-thread per-shot/per-step latencies (mean, p50, p95, p99 us)
  - Exact single-worker decoder RAM footprint (KB) and OSD fallback rate (%)
Outputs audited JSON to docs/high_stat_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import stim

from koszul4d_qec import (
    build_4d_koszul_126_12_7,
    build_4d_koszul_144_12_8,
    build_depth7_bb_stim,
    build_depth8_cubical_stim,
    build_depth12_koszul_stim,
    build_ibm_bb_72_12_6,
    build_ibm_gross_144_12_12,
    build_ms_4d_hadamard_96_6_8,
    run_full_block_stim_benchmark,
    run_streaming_sliding_window_benchmark,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots-p001", type=int, default=50000, help="Shots for p = 0.001 (default 50000)")
    ap.add_argument("--shots-p0015", type=int, default=30000, help="Shots for p = 0.0015 (default 30000)")
    ap.add_argument("--shots-p002", type=int, default=20000, help="Shots for p = 0.002 (default 20000)")
    ap.add_argument("--shots-p002-ultra", type=int, default=50000, help="Shots for ultra-low-rate full-block points at p = 0.002")
    ap.add_argument("--shots-p003", type=int, default=5000, help="Shots for p = 0.003 (default 5000)")
    ap.add_argument("--latency-shots", type=int, default=1000, help="Single-thread latency sample size")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="Worker threads for Monte Carlo")
    ap.add_argument("--quick", action="store_true", help="Quick 2000-shot smoke run")
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent.parent / "docs" / "high_stat_results.json"))
    args = ap.parse_args()

    if args.quick:
        args.shots_p001 = 2000
        args.shots_p0015 = 2000
        args.shots_p002 = 2000
        args.shots_p002_ultra = 2000
        args.shots_p003 = 2000
        args.latency_shots = 500

    def shots_for(key: str, p: float) -> int:
        if p <= 0.00105:
            return args.shots_p001
        if p <= 0.0016:
            return args.shots_p0015
        if p <= 0.0021:
            if key in ("gross144_full_r12_hybrid", "ms96_full_r8_hybrid", "koszul144_full_r8_hybrid"):
                return args.shots_p002_ultra
            return args.shots_p002
        return args.shots_p003

    c144 = build_4d_koszul_144_12_8()
    c126 = build_4d_koszul_126_12_7()
    ms96 = build_ms_4d_hadamard_96_6_8()
    gross = build_ibm_gross_144_12_12()
    bb72 = build_ibm_bb_72_12_6()

    # Exact benchmark plan: (key, label, code_n, k, R, circ_fn, kind, W, osd_fb, p_list)
    plan = [
        ("koszul144_stream_w2_zero", "4D-Koszul [[144,12,8]] (D12, Stream W=2 Zero-OSD)", 144, 12, 8,
         lambda p: build_depth12_koszul_stim(c144, 8, p, "X"), "stream", 2, False, [0.001, 0.0015, 0.002, 0.003]),
        ("koszul144_full_r8_hybrid", "4D-Koszul [[144,12,8]] (D12, Full R=8 Hybrid)", 144, 12, 8,
         lambda p: build_depth12_koszul_stim(c144, 8, p, "X"), "full", None, True, [0.001, 0.002]),
        ("koszul126_stream_w2_zero", "4D-Koszul [[126,12,7]] (D12, Stream W=2 Zero-OSD)", 126, 12, 6,
         lambda p: build_depth12_koszul_stim(c126, 6, p, "X"), "stream", 2, False, [0.001, 0.0015, 0.002, 0.003]),
        ("ms96_stream_w2_zero", "MS 4D-Hadamard [[96,6,8]] (D8, Stream W=2 Zero-OSD)", 96, 6, 8,
         lambda p: build_depth8_cubical_stim(ms96, 8, p, "X"), "stream", 2, False, [0.001, 0.0015, 0.002, 0.003]),
        ("ms96_stream_w1_zero", "MS 4D-Hadamard [[96,6,8]] (D8, Stream W=1 Zero-OSD)", 96, 6, 8,
         lambda p: build_depth8_cubical_stim(ms96, 8, p, "X"), "stream", 1, False, [0.001, 0.002]),
        ("ms96_full_r8_hybrid", "MS 4D-Hadamard [[96,6,8]] (D8, Full R=8 Hybrid)", 96, 6, 8,
         lambda p: build_depth8_cubical_stim(ms96, 8, p, "X"), "full", None, True, [0.001, 0.002]),
        ("gross144_full_r12_hybrid", "IBM Gross [[144,12,12]] (D7, Full R=12 Hybrid)", 144, 12, 12,
         lambda p: build_depth7_bb_stim(gross, 12, p, "X"), "full", None, True, [0.001, 0.0015, 0.002, 0.003]),
        ("gross144_stream_w2_zero", "IBM Gross [[144,12,12]] (D7, Stream W=2 Zero-OSD)", 144, 12, 12,
         lambda p: build_depth7_bb_stim(gross, 12, p, "X"), "stream", 2, False, [0.001, 0.0015, 0.002, 0.003]),
        ("bb72_full_r6_hybrid", "IBM BB [[72,12,6]] (D7, Full R=6 Hybrid)", 72, 12, 6,
         lambda p: build_depth7_bb_stim(bb72, 6, p, "X"), "full", None, True, [0.001, 0.0015, 0.002, 0.003]),
        ("bb72_stream_w2_zero", "IBM BB [[72,12,6]] (D7, Stream W=2 Zero-OSD)", 72, 12, 6,
         lambda p: build_depth7_bb_stim(bb72, 6, p, "X"), "stream", 2, False, [0.001, 0.002]),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "stim_version": stim.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "threads_used": args.threads,
            "shots_schedule": {
                "p=0.0010": args.shots_p001,
                "p=0.0015": args.shots_p0015,
                "p=0.0020": args.shots_p002,
                "p=0.0020_full_ultra": args.shots_p002_ultra,
                "p=0.0030": args.shots_p003,
            },
            "latency_shots_single_thread": args.latency_shots,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "series": {},
    }

    t_all = time.perf_counter()
    print("=" * 116)
    print(f"koszul4d-qec HIGH-STATISTICS STIM {stim.__version__} BENCHMARK (p=0.001: {args.shots_p001} shots, threads={args.threads}, lat_shots={args.latency_shots})")
    print("=" * 116)

    for key, label, n_q, k, R, circ_fn, kind, W, osd_fb, p_list in plan:
        print(f"\n>>> {label}")
        points = []
        for p in p_list:
            sh = shots_for(key, p)
            t0 = time.perf_counter()
            txt = circ_fn(p)
            if kind == "stream":
                res = run_streaming_sliding_window_benchmark(
                    txt, k=k, R=R, p_circ=p, W=W, shots=sh, use_osd_fallback=osd_fb,
                    num_threads=args.threads, latency_shots=args.latency_shots, seed=2026,
                )
                dt = time.perf_counter() - t0
                print(
                    f"  p={p:.4f} | fails={res['fails']:5d}/{sh:5d} | eps={res['eps_L']:.2e} "
                    f"[{res['eps_L_ci95'][0]:.2e}, {res['eps_L_ci95'][1]:.2e}] | conv={res['bp_convergence_rate']*100:6.2f}% | "
                    f"mem={res['memory_kb_max']:6.1f}KB | step p50/p95/p99={res['lat_step_p50_us']:5.1f}/{res['lat_step_p95_us']:5.1f}/{res['lat_step_p99_us']:6.1f}us ({dt:4.1f}s)",
                    flush=True,
                )
            else:
                res = run_full_block_stim_benchmark(
                    txt, k=k, R=R, p_circ=p, shots=sh, use_osd_fallback=osd_fb,
                    num_threads=args.threads, latency_shots=args.latency_shots, seed=2026,
                )
                dt = time.perf_counter() - t0
                print(
                    f"  p={p:.4f} | fails={res['fails']:5d}/{sh:5d} | eps={res['eps_L']:.2e} "
                    f"[{res['eps_L_ci95'][0]:.2e}, {res['eps_L_ci95'][1]:.2e}] | osd={res['osd_fallback_rate']*100:5.2f}% | "
                    f"mem={res['memory_kb']:6.1f}KB | blk p50/p95/p99={res['lat_block_p50_us']:6.1f}/{res['lat_block_p95_us']:6.1f}/{res['lat_block_p99_us']:7.1f}us ({dt:4.1f}s)",
                    flush=True,
                )
            points.append(res)
        payload["series"][key] = {
            "label": label,
            "n": n_q,
            "k": k,
            "R": R,
            "kind": kind,
            "W": W,
            "use_osd_fallback": osd_fb,
            "points": points,
        }
        if not args.quick:
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.quick:
        print(f"\n[QUICK SMOKE COMPLETE in {time.perf_counter() - t_all:.1f}s]")
    else:
        print(f"\n[FULL 50K-SHOT BENCHMARK COMPLETE in {time.perf_counter() - t_all:.1f}s -> {out_path}]")


if __name__ == "__main__":
    main()
