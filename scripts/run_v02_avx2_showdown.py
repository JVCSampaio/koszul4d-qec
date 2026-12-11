"""
koszul4d-qec v0.2.0 HIGH-STATISTICS 50,000-SHOT SHOWDOWN (LIVE STIM 1.16)
Benchmarking our complete SOTA-killer stack:
  - 4D-Koszul [[144, 12, 8]]  (Z_24, 4-cyc=0, D12, Fold-CZ 12/12)
  - 4D-Koszul [[180, 12, d]], d in [8,10] (Z_30, 4-cyc=0, D12, Fold-CZ 12/12)
  - 4D-Koszul [[216, 12, d]], d in [8,12] (Z_36, 4-cyc=0, D12, Fold-CZ 12/12)
  - MS 4D-Hadamard [[96, 6, 8]] (D8, 0 idle ticks)
  - IBM Gross [[144, 12, 12]]   (D7 Bravyi et al. Nature 2024)
all powered by our AVX2 8-Lane Parallel-Ensemble + 2-Level Guided BP-Decimation
Zero-OSD engine (0.00% OSD matrix inversion, bounded p99/p99.9 tail latency!).
Outputs audited JSON to docs/v02_avx2_showdown.json.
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
    build_4d_koszul_144_12_8,
    build_4d_koszul_180_12_10,
    build_4d_koszul_216_12_12,
    build_depth7_bb_stim,
    build_depth8_cubical_stim,
    build_depth12_koszul_stim,
    build_ibm_gross_144_12_12,
    build_ms_4d_hadamard_96_6_8,
    has_avx2_simd,
    run_simd8_full_block_benchmark,
    run_simd8_streaming_benchmark,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=50000, help="Shots for p <= 0.0020 (default 50000)")
    ap.add_argument("--shots-high-p", type=int, default=10000, help="Shots for p = 0.0030 (default 10000)")
    ap.add_argument("--latency-shots", type=int, default=1000, help="Single-thread latency sample size")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 12, help="Monte Carlo threads")
    ap.add_argument("--out", type=str, default=str(Path(__file__).resolve().parent.parent / "docs" / "v02_avx2_showdown.json"))
    args = ap.parse_args()

    c144 = build_4d_koszul_144_12_8()
    c180 = build_4d_koszul_180_12_10()
    c216 = build_4d_koszul_216_12_12()
    ms96 = build_ms_4d_hadamard_96_6_8()
    gross = build_ibm_gross_144_12_12()

    plan = [
        ("koszul144_w2_avx2", "4D-Koszul [[144,12,8]] (D12, Stream W=2 AVX2 Zero-OSD)", 144, 12, 8,
         lambda p: build_depth12_koszul_stim(c144, 8, p, "X"), "stream", 2, [0.0010, 0.0015, 0.0020, 0.0030]),
        ("koszul144_w3_avx2", "4D-Koszul [[144,12,8]] (D12, Stream W=3 AVX2 Zero-OSD)", 144, 12, 8,
         lambda p: build_depth12_koszul_stim(c144, 8, p, "X"), "stream", 3, [0.0015, 0.0020, 0.0030]),
        ("koszul180_w2_avx2", "4D-Koszul [[180,12,d]], d in [8,10] (D12, Stream W=2 AVX2 Zero-OSD)", 180, 12, 8,
         lambda p: build_depth12_koszul_stim(c180, 8, p, "X"), "stream", 2, [0.0010, 0.0015, 0.0020, 0.0030]),
        ("koszul180_w3_avx2", "4D-Koszul [[180,12,d]], d in [8,10] (D12, Stream W=3 AVX2 Zero-OSD)", 180, 12, 8,
         lambda p: build_depth12_koszul_stim(c180, 8, p, "X"), "stream", 3, [0.0015, 0.0020, 0.0030]),
        ("koszul180_full_avx2", "4D-Koszul [[180,12,d]], d in [8,10] (D12, Full R=8 AVX2 Zero-OSD)", 180, 12, 8,
         lambda p: build_depth12_koszul_stim(c180, 8, p, "X"), "full", None, [0.0020, 0.0030]),
        ("koszul216_w2_avx2", "4D-Koszul [[216,12,d]], d in [8,12] (D12, Stream W=2 AVX2 Zero-OSD)", 216, 12, 8,
         lambda p: build_depth12_koszul_stim(c216, 8, p, "X"), "stream", 2, [0.0010, 0.0015, 0.0020, 0.0030]),
        ("koszul216_w3_avx2", "4D-Koszul [[216,12,d]], d in [8,12] (D12, Stream W=3 AVX2 Zero-OSD)", 216, 12, 8,
         lambda p: build_depth12_koszul_stim(c216, 8, p, "X"), "stream", 3, [0.0015, 0.0020, 0.0030]),
        ("koszul216_full_avx2", "4D-Koszul [[216,12,d]], d in [8,12] (D12, Full R=8 AVX2 Zero-OSD)", 216, 12, 8,
         lambda p: build_depth12_koszul_stim(c216, 8, p, "X"), "full", None, [0.0020, 0.0030]),
        ("ms96_w2_avx2", "MS 4D-Hadamard [[96,6,8]] (D8, Stream W=2 AVX2 Zero-OSD)", 96, 6, 8,
         lambda p: build_depth8_cubical_stim(ms96, 8, p, "X"), "stream", 2, [0.0010, 0.0015, 0.0020, 0.0030]),
        ("gross144_w2_avx2", "IBM Gross [[144,12,12]] (D7, Stream W=2 AVX2 Zero-OSD)", 144, 12, 12,
         lambda p: build_depth7_bb_stim(gross, 12, p, "X"), "stream", 2, [0.0010, 0.0015, 0.0020, 0.0030]),
        ("gross144_full_avx2", "IBM Gross [[144,12,12]] (D7, Full R=12 AVX2 Zero-OSD)", 144, 12, 12,
         lambda p: build_depth7_bb_stim(gross, 12, p, "X"), "full", None, [0.0010, 0.0015, 0.0020, 0.0030]),
    ]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "version": "0.2.0",
            "stim_version": stim.__version__,
            "has_avx2_simd": has_avx2_simd(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "threads_used": args.threads,
            "shots_default": args.shots,
            "shots_high_p": args.shots_high_p,
            "latency_shots_single_thread": args.latency_shots,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "series": {},
    }

    t_all = time.perf_counter()
    print("=" * 124)
    print(f"koszul4d-qec v0.2.0 50K-SHOT AVX2 SHOWDOWN (Stim {stim.__version__}, AVX2={has_avx2_simd()}, threads={args.threads})")
    print("=" * 124)

    for key, label, n_q, k, R, circ_fn, kind, W, p_list in plan:
        print(f"\n>>> {label}")
        pts = []
        for p in p_list:
            sh = args.shots_high_p if p >= 0.0029 else args.shots
            t0 = time.perf_counter()
            txt = circ_fn(p)
            if kind == "stream":
                res = run_simd8_streaming_benchmark(
                    txt, k=k, R=R, p_circ=p, W=W, shots=sh, num_threads=args.threads,
                    latency_shots=args.latency_shots, seed=2026, merge_buffer=True,
                )
                dt = time.perf_counter() - t0
                print(
                    f"  p={p:.4f} | fails={res['fails']:4d}/{sh:5d} | eps={res['eps_L']:.2e} "
                    f"[{res['eps_L_ci95'][0]:.2e},{res['eps_L_ci95'][1]:.2e}] | conv={res['bp_convergence_rate']*100:6.2f}% | "
                    f"mem={res['memory_kb_max']:6.1f}KB | step p50/p95/p99/p99.9={res['lat_step_p50_us']:5.1f}/{res['lat_step_p95_us']:5.1f}/{res['lat_step_p99_us']:6.1f}/{res['lat_step_p999_us']:6.1f}us ({dt:4.1f}s)",
                    flush=True,
                )
            else:
                res = run_simd8_full_block_benchmark(
                    txt, k=k, R=R, p_circ=p, shots=sh, num_threads=args.threads,
                    latency_shots=args.latency_shots, seed=2026,
                )
                dt = time.perf_counter() - t0
                print(
                    f"  p={p:.4f} | fails={res['fails']:4d}/{sh:5d} | eps={res['eps_L']:.2e} "
                    f"[{res['eps_L_ci95'][0]:.2e},{res['eps_L_ci95'][1]:.2e}] | conv={res['bp_convergence_rate']*100:6.2f}% | "
                    f"mem={res['memory_kb']:6.1f}KB | blk p50/p95/p99/p99.9={res['lat_block_p50_us']:6.1f}/{res['lat_block_p95_us']:6.1f}/{res['lat_block_p99_us']:6.1f}/{res['lat_block_p999_us']:6.1f}us ({dt:4.1f}s)",
                    flush=True,
                )
            pts.append(res)
        payload["series"][key] = {"label": label, "n": n_q, "k": k, "R": R, "kind": kind, "W": W, "points": pts}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"\n[v0.2.0 50K-SHOT AVX2 SHOWDOWN COMPLETE in {time.perf_counter()-t_all:.1f}s -> {out_path}]")


if __name__ == "__main__":
    main()
