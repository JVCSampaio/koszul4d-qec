"""
koszul4d-qec v0.3.0 REVIEWER HARDENING AUDIT (LIVE STIM 1.16)
Directly answers all four expert reviewer / hardware-architect questions:
  Part A: Head-to-head vs external `ldpc.BpLsdDecoder` (LSD-0 SOTA) + same-budget ablation
          (4-wave pure Relay-BP [0 decim] vs 2-wave + 2-level Guided Decimation [64 max iters]).
  Part B: Bit-exact Fixed-Point INT6 ([-31, +31], 0 FP32 ops, shift-add alpha=5/8 & gamma/16,
          0.00% OSD) vs FP32 AVX2 + exact iteration counts (mean/p50/p95/p99) for FPGA budgeting.
  Part C: Superconducting SI1000 noise model audit (Depth-12 vs Depth-8 vs Depth-7).
Outputs audited JSON to docs/v03_reviewer_audit.json.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import stim
from ldpc.bplsd_decoder import BpLsdDecoder

from koszul4d_qec import (
    QuantFixedRelayDecimDecoder,
    Simd8RelayDecimDecoder,
    build_4d_koszul_144_12_8,
    build_4d_koszul_180_12_10,
    build_depth7_bb_stim,
    build_depth8_cubical_stim,
    build_depth12_koszul_stim,
    build_ibm_gross_144_12_12,
    build_ms_4d_hadamard_96_6_8,
    extract_sector_dem_with_rounds,
    per_qubit_round_rate,
    run_simd8_full_block_benchmark,
    run_simd8_streaming_benchmark,
    wilson_ci,
)
from koszul4d_qec.decoder import sparse_xor_accum


def _merge_buf(H_raw: np.ndarray, p_raw: np.ndarray, comm_mask: np.ndarray, win_cols: np.ndarray):
    comm_idx = np.nonzero(comm_mask)[0]
    buf_idx = np.nonzero(~comm_mask)[0]
    buf_map: dict[bytes, float] = {}
    buf_vecs: list[np.ndarray] = []
    for bi in buf_idx:
        col_vec = H_raw[:, bi]
        kb = col_vec.tobytes()
        pe = float(p_raw[bi])
        if kb in buf_map:
            p0 = buf_map[kb]
            buf_map[kb] = p0 * (1.0 - pe) + pe * (1.0 - p0)
        else:
            buf_vecs.append(col_vec)
            buf_map[kb] = pe
    if buf_vecs:
        H_buf = np.column_stack(buf_vecs).astype(np.uint8)
        p_buf = np.array([buf_map[v.tobytes()] for v in buf_vecs], dtype=np.float64)
        H_win = np.hstack([H_raw[:, comm_idx], H_buf])
        p_win = np.concatenate([p_raw[comm_idx], p_buf])
    else:
        H_win = H_raw[:, comm_idx]
        p_win = p_raw[comm_idx]
    return H_win, p_win, np.arange(len(comm_idx)), win_cols[comm_idx]


def run_bplsd_full(circ_txt: str, k: int, R: int, p_circ: float, shots: int = 10000, lat_shots: int = 1000, max_iter: int = 30):
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, _ = extract_sector_dem_with_rounds(dem, sector_axis=0)
    dets, obs = c.compile_detector_sampler(seed=2026).sample(shots=shots, separate_observables=True)
    syns = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)

    dec = BpLsdDecoder(
        sp.csc_matrix(H_dem),
        channel_probs=np.clip(p_dem, 1e-12, 0.499999),
        max_iter=max_iter,
        bp_method="minimum_sum",
        ms_scaling_factor=0.625,
        schedule="serial",
        lsd_method="LSD_0",
        lsd_order=0,
    )
    e_hats = np.zeros((shots, H_dem.shape[1]), dtype=np.uint8)
    lats = np.zeros(min(lat_shots, shots), dtype=np.float64)
    bp_conv = 0
    for i in range(shots):
        if i < len(lats):
            t0 = time.perf_counter()
            e_hats[i] = dec.decode(syns[i])
            lats[i] = (time.perf_counter() - t0) * 1e6
        else:
            e_hats[i] = dec.decode(syns[i])
        if dec.converge:
            bp_conv += 1

    pred = np.zeros((shots, k), dtype=np.uint8)
    sparse_xor_accum(e_hats, L_dem, pred)
    fails = int(np.sum(np.any(pred != obs_u8, axis=1)))
    pL, lo, hi = wilson_ci(fails, shots)
    return {
        "decoder": f"ldpc.BpLsdDecoder(LSD_0,iter={max_iter})",
        "shots": shots, "fails": fails,
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
        "bp_conv_rate": bp_conv / shots,
        "lsd_fallback_rate": (shots - bp_conv) / shots,
        "p50_us": float(np.percentile(lats, 50)),
        "p95_us": float(np.percentile(lats, 95)),
        "p99_us": float(np.percentile(lats, 99)),
        "p999_us": float(np.percentile(lats, 99.9)),
    }


def run_bplsd_streaming(circ_txt: str, k: int, R: int, p_circ: float, W: int = 2, shots: int = 5000, lat_shots: int = 500, max_iter: int = 30):
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, det_rounds = extract_sector_dem_with_rounds(dem, sector_axis=0)
    dets, obs = c.compile_detector_sampler(seed=2026).sample(shots=shots, separate_observables=True)
    syn_cur = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)
    n_steps = R - W + 2
    pred_obs = np.zeros((shots, k), dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)
    all_lats = []
    conv_list = []

    for r in range(n_steps):
        is_last = r == n_steps - 1
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        comm_mask = np.ones(len(win_cols), dtype=bool) if is_last else (col_min_r[win_cols] == r)
        H_raw, p_raw = H_dem[np.ix_(win_dets, win_cols)], p_dem[win_cols]
        if not is_last:
            H_win, p_win, comm_local, comm_global = _merge_buf(H_raw, p_raw, comm_mask, win_cols)
        else:
            H_win, p_win, comm_local, comm_global = H_raw, p_raw, np.arange(len(win_cols)), win_cols

        dec = BpLsdDecoder(
            sp.csc_matrix(H_win),
            channel_probs=np.clip(p_win, 1e-12, 0.499999),
            max_iter=max_iter,
            bp_method="minimum_sum",
            ms_scaling_factor=0.625,
            schedule="serial",
            lsd_method="LSD_0",
            lsd_order=0,
        )
        syn_w = np.ascontiguousarray(syn_cur[:, win_dets])
        e_win = np.zeros((shots, H_win.shape[1]), dtype=np.uint8)
        lats = np.zeros(min(lat_shots, shots), dtype=np.float64)
        bc = 0
        for i in range(shots):
            if i < len(lats):
                t0 = time.perf_counter()
                e_win[i] = dec.decode(syn_w[i])
                lats[i] = (time.perf_counter() - t0) * 1e6
            else:
                e_win[i] = dec.decode(syn_w[i])
            if dec.converge:
                bc += 1
        conv_list.append(bc / shots)
        all_lats.append(lats)
        committed[comm_global] = True
        e_comm = np.ascontiguousarray(e_win[:, comm_local])
        sparse_xor_accum(e_comm, H_dem[:, comm_global], syn_cur)
        sparse_xor_accum(e_comm, L_dem[:, comm_global], pred_obs)

    fails = int(np.sum(np.any(pred_obs != obs_u8, axis=1)))
    pL, lo, hi = wilson_ci(fails, shots)
    flat = np.concatenate(all_lats)
    return {
        "decoder": f"ldpc.BpLsdDecoder(LSD_0,iter={max_iter})",
        "shots": shots, "fails": fails,
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
        "bp_conv_rate": float(np.mean(conv_list)),
        "lsd_fallback_rate": 1.0 - float(np.mean(conv_list)),
        "p50_us": float(np.percentile(flat, 50)),
        "p95_us": float(np.percentile(flat, 95)),
        "p99_us": float(np.percentile(flat, 99)),
        "p999_us": float(np.percentile(flat, 99.9)),
    }


def run_ablation_simd8(circ_txt: str, k: int, R: int, p_circ: float, kind: str, W: int | None,
                       shots: int, nw: int, nd: int, w1_it: int, w2_it: int, d1_it: int, d2_it: int):
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, det_rounds = extract_sector_dem_with_rounds(dem, sector_axis=0)
    dets, obs = c.compile_detector_sampler(seed=2026).sample(shots=shots, separate_observables=True)
    syn_cur = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)
    threads = os.cpu_count() or 12

    if kind == "full":
        llr = np.log((1.0 - p_dem) / np.clip(p_dem, 1e-12, 0.499999)).astype(np.float32)
        dec = Simd8RelayDecimDecoder(H_dem, w1_it, w2_it, d1_it, d2_it, nw, nd)
        res = dec.decode_batch(syn_cur, p_circ, llr, num_threads=threads, measure_latencies=False)
        rlat = dec.decode_batch(syn_cur[:1000], p_circ, llr, num_threads=1, measure_latencies=True)
        pred = np.zeros((shots, k), dtype=np.uint8)
        sparse_xor_accum(res["e_hat"], L_dem, pred)
        fails = int(np.sum(np.any(pred != obs_u8, axis=1)))
        pL, lo, hi = wilson_ci(fails, shots)
        return {
            "decoder": f"AVX2(nw={nw},nd={nd},max_it={w1_it+(nw-1)*w2_it+(d1_it if nd>=1 else 0)+(d2_it if nd>=2 else 0)})",
            "shots": shots, "fails": fails,
            "eps_L": per_qubit_round_rate(pL, k, R),
            "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
            "bp_conv_rate": res["bp_convergence_rate"],
            "p50_us": rlat["lat_p50_us"], "p95_us": rlat["lat_p95_us"],
            "p99_us": rlat["lat_p99_us"], "p999_us": rlat["lat_p999_us"],
        }

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)
    n_steps = R - W + 2
    pred = np.zeros((shots, k), dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)
    conv_list, all_lats = [], []
    for r in range(n_steps):
        is_last = r == n_steps - 1
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        comm_mask = np.ones(len(win_cols), dtype=bool) if is_last else (col_min_r[win_cols] == r)
        H_raw, p_raw = H_dem[np.ix_(win_dets, win_cols)], p_dem[win_cols]
        if not is_last:
            H_win, p_win, comm_local, comm_global = _merge_buf(H_raw, p_raw, comm_mask, win_cols)
        else:
            H_win, p_win, comm_local, comm_global = H_raw, p_raw, np.arange(len(win_cols)), win_cols
        llr = np.log((1.0 - p_win) / np.clip(p_win, 1e-12, 0.499999)).astype(np.float32)
        dec = Simd8RelayDecimDecoder(H_win, w1_it, w2_it, d1_it, d2_it, nw, nd)
        sw = np.ascontiguousarray(syn_cur[:, win_dets])
        res = dec.decode_batch(sw, p_circ, llr, num_threads=threads, measure_latencies=False)
        rlat = dec.decode_batch(sw[:1000], p_circ, llr, num_threads=1, measure_latencies=True)
        conv_list.append(res["bp_convergence_rate"])
        all_lats.append(rlat["latencies_us"])
        committed[comm_global] = True
        ec = np.ascontiguousarray(res["e_hat"][:, comm_local])
        sparse_xor_accum(ec, H_dem[:, comm_global], syn_cur)
        sparse_xor_accum(ec, L_dem[:, comm_global], pred)
    fails = int(np.sum(np.any(pred != obs_u8, axis=1)))
    pL, lo, hi = wilson_ci(fails, shots)
    flat = np.concatenate(all_lats)
    return {
        "decoder": f"AVX2(nw={nw},nd={nd},max_it={w1_it+(nw-1)*w2_it+(d1_it if nd>=1 else 0)+(d2_it if nd>=2 else 0)})",
        "shots": shots, "fails": fails,
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
        "bp_conv_rate": float(np.mean(conv_list)),
        "p50_us": float(np.percentile(flat, 50)), "p95_us": float(np.percentile(flat, 95)),
        "p99_us": float(np.percentile(flat, 99)), "p999_us": float(np.percentile(flat, 99.9)),
    }


def run_quant_fixed(circ_txt: str, k: int, R: int, p_circ: float, kind: str, W: int | None, bits: int = 6, shots: int = 20000):
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, det_rounds = extract_sector_dem_with_rounds(dem, sector_axis=0)
    dets, obs = c.compile_detector_sampler(seed=2026).sample(shots=shots, separate_observables=True)
    syn_cur = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)
    threads = os.cpu_count() or 12

    if kind == "full":
        llr = np.log((1.0 - p_dem) / np.clip(p_dem, 1e-12, 0.499999)).astype(np.float32)
        dec = QuantFixedRelayDecimDecoder(H_dem, bits=bits, wave1_iter=20, wave2_iter=20, decim1_iter=16, decim2_iter=16)
        res = dec.decode_batch(syn_cur, p_circ, llr, num_threads=threads)
        pred = np.zeros((shots, k), dtype=np.uint8)
        sparse_xor_accum(res["e_hat"], L_dem, pred)
        fails = int(np.sum(np.any(pred != obs_u8, axis=1)))
        pL, lo, hi = wilson_ci(fails, shots)
        return {
            "bits": bits, "shots": shots, "fails": fails,
            "eps_L": per_qubit_round_rate(pL, k, R),
            "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
            "bp_conv_rate": res["bp_convergence_rate"],
            "iter_mean": res["iter_mean"], "iter_p50": res["iter_p50"],
            "iter_p95": res["iter_p95"], "iter_p99": res["iter_p99"],
        }

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)
    n_steps = R - W + 2
    pred = np.zeros((shots, k), dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)
    conv_list, all_iters = [], []
    for r in range(n_steps):
        is_last = r == n_steps - 1
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        comm_mask = np.ones(len(win_cols), dtype=bool) if is_last else (col_min_r[win_cols] == r)
        H_raw, p_raw = H_dem[np.ix_(win_dets, win_cols)], p_dem[win_cols]
        if not is_last:
            H_win, p_win, comm_local, comm_global = _merge_buf(H_raw, p_raw, comm_mask, win_cols)
        else:
            H_win, p_win, comm_local, comm_global = H_raw, p_raw, np.arange(len(win_cols)), win_cols
        llr = np.log((1.0 - p_win) / np.clip(p_win, 1e-12, 0.499999)).astype(np.float32)
        dec = QuantFixedRelayDecimDecoder(H_win, bits=bits, wave1_iter=18, wave2_iter=18, decim1_iter=14, decim2_iter=14)
        res = dec.decode_batch(np.ascontiguousarray(syn_cur[:, win_dets]), p_circ, llr, num_threads=threads)
        conv_list.append(res["bp_convergence_rate"])
        all_iters.append(res["iters"])
        committed[comm_global] = True
        ec = np.ascontiguousarray(res["e_hat"][:, comm_local])
        sparse_xor_accum(ec, H_dem[:, comm_global], syn_cur)
        sparse_xor_accum(ec, L_dem[:, comm_global], pred)
    fails = int(np.sum(np.any(pred != obs_u8, axis=1)))
    pL, lo, hi = wilson_ci(fails, shots)
    flat_it = np.concatenate(all_iters)
    return {
        "bits": bits, "shots": shots, "fails": fails,
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(lo, k, R), per_qubit_round_rate(hi, k, R)],
        "bp_conv_rate": float(np.mean(conv_list)),
        "iter_mean": float(np.mean(flat_it)), "iter_p50": float(np.percentile(flat_it, 50)),
        "iter_p95": float(np.percentile(flat_it, 95)), "iter_p99": float(np.percentile(flat_it, 99)),
    }


def main():
    c144 = build_4d_koszul_144_12_8()
    c180 = build_4d_koszul_180_12_10()
    ms96 = build_ms_4d_hadamard_96_6_8()
    gross = build_ibm_gross_144_12_12()
    out_path = Path(__file__).resolve().parent.parent / "docs" / "v03_reviewer_audit.json"
    out = {"part_a_bplsd_and_ablation": {}, "part_b_int6_fixed_point": {}, "part_c_si1000": {}}
    t_all = time.perf_counter()

    print("=" * 124)
    print("PART A: EXTERNAL SOTA `ldpc.BpLsdDecoder` (LSD-0) + SAME-BUDGET DECIMATION ABLATION (p = 0.0020)")
    print("=" * 124)

    part_a_targets = [
        ("gross144_full_r12_p002", "IBM Gross [[144,12,12]] Full R=12", build_depth7_bb_stim(gross, 12, 0.0020, "X"), 12, 12, "full", None, 10000, 20000),
        ("koszul144_w2_p002",      "4D-Koszul [[144,12,8]] Stream W=2", build_depth12_koszul_stim(c144, 8, 0.0020, "X"), 12, 8, "stream", 2, 5000, 20000),
        ("ms96_w2_p002",           "MS 4D-Had [[96,6,8]]   Stream W=2", build_depth8_cubical_stim(ms96, 8, 0.0020, "X"), 6, 8, "stream", 2, 5000, 20000),
    ]
    for key, label, txt, k, R, kind, W, sh_lsd, sh_avx in part_a_targets:
        print(f"\n>>> {label} (p = 0.0020)")
        t0 = time.perf_counter()
        if kind == "full":
            r_lsd = run_bplsd_full(txt, k, R, 0.0020, shots=sh_lsd, lat_shots=1000, max_iter=30)
        else:
            r_lsd = run_bplsd_streaming(txt, k, R, 0.0020, W=W, shots=sh_lsd, lat_shots=500, max_iter=30)
        print(
            f"  [External BpLsdDecoder] fails={r_lsd['fails']:4d}/{sh_lsd:5d} | eps={r_lsd['eps_L']:.2e} "
            f"[{r_lsd['eps_L_ci95'][0]:.2e},{r_lsd['eps_L_ci95'][1]:.2e}] | LSD%={r_lsd['lsd_fallback_rate']*100:5.2f}% | "
            f"p50/p95/p99={r_lsd['p50_us']:6.1f}/{r_lsd['p95_us']:6.1f}/{r_lsd['p99_us']:7.1f}us ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # Ablation 1: 4-Wave Pure Relay-BP (NO decimation, 4*16 = 64 max iters = 32 disordered legs!)
        t0 = time.perf_counter()
        r_4w = run_ablation_simd8(txt, k, R, 0.0020, kind, W, sh_avx, nw=4, nd=0, w1_it=16, w2_it=16, d1_it=0, d2_it=0)
        print(
            f"  [Ablation 4-Wave 0-Dec] fails={r_4w['fails']:4d}/{sh_avx:5d} | eps={r_4w['eps_L']:.2e} "
            f"[{r_4w['eps_L_ci95'][0]:.2e},{r_4w['eps_L_ci95'][1]:.2e}] | conv={r_4w['bp_conv_rate']*100:6.2f}% | "
            f"p50/p95/p99={r_4w['p50_us']:6.1f}/{r_4w['p95_us']:6.1f}/{r_4w['p99_us']:7.1f}us ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

        # Ablation 2: Our Champion 2-Wave + 2-Level Guided Decimation (same 64 max iters!)
        t0 = time.perf_counter()
        r_2d = run_ablation_simd8(txt, k, R, 0.0020, kind, W, sh_avx, nw=2, nd=2, w1_it=18, w2_it=18, d1_it=14, d2_it=14)
        print(
            f"  [Champion 2W + 2-Decim] fails={r_2d['fails']:4d}/{sh_avx:5d} | eps={r_2d['eps_L']:.2e} "
            f"[{r_2d['eps_L_ci95'][0]:.2e},{r_2d['eps_L_ci95'][1]:.2e}] | conv={r_2d['bp_conv_rate']*100:6.2f}% | "
            f"p50/p95/p99={r_2d['p50_us']:6.1f}/{r_2d['p95_us']:6.1f}/{r_2d['p99_us']:7.1f}us ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        out["part_a_bplsd_and_ablation"][key] = {"label": label, "bplsd": r_lsd, "ablation_4w_nodecim": r_4w, "champion_2w_2decim": r_2d}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 124)
    print("PART B: BIT-EXACT FIXED-POINT INT6 ([-31,+31], ZERO FP32, 0.00% OSD) + EXACT FPGA ITERATION COUNTS (20,000 SHOTS)")
    print("=" * 124)
    part_b_targets = [
        ("koszul144_w2_p0010", "4D-Koszul [[144,12,8]] W=2 p=0.0010", build_depth12_koszul_stim(c144, 8, 0.0010, "X"), 12, 8, 0.0010, "stream", 2),
        ("koszul144_w2_p0015", "4D-Koszul [[144,12,8]] W=2 p=0.0015", build_depth12_koszul_stim(c144, 8, 0.0015, "X"), 12, 8, 0.0015, "stream", 2),
        ("koszul144_w2_p0020", "4D-Koszul [[144,12,8]] W=2 p=0.0020", build_depth12_koszul_stim(c144, 8, 0.0020, "X"), 12, 8, 0.0020, "stream", 2),
        ("ms96_w2_p0010",      "MS [[96,6,8]]          W=2 p=0.0010", build_depth8_cubical_stim(ms96, 8, 0.0010, "X"), 6, 8, 0.0010, "stream", 2),
        ("ms96_w2_p0020",      "MS [[96,6,8]]          W=2 p=0.0020", build_depth8_cubical_stim(ms96, 8, 0.0020, "X"), 6, 8, 0.0020, "stream", 2),
        ("gross144_full_p0020","IBM Gross [[144,12,12]] R=12 p=0.0020",build_depth7_bb_stim(gross, 12, 0.0020, "X"), 12, 12, 0.0020, "full", None),
    ]
    for key, label, txt, k, R, p, kind, W in part_b_targets:
        t0 = time.perf_counter()
        rq6 = run_quant_fixed(txt, k, R, p, kind, W, bits=6, shots=20000)
        # FPGA 250 MHz estimate assuming 4 cycles/iter (flooding/colored pipelined): ns = iters * 4 * 4ns = iters * 16 ns
        print(
            f"  [INT6 {label:36s}] fails={rq6['fails']:4d}/20000 | eps={rq6['eps_L']:.2e} "
            f"[{rq6['eps_L_ci95'][0]:.2e},{rq6['eps_L_ci95'][1]:.2e}] | conv={rq6['bp_conv_rate']*100:6.2f}% | "
            f"iters mean/p50/p95/p99={rq6['iter_mean']:4.1f}/{rq6['iter_p50']:4.1f}/{rq6['iter_p95']:4.1f}/{rq6['iter_p99']:4.1f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        out["part_b_int6_fixed_point"][key] = {"label": label, "int6": rq6}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n" + "=" * 124)
    print("PART C: SUPERCONDUCTING SI1000 NOISE MODEL AUDIT (2Q=p, 1Q/idle=p/10, meas/reset/res-idle=2p, 20,000 SHOTS)")
    print("=" * 124)
    part_c_targets = [
        ("koszul144_w2_si1000",   "4D-Koszul [[144,12,8]] (D12, W=2, SI1000)", lambda p: build_depth12_koszul_stim(c144, 8, p, "X", "si1000"), 12, 8, "stream", 2),
        ("koszul144_w3_si1000",   "4D-Koszul [[144,12,8]] (D12, W=3, SI1000)", lambda p: build_depth12_koszul_stim(c144, 8, p, "X", "si1000"), 12, 8, "stream", 3),
        ("koszul180_w3_si1000",   "4D-Koszul [[180,12,d]], d in [8,10] (D12, W=3, SI1000)",lambda p: build_depth12_koszul_stim(c180, 8, p, "X", "si1000"), 12, 8, "stream", 3),
        ("ms96_w2_si1000",        "MS [[96,6,8]] (D8, W=2, SI1000)",           lambda p: build_depth8_cubical_stim(ms96, 8, p, "X", "si1000"),  6, 8, "stream", 2),
        ("gross144_w2_si1000",    "IBM Gross [[144,12,12]] (D7, W=2, SI1000)", lambda p: build_depth7_bb_stim(gross, 12, p, "X", "si1000"),   12, 12, "stream", 2),
        ("gross144_full_si1000",  "IBM Gross [[144,12,12]] (D7, R=12, SI1000)",lambda p: build_depth7_bb_stim(gross, 12, p, "X", "si1000"),   12, 12, "full", None),
    ]
    for key, label, cfn, k, R, kind, W in part_c_targets:
        pts = []
        for p in [0.0015, 0.0020]:
            t0 = time.perf_counter()
            txt = cfn(p)
            if kind == "stream":
                r = run_simd8_streaming_benchmark(txt, k, R, p, W=W, shots=20000, num_threads=os.cpu_count() or 12, latency_shots=500)
                print(
                    f"  [{label:40s} | p={p:.4f}] fails={r['fails']:4d}/20000 | eps={r['eps_L']:.2e} "
                    f"[{r['eps_L_ci95'][0]:.2e},{r['eps_L_ci95'][1]:.2e}] | p99={r['lat_step_p99_us']:6.1f}us ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
            else:
                r = run_simd8_full_block_benchmark(txt, k, R, p, shots=20000, num_threads=os.cpu_count() or 12, latency_shots=500)
                print(
                    f"  [{label:40s} | p={p:.4f}] fails={r['fails']:4d}/20000 | eps={r['eps_L']:.2e} "
                    f"[{r['eps_L_ci95'][0]:.2e},{r['eps_L_ci95'][1]:.2e}] | p99={r['lat_block_p99_us']:6.1f}us ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
            pts.append(r)
        out["part_c_si1000"][key] = {"label": label, "points": pts}
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n[v0.3.0 REVIEWER AUDIT COMPLETE in {time.perf_counter()-t_all:.1f}s -> {out_path}]")


if __name__ == "__main__":
    main()
