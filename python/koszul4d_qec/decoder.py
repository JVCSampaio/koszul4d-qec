"""
Python interface to the C++20 128-bit exact distance certifier, multi-threaded
Zero-OSD / Hybrid Relay-BP decoder, exact Wilson confidence intervals, and
gate-level streaming sliding-window runner (with contention-free p50/p95/p99 latency
and exact single-worker RAM measurement).
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import stim

from ._native import get_native_lib
from .circuits import extract_sector_dem_with_rounds


def sparse_xor_accum(E: np.ndarray, M_rows_x_cols: np.ndarray, out: np.ndarray) -> None:
    """In-place GF(2) update: out ^= (E @ M_rows_x_cols.T) & 1 via C++20 sparse column lists."""
    lib = get_native_lib()
    E_c = np.ascontiguousarray(E.astype(np.uint8) & 1)
    B, n_cols = E_c.shape
    n_rows = M_rows_x_cols.shape[0]
    assert M_rows_x_cols.shape[1] == n_cols and out.shape == (B, n_rows)
    assert out.flags.c_contiguous and out.dtype == np.uint8, "out must be C-contiguous uint8!"
    # Build CSC column offsets & row indices of M_rows_x_cols (n_rows x n_cols)
    rows_nz, cols_nz = np.nonzero(M_rows_x_cols)
    order = np.argsort(cols_nz, kind="stable")
    cols_s = cols_nz[order]
    rows_s = rows_nz[order].astype(np.int32)
    counts = np.bincount(cols_s, minlength=n_cols)
    col_off = np.zeros(n_cols + 1, dtype=np.int32)
    np.cumsum(counts, out=col_off[1:])
    lib.k4d_sparse_xor_matmul(
        B,
        n_cols,
        n_rows,
        E_c.ctypes.data,
        col_off.ctypes.data,
        rows_s.ctypes.data if rows_s.size else 0,
        out.ctypes.data,
    )


def wilson_ci(fails: int, shots: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Exact Wilson 95% confidence interval (p_hat, lo, hi) for a binomial proportion."""
    if shots <= 0:
        return 0.0, 0.0, 1.0
    p = fails / shots
    z2 = z * z
    denom = 1.0 + z2 / shots
    center = (p + z2 / (2.0 * shots)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * shots)) / shots)
    return p, max(0.0, center - half), min(1.0, center + half)


def per_qubit_round_rate(pL: float, k: int, R: int) -> float:
    """Convert block logical error probability p_L over k logical qubits and R rounds into eps_L/(q*rnd)."""
    if pL <= 0.0:
        return 0.0
    if pL >= 1.0:
        return 1.0
    return 1.0 - (1.0 - pL) ** (1.0 / (k * R))


def certify_exact_distance_128(
    H_ind: np.ndarray,
    L: np.ndarray,
    max_w: int = 7,
    orbit_reps: Optional[list[int]] = None,
) -> dict:
    """
    Exact C++20 128-bit MITM minimum-distance certifier (zero ISD heuristics).
    Supports m <= 128 independent checks, k <= 32 logicals, n <= 256 qubits, max_w <= 7.
    Returns {'found_w': int (0 if d > max_w), 'witness': list[int], 'elapsed_ms': float}.
    """
    lib = get_native_lib()
    H_c = np.ascontiguousarray(H_ind.astype(np.uint8) & 1)
    L_c = np.ascontiguousarray(L.astype(np.uint8) & 1)
    m, n = H_c.shape
    k = L_c.shape[0]
    if orbit_reps is not None and len(orbit_reps) > 0:
        reps_arr = np.ascontiguousarray(np.array(orbit_reps, dtype=np.int32))
        reps_ptr = reps_arr.ctypes.data
        n_reps = len(orbit_reps)
    else:
        reps_arr = None
        reps_ptr = 0
        n_reps = 0
    wit = np.zeros(8, dtype=np.int32)
    t0 = time.perf_counter()
    w = int(
        lib.k4d_cert128_mitm(
            m,
            n,
            k,
            H_c.ctypes.data,
            L_c.ctypes.data,
            int(max_w),
            reps_ptr,
            n_reps,
            wit.ctypes.data,
        )
    )
    dt_ms = (time.perf_counter() - t0) * 1e3
    if w < 0:
        raise ValueError(f"cert128 rejected parameters: m={m}, n={n}, k={k}, max_w={max_w}")
    return {
        "found_w": w,
        "certified_lower_bound": w if w > 0 else max_w + 1,
        "witness": wit[:w].tolist() if w > 0 else [],
        "elapsed_ms": dt_ms,
    }


class RelayBpOsdDecoder:
    """C++20 Zero-OSD / Hybrid Disordered-Memory Relay-BP + Bit-Packed OSD-0 Decoder."""

    def __init__(
        self,
        H: np.ndarray,
        pre_iter: int = 20,
        num_legs: int = 20,
        leg_iter: int = 25,
        stop_nconv: int = 2,
        use_osd_fallback: bool = False,
        alpha: float = 0.625,
        gamma0: float = 0.10,
        gamma_lo: float = -0.24,
        gamma_hi: float = 0.66,
    ):
        self._lib = get_native_lib()
        self.H = np.ascontiguousarray(H.astype(np.uint8) & 1)
        self.m, self.n = self.H.shape
        self.use_osd_fallback = bool(use_osd_fallback)
        self._ptr = self._lib.k4d_decoder_create(
            self.m,
            self.n,
            self.H.ctypes.data,
            int(pre_iter),
            int(num_legs),
            int(leg_iter),
            int(stop_nconv),
            1 if use_osd_fallback else 0,
            float(alpha),
            float(gamma0),
            float(gamma_lo),
            float(gamma_hi),
        )
        if not self._ptr:
            raise RuntimeError("Failed to allocate native RelayBpOsdDecoder")

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.k4d_decoder_memory_bytes(self._ptr))

    @property
    def memory_kb(self) -> float:
        return self.memory_bytes / 1024.0

    def decode_batch(
        self,
        syndromes: np.ndarray,
        p_scalar: float = 0.01,
        llr_vec: Optional[np.ndarray] = None,
        num_threads: int = 1,
        measure_latencies: bool = False,
    ) -> dict:
        syns_c = np.ascontiguousarray(syndromes.astype(np.uint8) & 1)
        B = syns_c.shape[0]
        e_hats = np.zeros((B, self.n), dtype=np.uint8)
        llr_sc = float(math.log((1.0 - p_scalar) / max(p_scalar, 1e-12)))
        if llr_vec is not None:
            lv = np.ascontiguousarray(llr_vec.astype(np.float32))
            lv_ptr = lv.ctypes.data
        else:
            lv = None
            lv_ptr = 0

        lat_arr = np.zeros(B, dtype=np.float32) if measure_latencies else None
        lat_ptr = lat_arr.ctypes.data if lat_arr is not None else 0

        t0 = time.perf_counter()
        conv = int(
            self._lib.k4d_decode_batch(
                self._ptr,
                B,
                syns_c.ctypes.data,
                llr_sc,
                lv_ptr,
                e_hats.ctypes.data,
                int(num_threads),
                lat_ptr,
            )
        )
        wall_s = time.perf_counter() - t0
        out = {
            "e_hat": e_hats,
            "bp_converged": conv,
            "bp_convergence_rate": conv / max(B, 1),
            "osd_fallback_rate": (B - conv) / max(B, 1) if self.use_osd_fallback else 0.0,
            "wall_us_per_shot": (wall_s / max(B, 1)) * 1e6,
            "memory_kb": self.memory_kb,
        }
        if lat_arr is not None:
            out["latencies_us"] = lat_arr
            out["lat_mean_us"] = float(np.mean(lat_arr))
            out["lat_p50_us"] = float(np.percentile(lat_arr, 50))
            out["lat_p95_us"] = float(np.percentile(lat_arr, 95))
            out["lat_p99_us"] = float(np.percentile(lat_arr, 99))
        return out

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.k4d_decoder_destroy(self._ptr)
            self._ptr = None


def has_avx2_simd() -> bool:
    """Return True if the native library was compiled with AVX2 hardware SIMD."""
    return bool(get_native_lib().k4d_has_avx2())


class Simd8RelayDecimDecoder:
    """
    8-Lane Parallel-Ensemble Zero-OSD Relay-BP + 2-Level Guided BP-Decimation Decoder.
    Executes 8 disordered-memory BP decoders simultaneously in AVX2 (__m256) registers
    (with portable auto-vectorized fallback on ARM64/non-AVX2), 0% OSD matrix inversion,
    and bounded deterministic tail latency.
    """

    def __init__(
        self,
        H: np.ndarray,
        wave1_iter: int = 18,
        wave2_iter: int = 18,
        decim1_iter: int = 14,
        decim2_iter: int = 14,
        num_waves: int = 2,
        num_decim_rounds: int = 2,
    ):
        self._lib = get_native_lib()
        self.H = np.ascontiguousarray(H.astype(np.uint8) & 1)
        self.m, self.n = self.H.shape
        self._ptr = self._lib.k4d_simd8_create(
            self.m,
            self.n,
            self.H.ctypes.data,
            int(wave1_iter),
            int(wave2_iter),
            int(decim1_iter),
            int(decim2_iter),
            int(num_waves),
            int(num_decim_rounds),
        )
        if not self._ptr:
            raise RuntimeError("Failed to allocate native Simd8RelayDecimDecoder")

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.k4d_simd8_memory_bytes(self._ptr))

    @property
    def memory_kb(self) -> float:
        return self.memory_bytes / 1024.0

    def decode_batch(
        self,
        syndromes: np.ndarray,
        p_scalar: float = 0.01,
        llr_vec: Optional[np.ndarray] = None,
        num_threads: int = 1,
        measure_latencies: bool = False,
    ) -> dict:
        syns_c = np.ascontiguousarray(syndromes.astype(np.uint8) & 1)
        B = syns_c.shape[0]
        e_hats = np.zeros((B, self.n), dtype=np.uint8)
        llr_sc = float(math.log((1.0 - p_scalar) / max(p_scalar, 1e-12)))
        if llr_vec is not None:
            lv = np.ascontiguousarray(llr_vec.astype(np.float32))
            lv_ptr = lv.ctypes.data
        else:
            lv = None
            lv_ptr = 0
        lat_arr = np.zeros(B, dtype=np.float32) if measure_latencies else None
        lat_ptr = lat_arr.ctypes.data if lat_arr is not None else 0

        t0 = time.perf_counter()
        conv = int(
            self._lib.k4d_simd8_decode_batch(
                self._ptr,
                B,
                syns_c.ctypes.data,
                llr_sc,
                lv_ptr,
                e_hats.ctypes.data,
                int(num_threads),
                lat_ptr,
            )
        )
        wall_s = time.perf_counter() - t0
        out = {
            "e_hat": e_hats,
            "bp_converged": conv,
            "bp_convergence_rate": conv / max(B, 1),
            "osd_fallback_rate": 0.0,
            "wall_us_per_shot": (wall_s / max(B, 1)) * 1e6,
            "memory_kb": self.memory_kb,
        }
        if lat_arr is not None:
            out["latencies_us"] = lat_arr
            out["lat_mean_us"] = float(np.mean(lat_arr))
            out["lat_p50_us"] = float(np.percentile(lat_arr, 50))
            out["lat_p95_us"] = float(np.percentile(lat_arr, 95))
            out["lat_p99_us"] = float(np.percentile(lat_arr, 99))
            out["lat_p999_us"] = float(np.percentile(lat_arr, 99.9))
        return out

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.k4d_simd8_destroy(self._ptr)
            self._ptr = None


class QuantFixedRelayDecimDecoder:
    """
    Bit-exact Fixed-Point INT6 ([-31, +31]) or INT8 ([-127, +127]) RTL Behavioral Model
    of the 8-Lane Parallel-Ensemble + 2-Level Guided BP-Decimation Zero-OSD decoder.
    Uses zero FP32 operations in the inner loop (shift-add alpha = a/8 and gamma = g/16)
    and reports exact iteration counts per decode for hardware clock-cycle budgeting.
    """

    def __init__(
        self,
        H: np.ndarray,
        bits: int = 6,
        wave1_iter: int = 18,
        wave2_iter: int = 18,
        decim1_iter: int = 14,
        decim2_iter: int = 14,
        num_waves: int = 2,
        num_decim_rounds: int = 2,
    ):
        self._lib = get_native_lib()
        self.H = np.ascontiguousarray(H.astype(np.uint8) & 1)
        self.m, self.n = self.H.shape
        self.bits = int(bits)
        self._ptr = self._lib.k4d_quant_create(
            self.m,
            self.n,
            self.H.ctypes.data,
            int(wave1_iter),
            int(wave2_iter),
            int(decim1_iter),
            int(decim2_iter),
            int(num_waves),
            int(num_decim_rounds),
            int(bits),
        )
        if not self._ptr:
            raise RuntimeError("Failed to allocate QuantFixedRelayDecimDecoder")

    def decode_batch(
        self,
        syndromes: np.ndarray,
        p_scalar: float = 0.01,
        llr_vec: Optional[np.ndarray] = None,
        num_threads: int = 1,
    ) -> dict:
        syns_c = np.ascontiguousarray(syndromes.astype(np.uint8) & 1)
        B = syns_c.shape[0]
        e_hats = np.zeros((B, self.n), dtype=np.uint8)
        iters = np.zeros(B, dtype=np.int32)
        llr_sc = float(math.log((1.0 - p_scalar) / max(p_scalar, 1e-12)))
        if llr_vec is not None:
            lv = np.ascontiguousarray(llr_vec.astype(np.float32))
            lv_ptr = lv.ctypes.data
        else:
            lv = None
            lv_ptr = 0
        conv = int(
            self._lib.k4d_quant_decode_batch(
                self._ptr, B, syns_c.ctypes.data, llr_sc, lv_ptr, e_hats.ctypes.data, int(num_threads), iters.ctypes.data
            )
        )
        return {
            "e_hat": e_hats,
            "bp_converged": conv,
            "bp_convergence_rate": conv / max(B, 1),
            "osd_fallback_rate": 0.0,
            "iters": iters,
            "iter_mean": float(np.mean(iters)),
            "iter_p50": float(np.percentile(iters, 50)),
            "iter_p95": float(np.percentile(iters, 95)),
            "iter_p99": float(np.percentile(iters, 99)),
        }

    def __del__(self):
        if getattr(self, "_ptr", None):
            self._lib.k4d_quant_destroy(self._ptr)
            self._ptr = None


def run_simd8_full_block_benchmark(
    circ_txt: str,
    k: int,
    R: int,
    p_circ: float,
    shots: int = 50000,
    num_threads: int = 12,
    latency_shots: int = 1000,
    seed: int = 2026,
    wave1_iter: int = 20,
    wave2_iter: int = 20,
    decim1_iter: int = 16,
    decim2_iter: int = 16,
) -> dict:
    """Full-block 100% Zero-OSD benchmark using Simd8RelayDecimDecoder."""
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, _ = extract_sector_dem_with_rounds(dem, sector_axis=0)
    llr_vec = np.log((1.0 - p_dem) / np.clip(p_dem, 1e-12, 0.499999)).astype(np.float32)

    dets, obs = c.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    syns = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)

    dec = Simd8RelayDecimDecoder(
        H_dem, wave1_iter=wave1_iter, wave2_iter=wave2_iter, decim1_iter=decim1_iter, decim2_iter=decim2_iter
    )
    res_mt = dec.decode_batch(syns, p_scalar=p_circ, llr_vec=llr_vec, num_threads=num_threads, measure_latencies=False)
    pred_obs = np.zeros((shots, k), dtype=np.uint8)
    sparse_xor_accum(res_mt["e_hat"], L_dem, pred_obs)
    fails = int(np.sum(np.any(pred_obs != obs_u8, axis=1)))
    pL, pL_lo, pL_hi = wilson_ci(fails, shots)

    n_lat = min(latency_shots, shots)
    res_lat = dec.decode_batch(syns[:n_lat], p_scalar=p_circ, llr_vec=llr_vec, num_threads=1, measure_latencies=True)
    return {
        "mode": f"full_block_R{R}_simd8_zero_osd",
        "k": k,
        "R": R,
        "p_circ": p_circ,
        "shots": shots,
        "fails": fails,
        "p_L": pL,
        "p_L_ci95": [pL_lo, pL_hi],
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(pL_lo, k, R), per_qubit_round_rate(pL_hi, k, R)],
        "dem_shape": [int(H_dem.shape[0]), int(H_dem.shape[1])],
        "bp_convergence_rate": res_mt["bp_convergence_rate"],
        "osd_fallback_rate": 0.0,
        "memory_kb": dec.memory_kb,
        "lat_block_mean_us": res_lat["lat_mean_us"],
        "lat_block_p50_us": res_lat["lat_p50_us"],
        "lat_block_p95_us": res_lat["lat_p95_us"],
        "lat_block_p99_us": res_lat["lat_p99_us"],
        "lat_block_p999_us": res_lat["lat_p999_us"],
    }


def run_simd8_streaming_benchmark(
    circ_txt: str,
    k: int,
    R: int,
    p_circ: float,
    W: int = 2,
    shots: int = 50000,
    num_threads: int = 12,
    latency_shots: int = 1000,
    seed: int = 2026,
    merge_buffer: bool = True,
    wave1_iter: int = 18,
    wave2_iter: int = 18,
    decim1_iter: int = 14,
    decim2_iter: int = 14,
) -> dict:
    """
    Real-time streaming sliding-window benchmark (window W, stride 1) using
    Buffer-Column Merging + Simd8RelayDecimDecoder (100% Zero-OSD, bounded p99/p99.9).
    """
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, det_rounds = extract_sector_dem_with_rounds(dem, sector_axis=0)
    dets, obs = c.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    syn_cur = np.ascontiguousarray(dets[:, det_idx].astype(np.uint8))
    obs_u8 = obs.astype(np.uint8)

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)

    n_steps = R - W + 2
    pred_obs = np.zeros((shots, k), dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)
    conv_list: list[float] = []
    mem_kbs: list[float] = []
    win_shapes: list[list[int]] = []
    all_step_lats: list[np.ndarray] = []
    n_lat = min(latency_shots, shots)

    for r in range(n_steps):
        is_last = r == n_steps - 1
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        comm_mask = np.ones(len(win_cols), dtype=bool) if is_last else (col_min_r[win_cols] == r)
        H_raw = H_dem[np.ix_(win_dets, win_cols)]
        p_raw = p_dem[win_cols]

        if merge_buffer and not is_last:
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
            comm_local = np.arange(len(comm_idx))
            comm_global = win_cols[comm_idx]
        else:
            H_win = H_raw
            p_win = p_raw
            comm_local = np.nonzero(comm_mask)[0]
            comm_global = win_cols[comm_local]

        win_shapes.append([int(H_win.shape[0]), int(H_win.shape[1])])
        llr_win = np.log((1.0 - p_win) / np.clip(p_win, 1e-12, 0.499999)).astype(np.float32)

        dec = Simd8RelayDecimDecoder(
            H_win, wave1_iter=wave1_iter, wave2_iter=wave2_iter, decim1_iter=decim1_iter, decim2_iter=decim2_iter
        )
        mem_kbs.append(dec.memory_kb)
        syn_w = np.ascontiguousarray(syn_cur[:, win_dets])

        res_mt = dec.decode_batch(syn_w, p_scalar=p_circ, llr_vec=llr_win, num_threads=num_threads, measure_latencies=False)
        conv_list.append(res_mt["bp_convergence_rate"])

        res_lat = dec.decode_batch(syn_w[:n_lat], p_scalar=p_circ, llr_vec=llr_win, num_threads=1, measure_latencies=True)
        all_step_lats.append(res_lat["latencies_us"])

        committed[comm_global] = True
        e_comm = np.ascontiguousarray(res_mt["e_hat"][:, comm_local])
        sparse_xor_accum(e_comm, H_dem[:, comm_global], syn_cur)
        sparse_xor_accum(e_comm, L_dem[:, comm_global], pred_obs)

    fails = int(np.sum(np.any(pred_obs != obs_u8, axis=1)))
    pL, pL_lo, pL_hi = wilson_ci(fails, shots)
    flat_lats = np.concatenate(all_step_lats)
    steady_shape = win_shapes[1] if len(win_shapes) > 1 else win_shapes[0]
    return {
        "mode": f"streaming_W{W}_R{R}_simd8_zero_osd",
        "k": k,
        "R": R,
        "W": W,
        "p_circ": p_circ,
        "shots": shots,
        "fails": fails,
        "p_L": pL,
        "p_L_ci95": [pL_lo, pL_hi],
        "eps_L": per_qubit_round_rate(pL, k, R),
        "eps_L_ci95": [per_qubit_round_rate(pL_lo, k, R), per_qubit_round_rate(pL_hi, k, R)],
        "window_shape_steady": steady_shape,
        "window_shape_max": [max(s[0] for s in win_shapes), max(s[1] for s in win_shapes)],
        "bp_convergence_rate": float(np.mean(conv_list)),
        "osd_fallback_rate": 0.0,
        "memory_kb_max": float(max(mem_kbs)),
        "memory_kb_steady": float(mem_kbs[1] if len(mem_kbs) > 1 else mem_kbs[0]),
        "lat_step_mean_us": float(np.mean(flat_lats)),
        "lat_step_p50_us": float(np.percentile(flat_lats, 50)),
        "lat_step_p95_us": float(np.percentile(flat_lats, 95)),
        "lat_step_p99_us": float(np.percentile(flat_lats, 99)),
        "lat_step_p999_us": float(np.percentile(flat_lats, 99.9)),
    }


def run_full_block_stim_benchmark(
    circ_txt: str,
    k: int,
    R: int,
    p_circ: float,
    shots: int = 50000,
    use_osd_fallback: bool = True,
    num_threads: int = 12,
    latency_shots: int = 2000,
    seed: int = 2026,
    pre_iter: int = 20,
    num_legs: int = 20,
    leg_iter: int = 25,
) -> dict:
    """
    Run full-block DEM decoding on a live Stim circuit:
      1. Multi-threaded high-statistics logical error rate (`shots` shots) with exact 95% Wilson CI.
      2. Separate single-threaded (`num_threads=1`) contention-free per-shot latency profile (`p50/p95/p99` us)
         and exact single-worker decoder RAM footprint (KB).
    """
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, _ = extract_sector_dem_with_rounds(dem, sector_axis=0)
    llr_vec = np.log((1.0 - p_dem) / np.clip(p_dem, 1e-12, 0.499999)).astype(np.float32)

    dets, obs = c.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    syns = dets[:, det_idx].astype(np.uint8)
    obs_u8 = obs.astype(np.uint8)

    dec = RelayBpOsdDecoder(
        H_dem,
        pre_iter=pre_iter,
        num_legs=num_legs,
        leg_iter=leg_iter,
        stop_nconv=2,
        use_osd_fallback=use_osd_fallback,
    )
    res_mt = dec.decode_batch(syns, p_scalar=p_circ, llr_vec=llr_vec, num_threads=num_threads, measure_latencies=False)
    e_hat = res_mt["e_hat"]
    pred_obs = np.zeros((shots, k), dtype=np.uint8)
    sparse_xor_accum(e_hat, L_dem, pred_obs)
    fails = int(np.sum(np.any(pred_obs != obs_u8, axis=1)))
    pL, pL_lo, pL_hi = wilson_ci(fails, shots)
    eps = per_qubit_round_rate(pL, k, R)
    eps_lo = per_qubit_round_rate(pL_lo, k, R)
    eps_hi = per_qubit_round_rate(pL_hi, k, R)

    # Single-thread contention-free latency profile
    n_lat = min(latency_shots, shots)
    res_lat = dec.decode_batch(
        syns[:n_lat], p_scalar=p_circ, llr_vec=llr_vec, num_threads=1, measure_latencies=True
    )
    return {
        "mode": f"full_block_R{R}_{'hybrid_osd' if use_osd_fallback else 'zero_osd'}",
        "k": k,
        "R": R,
        "p_circ": p_circ,
        "shots": shots,
        "fails": fails,
        "p_L": pL,
        "p_L_ci95": [pL_lo, pL_hi],
        "eps_L": eps,
        "eps_L_ci95": [eps_lo, eps_hi],
        "dem_shape": [int(H_dem.shape[0]), int(H_dem.shape[1])],
        "bp_convergence_rate": res_mt["bp_convergence_rate"],
        "osd_fallback_rate": res_mt["osd_fallback_rate"],
        "memory_kb": dec.memory_kb,
        "lat_block_mean_us": res_lat["lat_mean_us"],
        "lat_block_p50_us": res_lat["lat_p50_us"],
        "lat_block_p95_us": res_lat["lat_p95_us"],
        "lat_block_p99_us": res_lat["lat_p99_us"],
        "lat_per_round_mean_us": res_lat["lat_mean_us"] / R,
        "lat_per_round_p50_us": res_lat["lat_p50_us"] / R,
        "lat_per_round_p95_us": res_lat["lat_p95_us"] / R,
        "lat_per_round_p99_us": res_lat["lat_p99_us"] / R,
    }


def run_streaming_sliding_window_benchmark(
    circ_txt: str,
    k: int,
    R: int,
    p_circ: float,
    W: int = 2,
    shots: int = 50000,
    use_osd_fallback: bool = False,
    num_threads: int = 12,
    latency_shots: int = 2000,
    seed: int = 2026,
    pre_iter: int = 20,
    num_legs: int = 20,
    leg_iter: int = 25,
) -> dict:
    """
    Exact gate-level streaming sliding-window decoder (window W rounds, stride 1 round) on live Stim!
    At step r = 0 .. R - W + 1:
      - Window detectors cover rounds [r, r + W - 1] (final step includes readout round R).
      - Decodes ONLY the local window H_win with C++20 Zero-OSD (or Hybrid) Relay-BP.
      - Commits faults originating in round r (all remaining faults on final window),
        updates future residual syndromes, and accumulates logical flips.
    Reports BOTH high-statistics logical error rate (exact 95% Wilson CI) AND exact
    single-thread per-window-step p50/p95/p99 latency + max window RAM footprint (KB).
    """
    c = stim.Circuit(circ_txt)
    dem = c.detector_error_model(decompose_errors=False)
    H_dem, L_dem, p_dem, det_idx, det_rounds = extract_sector_dem_with_rounds(dem, sector_axis=0)
    llr_all = np.log((1.0 - p_dem) / np.clip(p_dem, 1e-12, 0.499999)).astype(np.float32)

    dets, obs = c.compile_detector_sampler(seed=seed).sample(shots=shots, separate_observables=True)
    syn_full = dets[:, det_idx].astype(np.uint8)
    obs_u8 = obs.astype(np.uint8)

    n_det, n_faults = H_dem.shape
    col_min_r = np.array([int(np.min(det_rounds[H_dem[:, j] == 1])) for j in range(n_faults)], dtype=np.int32)

    n_steps = R - W + 2
    syn_cur = syn_full.copy()
    pred_obs = np.zeros((shots, k), dtype=np.uint8)
    committed = np.zeros(n_faults, dtype=bool)

    conv_list: list[float] = []
    osd_list: list[float] = []
    mem_kbs: list[float] = []
    win_shapes: list[list[int]] = []

    # Collect contention-free single-thread per-step latencies across the first `latency_shots` shots
    n_lat = min(latency_shots, shots)
    all_step_lats: list[np.ndarray] = []

    for r in range(n_steps):
        is_last = r == n_steps - 1
        r_end = R if is_last else (r + W - 1)
        win_dets = np.nonzero((det_rounds >= r) & (det_rounds <= r_end))[0]
        touch = np.any(H_dem[win_dets, :] == 1, axis=0) & (~committed)
        win_cols = np.nonzero(touch)[0]
        H_win = H_dem[np.ix_(win_dets, win_cols)]
        llr_win = llr_all[win_cols]
        win_shapes.append([int(H_win.shape[0]), int(H_win.shape[1])])

        dec = RelayBpOsdDecoder(
            H_win,
            pre_iter=pre_iter,
            num_legs=num_legs,
            leg_iter=leg_iter,
            stop_nconv=2,
            use_osd_fallback=use_osd_fallback,
        )
        mem_kbs.append(dec.memory_kb)

        # High-statistics multi-threaded decode for error rate
        res_mt = dec.decode_batch(
            syn_cur[:, win_dets],
            p_scalar=p_circ,
            llr_vec=llr_win,
            num_threads=num_threads,
            measure_latencies=False,
        )
        conv_list.append(res_mt["bp_convergence_rate"])
        osd_list.append(res_mt["osd_fallback_rate"])

        # Contention-free single-thread latency on the exact same residual window syndromes
        res_lat = dec.decode_batch(
            syn_cur[:n_lat, win_dets],
            p_scalar=p_circ,
            llr_vec=llr_win,
            num_threads=1,
            measure_latencies=True,
        )
        all_step_lats.append(res_lat["latencies_us"])

        e_win = res_mt["e_hat"]
        if is_last:
            comm_local = np.arange(len(win_cols))
        else:
            comm_local = np.nonzero(col_min_r[win_cols] == r)[0]
        comm_global = win_cols[comm_local]
        committed[comm_global] = True

        e_comm = np.ascontiguousarray(e_win[:, comm_local])
        sparse_xor_accum(e_comm, H_dem[:, comm_global], syn_cur)
        sparse_xor_accum(e_comm, L_dem[:, comm_global], pred_obs)

    fails = int(np.sum(np.any(pred_obs != obs_u8, axis=1)))
    pL, pL_lo, pL_hi = wilson_ci(fails, shots)
    eps = per_qubit_round_rate(pL, k, R)
    eps_lo = per_qubit_round_rate(pL_lo, k, R)
    eps_hi = per_qubit_round_rate(pL_hi, k, R)

    flat_lats = np.concatenate(all_step_lats)
    # Typical steady-state interior window (step 1 if available)
    steady_shape = win_shapes[1] if len(win_shapes) > 1 else win_shapes[0]
    return {
        "mode": f"streaming_W{W}_R{R}_{'hybrid_osd' if use_osd_fallback else 'zero_osd'}",
        "k": k,
        "R": R,
        "W": W,
        "p_circ": p_circ,
        "shots": shots,
        "fails": fails,
        "p_L": pL,
        "p_L_ci95": [pL_lo, pL_hi],
        "eps_L": eps,
        "eps_L_ci95": [eps_lo, eps_hi],
        "window_shape_steady": steady_shape,
        "window_shape_max": [max(s[0] for s in win_shapes), max(s[1] for s in win_shapes)],
        "bp_convergence_rate": float(np.mean(conv_list)),
        "osd_fallback_rate": float(np.mean(osd_list)),
        "memory_kb_max": float(max(mem_kbs)),
        "memory_kb_steady": float(mem_kbs[1] if len(mem_kbs) > 1 else mem_kbs[0]),
        "lat_step_mean_us": float(np.mean(flat_lats)),
        "lat_step_p50_us": float(np.percentile(flat_lats, 50)),
        "lat_step_p95_us": float(np.percentile(flat_lats, 95)),
        "lat_step_p99_us": float(np.percentile(flat_lats, 99)),
    }
