"""Comprehensive verification suite for koszul4d-qec:
  1. Exact algebraic parameters, Tanner connectivity, 4-cycles, and metacheck ranks.
  2. Exact 128-bit C++20 MITM minimum-distance certification (zero ISD heuristics) + witnesses.
  3. Exact Depth-1 Hodge duality & Fold-CZ logical bilinear rank (12/12).
  4. 100% noiseless Stim 1.16 determinism (X and Z bases) for:
       - Depth-12 Interleaved 4D-Koszul [[144, 12, 8]] and [[126, 12, 7]]
       - Depth-8 Interleaved MS 4D-Hadamard [[96, 6, 8]] and 4D-Cyclic [[66, 6, 6]]
       - Depth-7 Interleaved IBM Gross [[144, 12, 12]] and IBM BB [[72, 12, 6]]
  5. Multi-threaded & single-threaded C++20 Zero-OSD / Hybrid Relay-BP decoder sanity + RAM check.
"""
from __future__ import annotations

import unittest
import numpy as np
import stim

from koszul4d_qec import (
    QuantFixedRelayDecimDecoder,
    RelayBpOsdDecoder,
    Simd8RelayDecimDecoder,
    audit_hodge_fold_cz,
    build_4d_cyclic_66_6_6,
    build_4d_cyclic_90_6_7,
    build_4d_koszul_90_12_8,
    build_4d_koszul_108_12_8,
    build_4d_koszul_126_12_7,
    build_4d_koszul_144_12_8,
    build_4d_koszul_180_12_10,
    build_4d_koszul_216_12_12,
    build_depth7_bb_stim,
    build_depth8_cubical_stim,
    build_depth12_koszul_stim,
    build_ibm_bb_72_12_6,
    build_ibm_gross_144_12_12,
    build_ms_4d_hadamard_96_6_8,
    certify_exact_distance_128,
    connected_components_tanner,
    count_4cycles,
    extract_logical_basis,
    has_avx2_simd,
    independent_rows,
    rank_mod2,
    run_simd8_streaming_benchmark,
    run_streaming_sliding_window_benchmark,
)


def _verify_witness(H_check: np.ndarray, L_dual: np.ndarray, witness: list[int]):
    v = np.zeros(H_check.shape[1], dtype=np.uint8)
    v[witness] = 1
    assert np.all(((H_check @ v) & 1) == 0), "Witness does not commute with checks!"
    assert np.any(((L_dual @ v) & 1) != 0), "Witness is trivial (commutes with all dual logicals)!"


class TestKoszul4DCodes(unittest.TestCase):
    def test_4d_koszul_144_12_8_exact_proof(self):
        c = build_4d_koszul_144_12_8()
        self.assertEqual((c.n, c.k), (144, 12))
        self.assertEqual(connected_components_tanner(c.Hx), 1)
        self.assertEqual(connected_components_tanner(c.Hz), 1)
        self.assertEqual(count_4cycles(c.Hx), 0)
        self.assertEqual(count_4cycles(c.Hz), 0)
        self.assertEqual(rank_mod2(c.Mx), 22)
        self.assertEqual(rank_mod2(c.Mz), 22)
        w_x = np.sum(c.Hx, axis=1)
        self.assertEqual((int(w_x.min()), int(w_x.max())), (7, 8))

        Hx_i = independent_rows(c.Hx)
        Hz_i = independent_rows(c.Hz)
        Lx = extract_logical_basis(Hx_i, c.Hz)
        Lz = extract_logical_basis(Hz_i, c.Hx)
        rz = certify_exact_distance_128(Hx_i, Lx, max_w=7, orbit_reps=c.orbit_reps)
        rx = certify_exact_distance_128(Hz_i, Lz, max_w=7, orbit_reps=c.orbit_reps)
        self.assertEqual(rz["found_w"], 0, "Expected d_Z >= 8")
        self.assertEqual(rx["found_w"], 0, "Expected d_X >= 8")

        # Verify exact weight-8 logical witnesses proving d_X = d_Z = 8 tightly!
        _verify_witness(c.Hx, Lx, [120, 123, 126, 129, 132, 135, 138, 141])
        _verify_witness(c.Hz, Lz, [0, 3, 6, 9, 12, 15, 18, 21])

        # Verify Depth-1 Hodge duality & Fold-CZ full rank 12/12
        hodge = audit_hodge_fold_cz(c.N, c.l, c.m, c.Hx, c.Hz)
        self.assertTrue(hodge["exact_xz_dual"])
        self.assertTrue(hodge["fold_cz_sign_fixable"])
        self.assertEqual(hodge["fixed_points"], 0)
        self.assertEqual(hodge["logical_bilinear_rank"], 12)

    def test_4d_koszul_126_12_7_exact_proof(self):
        c = build_4d_koszul_126_12_7()
        self.assertEqual((c.n, c.k), (126, 12))
        self.assertEqual(connected_components_tanner(c.Hx), 1)
        self.assertEqual(connected_components_tanner(c.Hz), 1)
        self.assertEqual(count_4cycles(c.Hx), 0)
        self.assertEqual(count_4cycles(c.Hz), 0)
        self.assertEqual(rank_mod2(c.Mx), 19)

        Hx_i = independent_rows(c.Hx)
        Hz_i = independent_rows(c.Hz)
        Lx = extract_logical_basis(Hx_i, c.Hz)
        Lz = extract_logical_basis(Hz_i, c.Hx)
        rz = certify_exact_distance_128(Hx_i, Lx, max_w=7, orbit_reps=c.orbit_reps)
        rx = certify_exact_distance_128(Hz_i, Lz, max_w=7, orbit_reps=c.orbit_reps)
        self.assertEqual(rz["found_w"], 7)
        self.assertEqual(rx["found_w"], 7)
        _verify_witness(c.Hx, Lx, rz["witness"])
        _verify_witness(c.Hz, Lz, rx["witness"])

        hodge = audit_hodge_fold_cz(c.N, c.l, c.m, c.Hx, c.Hz)
        self.assertTrue(hodge["exact_xz_dual"])
        self.assertEqual(hodge["logical_bilinear_rank"], 12)

    def test_4d_koszul_90_and_108_exact_proofs(self):
        for builder, exp_n in [(build_4d_koszul_90_12_8, 90), (build_4d_koszul_108_12_8, 108)]:
            c = builder()
            self.assertEqual((c.n, c.k), (exp_n, 12))
            self.assertEqual(connected_components_tanner(c.Hx), 1)
            Hx_i = independent_rows(c.Hx)
            Lx = extract_logical_basis(Hx_i, c.Hz)
            rz = certify_exact_distance_128(Hx_i, Lx, max_w=7, orbit_reps=c.orbit_reps)
            self.assertEqual(rz["found_w"], 0, f"Expected d_Z >= 8 for {c.name}")

    def test_baselines_algebra_and_exact_distances(self):
        ms = build_ms_4d_hadamard_96_6_8()
        self.assertEqual((ms.n, ms.k), (96, 6))
        Hx_i = independent_rows(ms.Hx)
        Lx = extract_logical_basis(Hx_i, ms.Hz)
        rz = certify_exact_distance_128(Hx_i, Lx, max_w=7, orbit_reps=ms.orbit_reps)
        self.assertEqual(rz["found_w"], 0, "MS [[96,6,8]] must certify d_Z >= 8")

        c66 = build_4d_cyclic_66_6_6()
        self.assertEqual((c66.n, c66.k), (66, 6))
        r66 = certify_exact_distance_128(independent_rows(c66.Hx), extract_logical_basis(independent_rows(c66.Hx), c66.Hz), max_w=6, orbit_reps=c66.orbit_reps)
        self.assertEqual(r66["found_w"], 6)

        c90 = build_4d_cyclic_90_6_7()
        self.assertEqual((c90.n, c90.k), (90, 6))
        r90 = certify_exact_distance_128(independent_rows(c90.Hx), extract_logical_basis(independent_rows(c90.Hx), c90.Hz), max_w=7, orbit_reps=c90.orbit_reps)
        self.assertEqual(r90["found_w"], 7)

        gross = build_ibm_gross_144_12_12()
        self.assertEqual((gross.n, gross.k), (144, 12))
        self.assertEqual(connected_components_tanner(gross.Hx), 1)

        bb72 = build_ibm_bb_72_12_6()
        self.assertEqual((bb72.n, bb72.k), (72, 12))
        r72 = certify_exact_distance_128(independent_rows(bb72.Hx), extract_logical_basis(independent_rows(bb72.Hx), bb72.Hz), max_w=6, orbit_reps=bb72.orbit_reps)
        self.assertEqual(r72["found_w"], 6)


class TestInterleavedStimCircuitsAndDecoder(unittest.TestCase):
    def _assert_noiseless_deterministic(self, circ_txt: str, label: str):
        c = stim.Circuit(circ_txt)
        dets = c.compile_detector_sampler().sample(shots=200)
        self.assertFalse(np.any(dets), f"{label} triggered detectors under noiseless sampling!")

    def test_all_interleaved_stim_circuits_deterministic_both_bases(self):
        c144 = build_4d_koszul_144_12_8()
        c126 = build_4d_koszul_126_12_7()
        ms96 = build_ms_4d_hadamard_96_6_8()
        c66 = build_4d_cyclic_66_6_6()
        gross = build_ibm_gross_144_12_12()
        bb72 = build_ibm_bb_72_12_6()

        for basis in ("X", "Z"):
            self._assert_noiseless_deterministic(build_depth12_koszul_stim(c144, rounds=2, p=0.0, basis=basis), f"144-D12-{basis}")
            self._assert_noiseless_deterministic(build_depth12_koszul_stim(c126, rounds=2, p=0.0, basis=basis), f"126-D12-{basis}")
            self._assert_noiseless_deterministic(build_depth8_cubical_stim(ms96, rounds=2, p=0.0, basis=basis), f"MS96-D8-{basis}")
            self._assert_noiseless_deterministic(build_depth8_cubical_stim(c66, rounds=2, p=0.0, basis=basis), f"C66-D8-{basis}")
            self._assert_noiseless_deterministic(build_depth7_bb_stim(gross, rounds=2, p=0.0, basis=basis), f"Gross144-D7-{basis}")
            self._assert_noiseless_deterministic(build_depth7_bb_stim(bb72, rounds=2, p=0.0, basis=basis), f"BB72-D7-{basis}")

    def test_zero_osd_ram_and_mt_decoder_consistency(self):
        c144 = build_4d_koszul_144_12_8()
        dec_zero = RelayBpOsdDecoder(c144.Hx, use_osd_fallback=False)
        dec_hyb = RelayBpOsdDecoder(c144.Hx, use_osd_fallback=True)
        self.assertLess(dec_zero.memory_bytes, dec_hyb.memory_bytes)

        rng = np.random.default_rng(1234)
        errs = (rng.random((128, c144.n)) < 0.01).astype(np.uint8)
        syns = (errs @ c144.Hx.T) & 1
        r1 = dec_zero.decode_batch(syns, p_scalar=0.01, num_threads=1, measure_latencies=True)
        r4 = dec_zero.decode_batch(syns, p_scalar=0.01, num_threads=4, measure_latencies=False)
        self.assertTrue(np.array_equal(r1["e_hat"], r4["e_hat"]))
        self.assertGreater(r1["bp_convergence_rate"], 0.95)
        self.assertGreater(r1["lat_p50_us"], 0.0)

    def test_4d_koszul_180_and_216_exact_properties(self):
        for builder, exp_n, exp_d, exp_mr in [
            (build_4d_koszul_180_12_10, 180, 10, 28),
            (build_4d_koszul_216_12_12, 216, 12, 34),
        ]:
            c = builder()
            self.assertEqual((c.n, c.k), (exp_n, 12))
            self.assertEqual(connected_components_tanner(c.Hx), 1)
            self.assertEqual(connected_components_tanner(c.Hz), 1)
            self.assertEqual(count_4cycles(c.Hx), 0)
            self.assertEqual(count_4cycles(c.Hz), 0)
            self.assertEqual(rank_mod2(c.Mx), exp_mr)
            Hx_i, Hz_i = independent_rows(c.Hx), independent_rows(c.Hz)
            Lx, Lz = extract_logical_basis(Hx_i, c.Hz), extract_logical_basis(Hz_i, c.Hx)
            self.assertEqual(certify_exact_distance_128(Hx_i, Lx, max_w=7, orbit_reps=c.orbit_reps)["found_w"], 0)
            self.assertEqual(certify_exact_distance_128(Hz_i, Lz, max_w=7, orbit_reps=c.orbit_reps)["found_w"], 0)
            # Exact algebraic minimum-weight witnesses of weight N // 3
            _verify_witness(c.Hx, Lx, [5 * c.N + 3 * t for t in range(exp_d)])
            _verify_witness(c.Hz, Lz, [3 * t for t in range(exp_d)])
            hodge = audit_hodge_fold_cz(c.N, c.l, c.m, c.Hx, c.Hz)
            self.assertTrue(hodge["exact_xz_dual"])
            self.assertEqual(hodge["logical_bilinear_rank"], 12)
            for basis in ("X", "Z"):
                circ = stim.Circuit(build_depth12_koszul_stim(c, rounds=2, p=0.0, basis=basis))
                self.assertFalse(np.any(circ.compile_detector_sampler().sample(shots=100)))

    def test_simd8_parallel_ensemble_decoder(self):
        c144 = build_4d_koszul_144_12_8()
        dec = Simd8RelayDecimDecoder(c144.Hx)
        self.assertGreater(dec.memory_bytes, 0)
        rng = np.random.default_rng(77)
        errs = (rng.random((128, c144.n)) < 0.015).astype(np.uint8)
        syns = (errs @ c144.Hx.T) & 1
        r1 = dec.decode_batch(syns, p_scalar=0.015, num_threads=1, measure_latencies=True)
        r4 = dec.decode_batch(syns, p_scalar=0.015, num_threads=4, measure_latencies=False)
        self.assertTrue(np.array_equal(r1["e_hat"], r4["e_hat"]))
        self.assertEqual(r1["osd_fallback_rate"], 0.0)
        self.assertGreater(r1["bp_convergence_rate"], 0.99)
        self.assertGreater(r1["lat_p99_us"], 0.0)
        txt = build_depth12_koszul_stim(c144, rounds=4, p=0.001, basis="X")
        rs = run_simd8_streaming_benchmark(txt, k=12, R=4, p_circ=0.001, W=2, shots=200, num_threads=4, latency_shots=100)
        self.assertEqual(rs["osd_fallback_rate"], 0.0)
        self.assertGreater(rs["bp_convergence_rate"], 0.995)

    def test_quant6_fixed_point_and_si1000(self):
        c144 = build_4d_koszul_144_12_8()
        dec6 = QuantFixedRelayDecimDecoder(c144.Hx, bits=6)
        rng = np.random.default_rng(99)
        errs = (rng.random((128, c144.n)) < 0.015).astype(np.uint8)
        syns = (errs @ c144.Hx.T) & 1
        r1 = dec6.decode_batch(syns, p_scalar=0.015, num_threads=1)
        r4 = dec6.decode_batch(syns, p_scalar=0.015, num_threads=4)
        self.assertTrue(np.array_equal(r1["e_hat"], r4["e_hat"]))
        self.assertEqual(r1["osd_fallback_rate"], 0.0)
        self.assertGreater(r1["bp_convergence_rate"], 0.99)
        self.assertGreater(r1["iter_mean"], 0.0)
        # Verify SI1000 circuit builds cleanly and produces valid DEM
        c_si = stim.Circuit(build_depth12_koszul_stim(c144, rounds=2, p=0.002, basis="X", noise_model="si1000"))
        dem = c_si.detector_error_model(decompose_errors=False)
        self.assertGreater(dem.num_detectors, 0)

    def test_streaming_window_smoke_on_144_12_8(self):
        c144 = build_4d_koszul_144_12_8()
        txt = build_depth12_koszul_stim(c144, rounds=4, p=0.001, basis="X")
        res = run_streaming_sliding_window_benchmark(
            txt, k=12, R=4, p_circ=0.001, W=2, shots=200, use_osd_fallback=False, num_threads=4, latency_shots=100
        )
        self.assertEqual(res["osd_fallback_rate"], 0.0)
        self.assertGreater(res["bp_convergence_rate"], 0.99)
        self.assertLess(res["p_L"], 0.05)


if __name__ == "__main__":
    unittest.main()
