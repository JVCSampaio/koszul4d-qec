# koszul4d-qec

**High-Rate 4D Multivariate Koszul Single-Shot qLDPC Codes, Interleaved Anti-Hook Stim Circuits, Exact 128-bit Minimum-Distance Certification, and Streaming Zero-OSD Relay-BP Decoding.**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`koszul4d-qec` is a self-contained C++20 / Python / Stim 1.16 research library introducing **4D Multivariate Koszul single-shot qLDPC codes** with $k = 12$ logical qubits (breaking the $k = 6$ ceiling of weight-2 4D Abelian toric/Hadamard lattices) alongside **exact interleaved anti-hook syndrome-extraction schedules** and **streaming sliding-window Zero-OSD Relay-BP** decoding.

![4D Multivariate Koszul vs Microsoft 4D-Hadamard & IBM Gross](docs/benchmark_4d_koszul_vs_gross_ms.png)

---

## Key Results (Audited on Live Stim 1.16, up to 50,000 Shots/Point)

1. **4-Cycle-Free `4D-Koszul [[144, 12, 8]]` ($\mathbb{Z}_{24}$) & `[[126, 12, 7]]` ($\mathbb{Z}_{21}$):**
   - Constructed via the 4D Koszul chain complex $K(A_0, A_1, A_2, A_3)$ over $\mathbb{F}_2[\mathbb{Z}_N]$ ($3 \mid N$) with weight profile $w = (3, 3, 2, 2)$ vanishing at the primitive $\mathbb{F}_4$-root $\omega$ ($\omega^2 + \omega + 1 = 0$).
   - **Zero 4-cycles** (`4-cyc = 0` in both $H_X$ and $H_Z$), check weights $w_{\text{chk}} \in \{7, 8\}$ (average $7.50$), full two-sided metachecks ($M_X H_X = 0$, $M_Z H_Z = 0$, rank $22/24$ on $[[144, 12, 8]]$), and **Depth-1 Hodge-duality Fold-CZ** with full logical symplectic rank $12/12$.
   - Exact minimum distances $d_X = d_Z = 8$ (on `[[144, 12, 8]]`) and $d_X = d_Z = 7$ (on `[[126, 12, 7]]`) are **certified exhaustively without ISD heuristics** via a native C++20 128-bit meet-in-the-middle certifier (`< 170 ms` total) with explicit minimum-weight witnesses.
2. **Exact Interleaved Anti-Hook Circuits (100% Noiseless Deterministic in Stim X & Z):**
   - **Depth-8 Interleaved (`T8`, 0 data-qubit idle ticks)** for weight-6 4D cubical codes (including Microsoft Quantum's 4D Hadamard `[[96, 6, 8]]`), preserving full circuit-level distance $d_{\text{circ}} = (8, 8)$.
   - **Depth-12 Interleaved (`T12`, compressed from 16 sequential ticks)** for any $w = (3, 3, 2, 2)$ 4D Koszul code (`[[144, 12, 8]]` and `[[126, 12, 7]]`).
   - **Depth-7 Interleaved (Bravyi et al., *Nature* 2024)** implemented verbatim for `IBM Gross [[144, 12, 12]]` and `IBM BB [[72, 12, 6]]` so every baseline runs its full state-of-the-art circuit.
3. **Head-to-Head vs `IBM Gross [[144, 12, 12]]` (Same $n = 144$, Same $k = 12$):**
   - Under **real-time streaming sliding-window decoding (`W = 2`, 100% Zero-OSD)** at $p = 0.0010$ (`50,000` shots each), **`4D-Koszul [[144, 12, 8]]`** achieves $\varepsilon_L = 4.38 \times 10^{-6}$ (`21/50,000`, 95% CI `[2.86e-6, 6.69e-6]`) versus **`IBM Gross [[144, 12, 12]]`** at $\varepsilon_L = 3.43 \times 10^{-5}$ (`246/50,000`, 95% CI `[3.02e-5, 3.88e-5]`) — a statistically unambiguous **`7.8×` reduction in logical error rate** (`4.8×` at $p = 0.0015$, `2.1×` at $p = 0.0020$) because IBM Gross lacks metachecks to suppress measurement-error spillover across short windows.
   - Conversely, in **offline full-block `R = 12` Hybrid+OSD decoding**, IBM Gross's distance $d = 12$ yields superior asymptotic suppression ($\varepsilon_L = 1.39 \times 10^{-7}$ at $p = 0.0010$, $4.45 \times 10^{-6}$ at $p = 0.0020$), at the hardware cost of waiting for 12 rounds (`1,559 KB` decoder RAM = **`3.65×` higher** than `4D-Koszul W=2`'s `428 KB`) and triggering OSD-0 fallback (`1.33%` at $p = 0.0020$, `8.88%` at $p = 0.0030$), which drives single-thread `p99` block latency to **`20.8 ms`** ($p = 0.0020$) and **`108.8 ms`** ($p = 0.0030$).
4. **Head-to-Head vs `MS 4D-Hadamard [[96, 6, 8]]` (arXiv:2506.15130):**
   - At $p = 0.0010$ and $p = 0.0015$ (`W = 2` Zero-OSD) and in full-block `R = 8` decoding at $p = 0.0020$ (`1.65e-5` vs `1.75e-5`, 50,000 shots), `4D-Koszul [[144, 12, 8]]` statistically matches `MS [[96, 6, 8]]` in per-qubit-per-round $\varepsilon_L$ while **doubling logical capacity ($k = 12$ vs $k = 6$)** at $1.33\times$ higher encoding rate ($1/12$ vs $1/16$).
   - At higher noise ($p \ge 0.0020$ in `W = 2` streaming), `MS [[96, 6, 8]]` with our Depth-8 Interleaved schedule retains lower latency (`p50 = 36 µs` at `W = 2`, `12.9 µs` at strict 1-slice `W = 1` with `87.8 KB` RAM and `100.00%` Zero-OSD convergence) and lower `W = 2` error rate (`1.12e-4` vs `1.70e-4` at $p = 0.0020$) due to its shallower 8-tick circuit.

---

## Certified Code Catalog

All distances below are certified exhaustively via C++20 128-bit MITM (`scripts/verify_all_fast.py`), except `IBM Gross [[144, 12, 12]]` (cited from Bravyi et al., *Nature* 2024).

| Code Family | Group | `[[n, k, d]]` | Check Weight | 4-Cycles | Metachecks (`rk / N`) | Interleaved Depth | Hodge Fold-CZ Rank |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **4D-Koszul (Crown)** | $\mathbb{Z}_{24}$ | **`[[144, 12, 8]]`** | `7–8` (avg `7.50`) | **`0`** | Two-sided (`22/24`) | **Depth-12** | **`12 / 12`** |
| **4D-Koszul** | $\mathbb{Z}_{21}$ | **`[[126, 12, 7]]`** | `7–8` (avg `7.50`) | **`0`** | Two-sided (`19/21`) | **Depth-12** | **`12 / 12`** |
| **4D-Koszul** | $\mathbb{Z}_{15}$ | **`[[90, 12, 8]]`** | `8–9` (avg `8.25`) | `180` | Two-sided (`13/15`) | Sequential (`9+9`) | **`12 / 12`** |
| **4D-Koszul** | $\mathbb{Z}_3 \times \mathbb{Z}_6$ | **`[[108, 12, 8]]`** | `8–9` (avg `8.25`) | `162` | Two-sided (`16/18`) | Sequential (`9+9`) | **`12 / 12`** |
| MS 4D-Hadamard [1] | $\mathbb{Z}^4 / \Lambda_H$ | `[[96, 6, 8]]` | `6` | `384` | Two-sided (`15/16`) | **Depth-8 (0 idle)** | `6 / 6` |
| IBM Gross [3] | $\mathbb{Z}_{12} \times \mathbb{Z}_6$ | `[[144, 12, 12]]` | `6` | `> 0` | None | **Depth-7** | — |
| IBM BB72 [3] | $\mathbb{Z}_6 \times \mathbb{Z}_6$ | `[[72, 12, 6]]` | `6` | `> 0` | None | **Depth-7** | — |

**Exact polynomials & witnesses for our 4-cycle-free `4D-Koszul` codes:**
- **`[[144, 12, 8]]` ($\mathbb{Z}_{24}$):** `A0 = {0, 16, 2}`, `A1 = {0, 19, 23}`, `A2 = {0, 3}`, `A3 = {0, 15}`. Exact weight-8 witnesses: $Z$-logical `[120, 123, 126, 129, 132, 135, 138, 141]`, $X$-logical `[0, 3, 6, 9, 12, 15, 18, 21]`.
- **`[[126, 12, 7]]` ($\mathbb{Z}_{21}$):** `A0 = {0, 19, 11}`, `A1 = {0, 1, 17}`, `A2 = {0, 15}`, `A3 = {0, 18}`. Exact weight-7 witness: `[105, 108, 111, 114, 117, 120, 123]`.

---

## Audited High-Statistics Live Stim 1.16 Benchmarks

Full raw JSON (including `p = 0.0015`, `p = 0.0030`, `W = 1`, and full-block `R = 8` sweeps) is stored in [`docs/high_stat_results.json`](docs/high_stat_results.json). Latencies are measured **single-threaded (`num_threads=1`)** over 1,000 shots (8,000–12,000 individual streaming window decodes per point) on an x86-64 desktop CPU; logical error rates are measured with exact 95% Wilson confidence intervals.

### Table 1: Real-Time Streaming (`W = 2`, 100% Zero-OSD) vs Offline Full-Block (`Hybrid+OSD`) at `p = 0.0010` (`50,000` shots each)

| Code & Decoding Mode | Fails / Shots | $\varepsilon_L / (q \cdot \text{rnd})$ | 95% Wilson CI | OSD % | RAM (KB) | 1-Thread `p50` / `p95` / `p99` (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4D-Koszul [[144,12,8]]` (D12, Stream `W=2` Zero-OSD)** | `21 / 50,000` | **`4.38e-6`** | `[2.86e-6, 6.69e-6]` | **`0.00%`** | **`427.5`** | `202.9 / 1,816.7 / 5,228.8` (step) |
| **`4D-Koszul [[126,12,7]]` (D12, Stream `W=2` Zero-OSD)** | `20 / 50,000` | **`5.56e-6`** | `[3.60e-6, 8.58e-6]` | **`0.00%`** | **`374.1`** | `147.5 / 1,556.7 / 4,089.5` (step) |
| `MS [[96,6,8]]` (D8, Stream `W=2` Zero-OSD) | `16 / 50,000` | `6.67e-6` | `[4.10e-6, 1.08e-5]` | `0.00%` | `193.5` | `36.0 / 617.3 / 1,232.7` (step) |
| `MS [[96,6,8]]` (D8, Stream `W=1` Zero-OSD) | `133 / 50,000` | `5.55e-5` | `[4.68e-5, 6.58e-5]` | `0.00%` | `87.8` | `12.9 / 218.5 / 474.5` (step) |
| `IBM Gross [[144,12,12]]` (D7, Stream `W=2` Zero-OSD) | `246 / 50,000` | `3.43e-5` | `[3.02e-5, 3.88e-5]` | `0.00%` | `201.9` | `37.1 / 1,132.1 / 1,762.0` (step) |
| `IBM BB [[72,12,6]]` (D7, Stream `W=2` Zero-OSD) | `140 / 50,000` | `3.89e-5` | `[3.30e-5, 4.59e-5]` | `0.00%` | `101.0` | `15.6 / 278.1 / 785.3` (step) |
| *Offline Ref:* `4D-Koszul [[144,12,8]]` (D12, Full `R=8` Hybrid) | `1 / 50,000` | `2.08e-7` | `[3.68e-8, 1.18e-6]` | `0.00%` | `2,192.3` | `782.3 / 1,495.7 / 2,165.8` (block) |
| *Offline Ref:* `MS [[96,6,8]]` (D8, Full `R=8` Hybrid) | `0 / 50,000` | `< 1.60e-6` | `[0, 1.60e-6]` | `0.00%` | `966.0` | `187.1 / 497.1 / 855.0` (block) |
| *Offline Ref:* `IBM Gross [[144,12,12]]` (D7, Full `R=12` Hybrid) | `1 / 50,000` | `1.39e-7` | `[2.45e-8, 7.87e-7]` | `0.08%` | `1,558.7` | `427.0 / 1,030.5 / 3,129.2` (block) |
| *Offline Ref:* `IBM BB [[72,12,6]]` (D7, Full `R=6` Hybrid) | `79 / 50,000` | `2.20e-5` | `[1.76e-5, 2.74e-5]` | `0.03%` | `356.1` | `53.7 / 160.8 / 275.6` (block) |

### Table 2: Higher-Noise Operating Point `p = 0.0020` (`20,000–50,000` shots)

| Code & Decoding Mode | Fails / Shots | $\varepsilon_L / (q \cdot \text{rnd})$ | 95% Wilson CI | OSD % | RAM (KB) | 1-Thread `p50` / `p95` / `p99` (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4D-Koszul [[144,12,8]]` (D12, Stream `W=2` Zero-OSD)** | `324 / 20,000` | **`1.70e-4`** | `[1.53e-4, 1.90e-4]` | **`0.00%`** | **`427.5`** | `1,518.5 / 6,785.5 / 30,862.7` (step) |
| **`4D-Koszul [[126,12,7]]` (D12, Stream `W=2` Zero-OSD)** | `280 / 20,000` | `1.96e-4` | `[1.74e-4, 2.20e-4]` | `0.00%` | `374.1` | `1,288.7 / 4,690.7 / 25,936.5` (step) |
| `MS [[96,6,8]]` (D8, Stream `W=2` Zero-OSD) | `107 / 20,000` | `1.12e-4` | `[9.25e-5, 1.35e-4]` | `0.00%` | `193.5` | `553.2 / 967.8 / 2,990.0` (step) |
| `IBM Gross [[144,12,12]]` (D7, Stream `W=2` Zero-OSD) | `997 / 20,000` | `3.55e-4` | `[3.34e-4, 3.78e-4]` | `0.00%` | `201.9` | `561.1 / 1,803.5 / 10,233.7` (step) |
| *Offline Ref:* `4D-Koszul [[144,12,8]]` (D12, Full `R=8` Hybrid) | `79 / 50,000` | `1.65e-5` | `[1.32e-5, 2.05e-5]` | `0.23%` | `2,192.3` | `1,490.1 / 3,758.7 / 9,580.1` (block) |
| *Offline Ref:* `MS [[96,6,8]]` (D8, Full `R=8` Hybrid) | `42 / 50,000` | `1.75e-5` | `[1.30e-5, 2.37e-5]` | `0.07%` | `966.0` | `349.6 / 913.7 / 1,955.4` (block) |
| *Offline Ref:* `IBM Gross [[144,12,12]]` (D7, Full `R=12` Hybrid) | `32 / 50,000` | `4.45e-6` | `[3.15e-6, 6.28e-6]` | **`1.33%`** | `1,558.7` | `678.5 / 4,530.3 / 20,795.7` (block) |
| *Offline Ref:* `IBM BB [[72,12,6]]` (D7, Full `R=6` Hybrid) | `211 / 20,000` | `1.47e-4` | `[1.29e-4, 1.69e-4]` | `0.38%` | `356.1` | `113.6 / 325.1 / 1,349.1` (block) |

---

## Quick Start & Reproducibility

### 1. Build the C++20 Engine
**Linux / macOS:**
```bash
pip install numpy stim matplotlib
make
```

**Windows (PowerShell):**
```powershell
pip install numpy stim matplotlib
.\build_windows.ps1
```

### 2. Run Unit Tests & 5-Second Exact Verification
```bash
PYTHONPATH=python python -m unittest discover -s tests -v
PYTHONPATH=python python scripts/verify_all_fast.py
```

### 3. Reproduce Benchmarks & Plots
```bash
# Quick 2,000-shot smoke check (~3 min)
PYTHONPATH=python python scripts/run_high_stat_benchmarks.py --quick

# Full 50,000-shot audited sweep (~12 min on 12 CPU threads)
PYTHONPATH=python python scripts/run_high_stat_benchmarks.py

# Regenerate docs/benchmark_4d_koszul_vs_gross_ms.png
python scripts/generate_plots.py
```

---

## Repository Layout

```text
koszul4d-qec/
├── include/koszul4d_qec.hpp         # Header-only C++20 128-bit MITM certifier + MT Relay-BP/OSD-0 + sparse XOR
├── src/koszul4d_c_api.cpp           # C ABI bridge
├── python/koszul4d_qec/
│   ├── codes.py                     # 4D-Koszul, MS 4D-Hadamard, 4D-Cyclic, IBM Gross/BB72 + Hodge audit
│   ├── circuits.py                  # Depth-12 Koszul, Depth-8 4D, Depth-7 BB Stim builders + DEM extractor
│   ├── decoder.py                   # RelayBpOsdDecoder, exact Wilson CIs, streaming W-window runner
│   └── _native.py                   # Cross-platform ctypes loader
├── scripts/
│   ├── verify_all_fast.py           # 0.5s full algebraic + 128-bit MITM + Stim determinism audit
│   ├── run_high_stat_benchmarks.py  # 50k-shot Stim 1.16 benchmark runner
│   └── generate_plots.py            # Publication figure generator
├── tests/test_suite.py              # End-to-end unit & Stim test suite
├── docs/
│   ├── high_stat_results.json       # Audited 50k-shot benchmark data
│   └── benchmark_4d_koszul_vs_gross_ms.png
├── Makefile / build_windows.ps1     # Native C++20 build scripts
└── .github/workflows/ci.yml         # Ubuntu / macOS / Windows CI
```

---

## Prior Art & References

1. **Microsoft Quantum 4D Single-Shot Codes:** D. Aasen, M. B. Hastings, V. Kliuchnikov, K. M. Svore et al., *arXiv:2506.15130* (2025) — 4D Hadamard lattice `[[96, 6, 8]]` with weight-6 checks, depth-8 syndrome extraction, single-shot error correction, and fold-transversal Clifford gates.
2. **4D Abelian Multi-Cycle Codes:** H.-K. Lin, X. Lim, A. A. Kovalev, and L. P. Pryadko, *"Abelian multi-cycle codes for single-shot error correction"* — 4D quotient single-shot family (`[[42,6,4]]`, `[[66,6,6]]`, `[[96,6,8]]`).
3. **IBM Bivariate Bicycle Codes:** S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, and T. J. Yoder, *"High-threshold and low-overhead fault-tolerant quantum memory"*, *Nature* **627**, 778–782 (2024) — `IBM Gross [[144, 12, 12]]`, `IBM BB [[72, 12, 6]]`, and Depth-7 interleaved syndrome extraction.
4. **Disordered-Memory Relay-BP:** T. Müller, T. J. Yoder, S. Bravyi et al., *"Localized statistics decoding / Relay-BP for qLDPC codes"* (2025) — disordered negative memory strength $\gamma_v \in [-0.24, +0.66]$ enabling OSD-free belief propagation.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
