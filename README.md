# koszul4d-qec

How much syndrome history does a decoder need? This project tests a short-window AVX2 decoder on four 4D Koszul quantum LDPC codes. Each encodes 12 logical qubits and has a Tanner graph without four-cycles.

[![CI](https://github.com/JVCSampaio/koszul4d-qec/actions/workflows/ci.yml/badge.svg)](https://github.com/JVCSampaio/koszul4d-qec/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Quick start

From the repository root, build the C++20 engine and run the fast checks. These commands cover the unit tests, algebraic checks and Stim determinism. The larger simulations are [separate](#reproduce-the-benchmarks).

**Linux or macOS**

```bash
python3 -m pip install numpy stim matplotlib
make
PYTHONPATH=python python3 -m unittest discover -s tests -v
PYTHONPATH=python python3 scripts/verify_all_fast.py
```

**Windows PowerShell**

```powershell
python -m pip install numpy stim matplotlib
.\build_windows.ps1
$env:PYTHONPATH = "python"
python -m unittest discover -s tests -v
python scripts/verify_all_fast.py
```

The x86-64 build uses AVX2 and FMA. ARM64 uses the portable implementation.

## How to read the results

| Evidence | Scope |
| --- | --- |
| Algebraic result | The AMC dimension formula cited below gives 12 logical qubits for each of the four instances. |
| Computational certificates | The 126- and 144-qubit codes have exact distances 7 and 8. For 180 and 216 qubits, the certificates give intervals of 8–10 and 8–12. |
| Simulation | Logical failure rates depend on the circuit, noise model, decoder and sampling budget. |
| CPU measurements | The streaming comparison times BpLsdDecoder from Python and AVX2 inside C++. Different call overheads limit direct speedup claims. |

[Software citation](CITATION.cff) · [Audit data](docs/v03_reviewer_audit.json)

### Construction and benchmarks

The main benchmarks cover up to 50,000 shots per point under uniform circuit-level depolarizing noise. The additional audit covers SI1000 noise, the external BpLsdDecoder baseline, and the INT6 behavioral model.
1. **Four cyclic level-2 AMC instances in Koszul form.** The selected $(3,3,2,2)$ polynomial supports give zero Tanner-graph 4-cycles in both check matrices, stabilizer weights 7 and 8, adjacent metachecks in both sectors, and 12-layer interleaved CNOT extraction. Statement 2 of the [AMC paper](https://doi.org/10.1103/mj28-925w) gives $k=6\deg h=12$, where $h=1+x+x^2$ for all four instances. [Mian, Gwilliam, and Krastanov](https://arxiv.org/abs/2601.18879v3) give the general Koszul–AMC equivalence. The exact distances are 7 and 8 for 126 and 144 qubits. The certified intervals are [8,10] for 180 qubits and [8,12] for 216 qubits.
2. **An eight-lane AVX2 Relay-BP decoder with guided decimation.** The circuit-level benchmarks cover full-block decoding and streaming with windows of two or three detector layers. The benchmarked AVX2 implementation uses no OSD fallback.

[Revised preprint PDF](https://github.com/JVCSampaio/koszul4d-qec/releases/download/preprint-v2/koszul4d_preprint.pdf) · [LaTeX source](paper/koszul4d_preprint.tex)

A separate single-round feedback experiment on the $[[144,12,8]]$ code used one noisy extraction per decision across 100 rounds at circuit noise $p=0.001$. The INT6 metacheck-guidance heuristic increased the round-100 failures from 234 to 258 in the X-check sector and from 288 to 314 in the Z-check sector, out of 512 matched trajectories per sector. A family-level soundness or confinement guarantee remains open. [Experimental settings and counts](docs/single_round_feedback.json)

![koszul4d-qec v0.2.0 50k-Shot Comparative Benchmark](docs/benchmark_v02_avx2_showdown.png)

---

## Headline Audited Results (Live Stim 1.16, 50,000 Shots/Point, 100% Zero-OSD)

The benchmarks use the following baseline circuits: **Depth-7 Interleaved** (Bravyi et al., *Nature* 2024) for `IBM Gross [[144, 12, 12]]`, **Depth-8 Interleaved (0 idle ticks)** for `MS 4D-Hadamard [[96, 6, 8]]`, and **Depth-12 Interleaved** for `4D-Koszul`.

### 1. Comparison with IBM Gross
- **Exact same `n = 144, k = 12` under real-time `W = 2` streaming (BOTH on our AVX2 Zero-OSD engine):**
  - `p = 0.0010`: **`4D-Koszul [[144, 12, 8]]`** scores **`1 / 50,000`** ($\varepsilon_L = \mathbf{2.08 \times 10^{-7}}$, `p99 = 693 µs`) vs **`IBM Gross [[144, 12, 12]]`** at `10 / 50,000` ($\varepsilon_L = 1.39 \times 10^{-6}$) → **`6.7×` lower logical error rate**.
  - `p = 0.0015`: **`4D-Koszul [[144, 12, 8]]`** scores `21 / 50,000` ($\varepsilon_L = \mathbf{4.38 \times 10^{-6}}$) vs `IBM Gross` at `134 / 50,000` ($\varepsilon_L = 1.86 \times 10^{-5}$) → **`4.25×` lower** (disjoint 95% CIs).
  - `p = 0.0020`: **`4D-Koszul [[144, 12, 8]]`** scores `4.74e-5` (`W = 2`) and **`1.19e-5` (`W = 3`)** vs `IBM Gross W = 2` at `8.52e-5` (**`1.8×`–`7.2×` lower**).
- **Comparison with `IBM Gross [[144, 12, 12]]` Full-Block `R = 12` (`4.72e-6` AVX2 / `4.45e-6` Hybrid+OSD at `p = 0.0020`):**
  - **`4D-Koszul [[216, 12, d]], d in [8,12]` (`Stream W = 3` Zero-OSD):** `17 / 50,000` ($\varepsilon_L = \mathbf{3.54 \times 10^{-6}}$, `0.00%` OSD) — **lower normalized point estimate than the 12-round full-block run, with overlapping 95% Wilson intervals**.
  - **`4D-Koszul [[180, 12, d]], d in [8,10]` (`Full R = 8` Zero-OSD):** `13 / 50,000` ($\varepsilon_L = \mathbf{2.71 \times 10^{-6}}$, `conv = 100.00%`, `p99 = 5.31 ms`) — **`1.7×` lower error, `3.9×` lower `p99` vs Gross Hybrid+OSD, and `1.5×` fewer rounds (`R = 8` vs `R = 12`)**.
  - **`4D-Koszul [[216, 12, d]], d in [8,12]` (`Full R = 8` Zero-OSD):** **`3 / 50,000`** ($\varepsilon_L = \mathbf{6.25 \times 10^{-7}}$, 95% CI `[2.13e-7, 1.84e-6]`, `conv = 100.00%`, `p99 = 6.07 ms`) — **`7.5×` lower logical error rate than IBM Gross Full `R = 12` (completely disjoint 95% CIs) with `1.5×` fewer rounds and `0.00%` OSD!**

### 2. Comparison with 4D Hadamard
- At `p = 0.0015` (`W = 2`, `50,000` shots): **`4D-Koszul [[144, 12, 8]]`** (`4.38e-6`), **`[[180, 12, d]], d in [8,10]`** (`1.88e-6`, **`2.7×` lower**), and **`[[216, 12, d]], d in [8,12]`** (`2.08e-6`, **`2.4×` lower**) all outperform `MS [[96, 6, 8]]` (`5.00e-6`) while packing **double the logical qubits (`k = 12`)**.
- At `p = 0.0020` (`50,000` shots): **`4D-Koszul [[216, 12, d]], d in [8,12]` `W = 2`** (`2.90e-5`) edges out `MS [[96, 6, 8]]` `W = 2` (`3.09e-5`) with `2×` `k`, and in `W = 3` Zero-OSD reaches **`3.54e-6` (`8.7×` lower than MS `W = 2`)**; meanwhile `MS [[96, 6, 8]]` (Depth-8, weight-6) retains the lowest single-step CPU latency (`p50 = 95–123 µs`, `p99 = 195–372 µs`, `p99.9 = 579 µs` at `p = 0.0010` on our AVX2 engine).

### 3. Measured single-thread CPU tail latency
- **Even on IBM's own `IBM Gross [[144, 12, 12]]` (`Full R = 12`, `p = 0.0020`):** our AVX2 8-lane Parallel-Ensemble + Guided Decimation engine yields logical error rates within overlapping 95% Wilson CIs of Hybrid+OSD (`34/50,000` = `4.72e-6` vs `32/50,000` = `4.45e-6`) while eliminating OSD completely (`1.33% → 0.00%`) and **cutting measured single-thread CPU `p99` latency by `8.4×` (`20.80 ms → 2.48 ms`)** (`108.8 ms → 14.9 ms` at `p = 0.0030`)!
- On `4D-Koszul [[144, 12, 8]] W = 2` (`p = 0.0020`): **`p99` drops `10.0×` (`30.86 ms → 3.08 ms`)** while error rate drops `3.6×` (`1.70e-4 → 4.74e-5`).
- On `MS [[96, 6, 8]] W = 2` (`p = 0.0020`): **`p99` drops `8.0×` (`2.99 ms → 0.37 ms`)** while error rate drops `3.6×` (`1.12e-4 → 3.09e-5`).

---

## Certified Code Catalog & Total Physical Qubit Footprint

To ensure an apples-to-apples hardware comparison, the table below lists **total physical qubits (`n_data + n_anc`)** and **total physical qubits per logical qubit (`n_tot / k`)**, and explicitly separates **exhaustively certified exact minimum distances** (`cert128_mitm`, zero ISD heuristics) from **certified intervals with explicit logical witnesses for their upper bounds**:

- **`[[126, 12, 7]]` and `[[144, 12, 8]]`:** $d_X = d_Z = 7$ and $d_X = d_Z = 8$ are **certified exact** via exhaustive 128-bit MITM (`cert128_mitm`) plus explicit minimum-weight $X$ and $Z$ witnesses.
- **`[[180, 12, d <= 10]]` and `[[216, 12, d <= 12]]`:** $d_X, d_Z \ge 8$ is **certified exhaustively** via `cert128_mitm` (zero logical operators of weight $\le 7$), explicit algebraic witnesses realize weight `10` and `12` ($d \in [8, 10]$ and $d \in [8, 12]$), and 400-trial randomized ISD finds **zero** logical operators below weight `10` and `12`, respectively.
- **Total qubit efficiency vs Microsoft `[[96, 6, 8]]`:** `4D-Koszul [[144, 12, 8]]` requires **`28.0` total qubits/logical** (`25%` more compact than Microsoft's `37.3` total qubits/logical, and only `1.17×` IBM Gross's `24.0` while adding two-sided Koszul metachecks). `4D-Koszul [[180, 12, d <= 10]]` (`35.0` qubits/logical) also remains more compact per logical qubit than Microsoft `[[96, 6, 8]]`. `4D-Koszul [[216, 12, d <= 12]]` (`504` total qubits = `1.75×` IBM Gross) trades physical overhead to unlock `W = 3` Zero-OSD streaming with a lower point estimate than IBM Gross `R = 12`, and `7.5×` lower error at `R = 8` vs `R = 12`.

| Code | Group | `[[n, k, d]]` | Distance Audit | `n_data + n_anc = n_tot` (`n_tot / k`) | Check Wt | 4-Cyc | Metachecks (`rk/N`) | Depth |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **4D-Koszul (Z36)** | $\mathbb{Z}_{36}$ | **`[[216, 12, <=12]]`** | `d >= 8` exact; `d_ISD = 12` | `216 + 288 = 504` (`42.0/k`) | `7–8` (`7.50`) | **`0`** | Two-sided (`34/36`) | **D12** |
| **4D-Koszul (Z30)** | $\mathbb{Z}_{30}$ | **`[[180, 12, <=10]]`** | `d >= 8` exact; `d_ISD = 10` | `180 + 240 = 420` (`35.0/k`) | `7–8` (`7.50`) | **`0`** | Two-sided (`28/30`) | **D12** |
| **4D-Koszul (Z24)** | $\mathbb{Z}_{24}$ | **`[[144, 12, 8]]`** | **`d = 8` EXACT** | `144 + 192 = 336` (**`28.0/k`**) | `7–8` (`7.50`) | **`0`** | Two-sided (`22/24`) | **D12** |
| **4D-Koszul (Z21)** | $\mathbb{Z}_{21}$ | **`[[126, 12, 7]]`** | **`d = 7` EXACT** | `126 + 168 = 294` (**`24.5/k`**) | `7–8` (`7.50`) | **`0`** | Two-sided (`19/21`) | **D12** |
| **4D-Koszul (Z15)** | $\mathbb{Z}_{15}$ | **`[[90, 12, >=8]]`** | `d >= 8` exact | `90 + 120 = 210` (**`17.5/k`**) | `8–9` (`8.25`) | `180` | Two-sided (`13/15`) | Seq |
| MS 4D-Hadamard [1] | $\mathbb{Z}^4 / \Lambda_H$ | `[[96, 6, 8]]` | `d = 8` exact [1] | `96 + 128 = 224` (`37.3/k`) | `6` | `384` | Two-sided (`15/16`) | **D8** |
| IBM Gross [3] | $\mathbb{Z}_{12} \times \mathbb{Z}_6$ | `[[144, 12, 12]]` | `d = 12` [3] | `144 + 144 = 288` (`24.0/k`) | `6` | `> 0` | — | **D7** |

The metacheck column refers to the adjacent Koszul maps. IBM Gross has six independent check relations per sector and a minimum nonzero relation weight of 32.

**Exact polynomials `(A0, A1, A2, A3)` for all 4-cycle-free `4D-Koszul` codes (all have `comps=(1,1)` and Depth-1 Hodge Fold-CZ rank `12/12`):**
- `[[126, 12, 7]]` ($\mathbb{Z}_{21}$): `[(0, 19, 11), (0, 1, 17), (0, 15), (0, 18)]`
- `[[144, 12, 8]]` ($\mathbb{Z}_{24}$): `[(0, 16, 2), (0, 19, 23), (0, 3), (0, 15)]`
- `[[180, 12, <=10]]` ($\mathbb{Z}_{30}$): `[(0, 16, 5), (0, 7, 8), (0, 18), (0, 3)]`
- `[[216, 12, <=12]]` ($\mathbb{Z}_{36}$): `[(0, 34, 29), (0, 10, 14), (0, 27), (0, 15)]`

---

## Audited 50,000-Shot Live Stim 1.16 Tables (`v0.2.0` AVX2 Zero-OSD)

Full raw JSON is archived in [`docs/v02_avx2_showdown.json`](docs/v02_avx2_showdown.json) (and v0.1 serial/Hybrid+OSD baselines in [`docs/high_stat_results.json`](docs/high_stat_results.json)). All latencies are single-threaded (`num_threads=1`) over 1,000 shots (8,000–12,000 individual streaming steps per point); every AVX2 entry below runs with **`0.00%` OSD**.

### Table 1: `p = 0.0010` and `p = 0.0015` (`50,000` shots each, 100% Zero-OSD AVX2)

| Code & Mode | `p = 0.0010` Fails / 50k | `p = 0.0010` $\varepsilon_L$ `[95% CI]` | `p = 0.0015` Fails / 50k | `p = 0.0015` $\varepsilon_L$ `[95% CI]` | `p = 0.0015` 1-Thread `p50 / p99` (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`4D-Koszul [[216,12,d]], d in [8,12]` (D12, `W=2`)** | **`0 / 50,000`** | **`< 8.00e-7`** | `10 / 50,000` | **`2.08e-6`** `[1.13e-6, 3.84e-6]` | `549 / 3,551` |
| **`4D-Koszul [[216,12,d]], d in [8,12]` (D12, `W=3`)** | — | — | **`2 / 50,000`** | **`4.17e-7`** `[1.14e-7, 1.52e-6]` | `907 / 6,377` |
| **`4D-Koszul [[180,12,d]], d in [8,10]` (D12, `W=2`)** | **`1 / 50,000`** | **`2.08e-7`** `[3.68e-8, 1.18e-6]` | **`9 / 50,000`** | **`1.88e-6`** `[9.87e-7, 3.56e-6]` | `431 / 2,596` |
| **`4D-Koszul [[180,12,d]], d in [8,10]` (D12, `W=3`)** | — | — | **`1 / 50,000`** | **`2.08e-7`** `[3.68e-8, 1.18e-6]` | `764 / 5,093` |
| **`4D-Koszul [[144,12,8]]` (D12, `W=2`)** | **`1 / 50,000`** | **`2.08e-7`** `[3.68e-8, 1.18e-6]` | `21 / 50,000` | **`4.38e-6`** `[2.86e-6, 6.69e-6]` | `249 / 1,487` |
| **`4D-Koszul [[144,12,8]]` (D12, `W=3`)** | — | — | `5 / 50,000` | **`1.04e-6`** `[4.45e-7, 2.44e-6]` | `460 / 2,694` |
| `MS [[96,6,8]]` (D8, `W=2`) | `0 / 50,000` | `< 1.60e-6` | `12 / 50,000` | `5.00e-6` `[2.86e-6, 8.74e-6]` | **`99 / 234`** |
| `IBM Gross [[144,12,12]]` (D7, `W=2`) | `10 / 50,000` | `1.39e-6` `[7.55e-7, 2.56e-6]` | `134 / 50,000` | `1.86e-5` `[1.57e-5, 2.21e-5]` | `81 / 478` |
| `IBM Gross [[144,12,12]]` (D7, `Full R=12`) | `0 / 50,000` | `< 5.34e-7` | `6 / 50,000` | `8.33e-7` `[3.82e-7, 1.82e-6]` | `1,008 / 1,693` (blk) |

### Table 2: High-Noise Operating Point `p = 0.0020` (`50,000` shots each)

| Code & Mode | Fails / 50k | $\varepsilon_L / (q \cdot \text{rnd})$ | 95% Wilson CI | `OSD %` | RAM (KB) | 1-Thread `p50 / p95 / p99 / p99.9` (µs) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4D-Koszul [[216,12,d]], d in [8,12]` (D12, `Full R=8` AVX2)** | **`3 / 50,000`** | **`6.25e-7`** | `[2.13e-7, 1.84e-6]` | **`0.00%`** | `6,756` | `3,679 / 5,061 / 6,070 / 8,070` (blk) |
| **`4D-Koszul [[180,12,d]], d in [8,10]` (D12, `Full R=8` AVX2)** | **`13 / 50,000`** | **`2.71e-6`** | `[1.58e-6, 4.63e-6]` | **`0.00%`** | `5,630` | `3,172 / 4,353 / 5,312 / 7,027` (blk) |
| **`4D-Koszul [[216,12,d]], d in [8,12]` (D12, `Stream W=3` AVX2)** | **`17 / 50,000`** | **`3.54e-6`** | `[2.21e-6, 5.67e-6]` | **`0.00%`** | `2,206` | `1,085 / 5,304 / 11,288 / 14,068` (step) |
| **`4D-Koszul [[180,12,d]], d in [8,10]` (D12, `Stream W=3` AVX2)** | `29 / 50,000` | **`6.04e-6`** | `[4.21e-6, 8.68e-6]` | **`0.00%`** | `1,838` | `789 / 3,742 / 8,247 / 11,657` (step) |
| **`4D-Koszul [[144,12,8]]` (D12, `Stream W=3` AVX2)** | `57 / 50,000` | **`1.19e-5`** | `[9.17e-6, 1.54e-5]` | **`0.00%`** | `1,471` | `640 / 2,583 / 6,674 / 10,238` (step) |
| **`4D-Koszul [[216,12,d]], d in [8,12]` (D12, `Stream W=2` AVX2)** | `139 / 50,000` | **`2.90e-5`** | `[2.46e-5, 3.42e-5]` | **`0.00%`** | `1,373` | `580 / 2,950 / 5,926 / 8,168` (step) |
| `MS [[96,6,8]]` (D8, `Stream W=2` AVX2) | `74 / 50,000` | `3.09e-5` | `[2.46e-5, 3.87e-5]` | `0.00%` | `409` | **`123 / 205 / 372 / 1,333`** (step) |
| **`4D-Koszul [[144,12,8]]` (D12, `Stream W=2` AVX2)** | `227 / 50,000` | `4.74e-5` | `[4.16e-5, 5.40e-5]` | `0.00%` | `915` | `298 / 1,136 / 3,075 / 4,450` (step) |
| `IBM Gross [[144,12,12]]` (D7, `Stream W=2` AVX2) | `610 / 50,000` | `8.52e-5` | `[7.87e-5, 9.23e-5]` | `0.00%` | `430` | `103 / 240 / 867 / 1,727` (step) |
| `IBM Gross [[144,12,12]]` (D7, `Full R=12` AVX2) | `34 / 50,000` | `4.72e-6` | `[3.38e-6, 6.60e-6]` | **`0.00%`** | `3,006` | `1,125 / 1,622 / 2,484 / 7,435` (blk) |
| *Ref (v0.1):* `IBM Gross` (D7, `Full R=12` Hybrid+OSD) | `32 / 50,000` | `4.45e-6` | `[3.15e-6, 6.28e-6]` | `1.33%` | `1,559` | `679 / 4,530 / 20,796 / —` (blk) |

---

## Reviewer Hardening (`v0.3.0`): External `BpLsdDecoder`, Bit-Exact `INT6` RTL Model & Superconducting `SI1000`

Full audited JSON is stored in [`docs/v03_reviewer_audit.json`](docs/v03_reviewer_audit.json) (`scripts/run_v03_reviewer_audit.py`).

![koszul4d-qec v0.3.0 Reviewer Hardening](docs/benchmark_v03_reviewer_audit.png)

### 1. Head-to-Head vs External `ldpc.BpLsdDecoder` (v2.4.1, LSD-0) & Same-Budget Decimation Ablation (`p = 0.0020`)

| Target Code & Mode (`p = 0.0020`) | Decoder (`64` max SIMD iters vs `BpLsdDecoder iter=30`) | Fails / Shots | $\varepsilon_L$ `[95% CI]` | LSD/OSD % | 1-Thread `p50 / p95 / p99` (µs) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`IBM Gross [[144,12,12]]` Full `R=12`** | External `ldpc.BpLsdDecoder` (LSD-0) | `4 / 10,000` | `2.78e-6` `[1.08e-6, 7.14e-6]` | `14.73%` | `8,645 / 59,919 / 67,534` |
| **`IBM Gross [[144,12,12]]` Full `R=12`** | Ablation: AVX2 4-Wave Relay-BP (`0` Decim) | `13 / 20,000` | `4.52e-6` `[2.64e-6, 7.73e-6]` | **`0.00%`** | **`780 / 1,196 / 3,531`** (**`19.1×` faster `p99`**) |
| **`IBM Gross [[144,12,12]]` Full `R=12`** | AVX2 2-Wave + 2-Level Guided Decimation | `15 / 20,000` | `5.21e-6` `[3.16e-6, 8.60e-6]` | **`0.00%`** | `922 / 1,471 / 3,947` (**`17.1×` faster `p99`**) |
| **`4D-Koszul [[144,12,8]]` Stream `W=2`** | External `ldpc.BpLsdDecoder` (LSD-0) | `26 / 5,000` | `5.43e-5` `[3.71e-5, 7.96e-5]` | `51.69%` | `35,130 / 45,077 / 50,803` |
| **`4D-Koszul [[144,12,8]]` Stream `W=2`** | Ablation: AVX2 4-Wave Relay-BP (`0` Decim) | `98 / 20,000` | `5.12e-5` `[4.20e-5, 6.23e-5]` | **`0.00%`** | `315 / 1,036 / 3,376` |
| **`4D-Koszul [[144,12,8]]` Stream `W=2`** | **AVX2 2-Wave + 2-Level Guided Decimation** | **`94 / 20,000`** | **`4.91e-5`** `[4.01e-5, 6.00e-5]` | **`0.00%`** | **`342 / 1,126 / 3,246`** (**`15.7×` faster `p99`, `103×` `p50`**) |
| **`MS [[96,6,8]]` Stream `W=2`** | External `ldpc.BpLsdDecoder` (LSD-0) | `4 / 5,000` | `1.67e-5` `[6.48e-6, 4.29e-5]` | `26.29%` | `748 / 9,903 / 11,322` |
| **`MS [[96,6,8]]` Stream `W=2`** | AVX2 2-Wave + 2-Level Guided Decimation | `25 / 20,000` | `2.61e-5` `[1.77e-5, 3.85e-5]` | **`0.00%`** | **`76 / 136 / 363`** (**`31.2×` faster `p99`**) |

### 2. Bit-Exact Fixed-Point `INT6` (`[-31, +31]`, Zero `FP32`, Shift-Add Only, `20,000` Shots)

Every wire message (`q_v2c`, `r_c2v`, `prior`) is strictly saturated 6-bit signed integer `[-31, +31]`, $\alpha = a/8$ (`(mag * a + 4) >> 3`), and $\gamma = g/16$ (`4`-bit signed). The rightmost column reports **idealized cycle-count projections** assuming a pipelined 4-cycle/iteration schedule at `250 MHz` (`16 ns/iter`); physical FPGA synthesis, place-and-route, and post-route $F_{\max}$ measurement remain future work:

| Target (`20,000` shots each) | `INT6` Fails / 20k | `INT6` $\varepsilon_L$ (vs `FP32` AVX2) | `INT6` Conv | `INT6` Iters `mean / p50 / p95 / p99` | Est. 250 MHz FPGA `mean / p99` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MS [[96,6,8]]` `W=2`, `p=0.0010`** | **`0 / 20,000`** | **`< 4.00e-6`** (`FP32: <1.60e-6`) | `100.00%` | **`2.8 / 3.0 / 4.0 / 6.0`** | **`~45 ns / ~96 ns`** |
| **`MS [[96,6,8]]` `W=2`, `p=0.0020`** | `21 / 20,000` | **`2.19e-5`** (`FP32: 3.09e-5`) | `99.93%` | **`4.1 / 3.0 / 6.0 / 24.0`** | **`~66 ns / ~384 ns`** |
| **`4D-Koszul [[144,12,8]]` `W=2`, `p=0.0010`** | **`1 / 20,000`** | **`5.21e-7`** (`FP32: 2.08e-7`) | `99.97%` | **`4.0 / 3.0 / 6.0 / 23.0`** | **`~64 ns / ~368 ns`** |
| **`4D-Koszul [[144,12,8]]` `W=2`, `p=0.0020`** | `111 / 20,000` | `5.80e-5` (`FP32: 4.74e-5`) | `98.70%` | `7.6 / 5.0 / 26.0 / 64.0` | **`~122 ns` mean** (`~1.02 µs` p99) |
| **`IBM Gross [[144,12,12]]` `R=12`, `p=0.0020`** | **`14 / 20,000`** | **`4.86e-6`** (`FP32: 4.72e-6`) | `99.89%` | **`5.4 / 5.0 / 8.0 / 15.0`** | **`~86 ns / ~240 ns`** |

### 3. Superconducting `SI1000` Noise Model (`2Q=p`, `1Q/idle=p/10`, `meas/reset/res-idle=2p`, `20,000` Shots)

Under realistic superconducting `SI1000`, idle decoherence during CNOT ticks drops to `p/10` while readout/reset errors rise to `2p`, amplifying the advantage of two-sided 4D metachecks:

| Code & Mode (`SI1000`, all `0.00%` OSD AVX2) | `p = 0.0015` Fails / 20k | `p = 0.0015` $\varepsilon_L$ | `p = 0.0020` Fails / 20k | `p = 0.0020` $\varepsilon_L$ `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| **`4D-Koszul [[180,12,<=10]]` (D12, `Stream W=3`)** | **`0 / 20,000`** | **`< 2.00e-6`** | **`4 / 20,000`** | **`2.08e-6`** `[8.10e-7, 5.36e-6]` (**`6.7×` below Gross `R=12`**) |
| **`4D-Koszul [[144,12,8]]` (D12, `Stream W=3`)** | **`1 / 20,000`** | **`5.21e-7`** | **`12 / 20,000`** | **`6.25e-6`** `[3.58e-6, 1.09e-5]` (**`2.2×` below Gross `R=12`**) |
| **`4D-Koszul [[144,12,8]]` (D12, `Stream W=2`)** | **`1 / 20,000`** | **`5.21e-7`** (**`71×` below Gross `W=2`**) | `41 / 20,000` | **`2.14e-5`** `[1.58e-5, 2.90e-5]` (**`2.3×` below MS `W=2`**) |
| `MS [[96,6,8]]` (D8, `Stream W=2`) | `11 / 20,000` | `1.15e-5` | `48 / 20,000` | `5.01e-5` `[3.78e-5, 6.64e-5]` |
| `IBM Gross [[144,12,12]]` (D7, `Full R=12`) | `4 / 20,000` | `1.39e-6` | `40 / 20,000` | `1.39e-5` `[1.02e-5, 1.89e-5]` |
| `IBM Gross [[144,12,12]]` (D7, `Stream W=2`) | `106 / 20,000` | `3.69e-5` | `511 / 20,000` | `1.80e-4` `[1.65e-4, 1.96e-4]` |

---

## Reproduce the benchmarks

After the [quick start](#quick-start), run the 50,000-shot comparison and regenerate its figures.

```bash
PYTHONPATH=python python scripts/run_v02_avx2_showdown.py
python scripts/generate_plots.py
```

---

## Prior Art & References

1. **Microsoft Quantum 4D Single-Shot Codes:** D. Aasen, M. B. Hastings, V. Kliuchnikov, K. M. Svore et al., *"A Topologically Fault-Tolerant Quantum Computer with Four Dimensional Geometric Codes"*, *arXiv:2506.15130* (2025) — 4D Hadamard lattice `[[96, 6, 8]]` with weight-6 checks, depth-8 syndrome extraction, single-shot error correction, and fold-transversal Clifford gates.
2. **4D Abelian Multi-Cycle Codes:** H.-K. Lin, P. K. Lim, A. A. Kovalev, and L. P. Pryadko, *"Abelian multi-cycle codes for single-shot error correction"*, *arXiv:2506.16910* (2025) — 4D quotient single-shot family (`[[42,6,4]]`, `[[66,6,6]]`, `[[96,6,8]]`).
3. **IBM Bivariate Bicycle Codes:** S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, and T. J. Yoder, *"High-threshold and low-overhead fault-tolerant quantum memory"*, *Nature* **627**, 778–782 (2024) — `IBM Gross [[144, 12, 12]]`, `IBM BB [[72, 12, 6]]`, and Depth-7 interleaved syndrome extraction.
4. **Disordered-Memory Relay-BP:** T. Müller, T. Alexander, M. E. Beverland, M. Bühler, B. R. Johnson, T. Maurer, and D. Vandeth, *"Improved belief propagation is sufficient for real-time decoding of quantum memory"*, *arXiv:2506.01779* (2025) — disordered negative memory strength $\gamma_v \in [-0.24, +0.66]$ enabling OSD-free belief propagation.
5. **Localized Statistics Decoding (LSD):** T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille, and J. Roffe, *"Localized statistics decoding for quantum low-density parity-check codes"*, *arXiv:2406.18655* (2024) — parallel cluster-based qLDPC decoder implemented in `ldpc.BpLsdDecoder`.

6. **Koszul formulation of AMC:** F. A. Mian, O. Gwilliam, and S. Krastanov, *Multivariate Multicycle Codes for Complete Single-Shot Decoding*, [arXiv:2601.18879v3](https://arxiv.org/abs/2601.18879v3) (2026).

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
