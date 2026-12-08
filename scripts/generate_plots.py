"""Generate v0.2.0 publication-quality 2-panel figure from docs/v02_avx2_showdown.json + docs/high_stat_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    v02_path = root / "docs" / "v02_avx2_showdown.json"
    v01_path = root / "docs" / "high_stat_results.json"
    out_path = root / "docs" / "benchmark_v02_avx2_showdown.png"

    with v02_path.open("r", encoding="utf-8") as f:
        s02 = json.load(f)["series"]
    with v01_path.open("r", encoding="utf-8") as f:
        s01 = json.load(f)["series"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.2,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # -------------------------------------------------------------------------
    # Panel A: 50k-shot Live Stim 1.16 Logical Error Rate (AVX2 Zero-OSD Showdown)
    # -------------------------------------------------------------------------
    curves = [
        (s02, "koszul216_full_avx2", "4D-Koszul [[216,12,12]] (D12, Full R=8 AVX2 Zero-OSD)",  "#1e3a8a", "*", "-",  2.4),
        (s02, "koszul216_w3_avx2",   "4D-Koszul [[216,12,12]] (D12, Stream W=3 AVX2 Zero-OSD)"," #1d4ed8".strip(), "o", "-", 2.2),
        (s02, "koszul180_w3_avx2",   "4D-Koszul [[180,12,10]] (D12, Stream W=3 AVX2 Zero-OSD)", "#0f766e", "s", "--", 2.0),
        (s02, "koszul144_w2_avx2",   "4D-Koszul [[144,12,8]]  (D12, Stream W=2 AVX2 Zero-OSD)", "#0284c7", "^", "-",  2.0),
        (s02, "ms96_w2_avx2",        "MS 4D-Had [[96,6,8]]    (D8,  Stream W=2 AVX2 Zero-OSD)", "#d97706", "v", "--", 1.9),
        (s02, "gross144_w2_avx2",    "IBM Gross [[144,12,12]] (D7,  Stream W=2 AVX2 Zero-OSD)", "#dc2626", "X", ":",  2.0),
        (s02, "gross144_full_avx2",  "IBM Gross [[144,12,12]] (D7,  Full R=12 AVX2 Zero-OSD)",  "#1e293b", "D", "-.", 1.9),
    ]

    for src, key, label, color, marker, ls, lw in curves:
        pts = src[key]["points"]
        xs, ys, ylo, yhi = [], [], [], []
        for pt in pts:
            if pt["fails"] > 0 and pt["eps_L"] > 0:
                xs.append(pt["p_circ"])
                ys.append(pt["eps_L"])
                ylo.append(max(pt["eps_L"] - pt["eps_L_ci95"][0], 0.0))
                yhi.append(max(pt["eps_L_ci95"][1] - pt["eps_L"], 0.0))
        if xs:
            ax1.errorbar(
                xs, ys, yerr=[ylo, yhi], color=color, marker=marker, linestyle=ls,
                linewidth=lw, markersize=6.2, capsize=3.0, elinewidth=1.05, label=label, zorder=4,
            )

    ax1.set_yscale("log")
    ax1.set_xlabel("Physical gate-level depolarizing error rate $p$")
    ax1.set_ylabel(r"Logical error rate per qubit per round $\varepsilon_L$ (95% Wilson CI)")
    ax1.set_title("A. 50,000-Shot Live Stim 1.16 Showdown (All 100% Zero-OSD AVX2)")
    ax1.set_xticks([0.001, 0.0015, 0.002, 0.003])
    ax1.set_xticklabels(["0.0010", "0.0015", "0.0020", "0.0030"])
    ax1.set_ylim(3e-8, 6e-3)
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.annotate(
        "4D-Koszul [[216,12,12]] Full R=8:\n7.5x lower $\\varepsilon_L$ than IBM Gross R=12\n(0% OSD, 1.5x fewer rounds)",
        xy=(0.0020, 6.25e-7),
        xytext=(0.00208, 1.1e-7),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.3, connectionstyle="arc3,rad=0.12"),
        fontsize=7.9, fontweight="bold", color="#1e3a8a",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#93c5fd", alpha=0.95),
    )
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.94, edgecolor="#cbd5e1")

    # -------------------------------------------------------------------------
    # Panel B: Single-Thread p99 Tail-Latency Collapse at p = 0.0020 (Serial/OSD vs AVX2 Zero-OSD)
    # -------------------------------------------------------------------------
    def gp(src, key, p_t):
        for pt in src[key]["points"]:
            if abs(pt["p_circ"] - p_t) < 1e-6:
                return pt
        raise KeyError((key, p_t))

    pairs = [
        ("MS [[96,6,8]]\nStream W=2",            gp(s01, "ms96_stream_w2_zero",      0.0020)["lat_step_p99_us"],  gp(s02, "ms96_w2_avx2",       0.0020)["lat_step_p99_us"]),
        ("IBM Gross [[144,12,12]]\nStream W=2", gp(s01, "gross144_stream_w2_zero",  0.0020)["lat_step_p99_us"],  gp(s02, "gross144_w2_avx2",   0.0020)["lat_step_p99_us"]),
        ("IBM Gross [[144,12,12]]\nFull R=12",  gp(s01, "gross144_full_r12_hybrid", 0.0020)["lat_block_p99_us"], gp(s02, "gross144_full_avx2", 0.0020)["lat_block_p99_us"]),
        ("4D-Koszul [[144,12,8]]\nStream W=2",  gp(s01, "koszul144_stream_w2_zero", 0.0020)["lat_step_p99_us"],  gp(s02, "koszul144_w2_avx2",  0.0020)["lat_step_p99_us"]),
        ("4D-Koszul [[180,12,10]]\nFull R=8",   gp(s01, "gross144_full_r12_hybrid", 0.0020)["lat_block_p99_us"], gp(s02, "koszul180_full_avx2",0.0020)["lat_block_p99_us"]),
        ("4D-Koszul [[216,12,12]]\nFull R=8",   gp(s01, "gross144_full_r12_hybrid", 0.0020)["lat_block_p99_us"], gp(s02, "koszul216_full_avx2",0.0020)["lat_block_p99_us"]),
    ]

    # Wait: for [[180]] and [[216]] don't borrow Gross serial bar — show 4 exact before/after pairs + [[180]]/[[216]] AVX2 cleanly!
    pairs_clean = [
        ("MS [[96,6,8]]\nStream W=2",            gp(s01, "ms96_stream_w2_zero",      0.0020)["lat_step_p99_us"],  gp(s02, "ms96_w2_avx2",       0.0020)["lat_step_p99_us"]),
        ("IBM Gross [[144,12,12]]\nStream W=2", gp(s01, "gross144_stream_w2_zero",  0.0020)["lat_step_p99_us"],  gp(s02, "gross144_w2_avx2",   0.0020)["lat_step_p99_us"]),
        ("IBM Gross [[144,12,12]]\nFull R=12",  gp(s01, "gross144_full_r12_hybrid", 0.0020)["lat_block_p99_us"], gp(s02, "gross144_full_avx2", 0.0020)["lat_block_p99_us"]),
        ("4D-Koszul [[144,12,8]]\nStream W=2",  gp(s01, "koszul144_stream_w2_zero", 0.0020)["lat_step_p99_us"],  gp(s02, "koszul144_w2_avx2",  0.0020)["lat_step_p99_us"]),
        ("4D-Koszul [[180,12,10]]\nStream W=2", None,                                                             gp(s02, "koszul180_w2_avx2",  0.0020)["lat_step_p99_us"]),
        ("4D-Koszul [[216,12,12]]\nFull R=8",   None,                                                             gp(s02, "koszul216_full_avx2",0.0020)["lat_block_p99_us"]),
    ]

    y = np.arange(len(pairs_clean))
    h = 0.36
    ax2.set_xscale("log")

    old_vals = [p[1] if p[1] is not None else 0 for p in pairs_clean]
    new_vals = [p[2] for p in pairs_clean]

    for i, (lbl, ov, nv) in enumerate(pairs_clean):
        if ov is not None:
            ax2.barh(i - h / 2, ov, height=h, color="#94a3b8", alpha=0.85,
                     label="v0.1 Serial Relay-BP / Hybrid+OSD" if i == 0 else "")
            ax2.barh(i + h / 2, nv, height=h, color="#1d4ed8", alpha=0.92,
                     label="v0.2 AVX2 8-Lane Ensemble (0% OSD)" if i == 0 else "")
            sp = ov / nv
            ax2.text(ov * 1.12, i - h / 2, f"{ov/1000:.2f} ms", va="center", fontsize=8.0, color="#475569")
            ax2.text(nv * 1.12, i + h / 2, f"{nv/1000:.2f} ms ({sp:.1f}x faster)", va="center",
                     fontsize=8.1, fontweight="bold", color="#1e3a8a")
        else:
            ax2.barh(i, nv, height=h * 1.15, color="#0f766e", alpha=0.92,
                     label="v0.2 New d=10-12 4D-Koszul (0% OSD)" if i == 4 else "")
            ax2.text(nv * 1.12, i, f"{nv/1000:.2f} ms (0% OSD)", va="center",
                     fontsize=8.1, fontweight="bold", color="#0f766e")

    ax2.set_yticks(y)
    ax2.set_yticklabels([p[0] for p in pairs_clean], fontsize=8.4)
    ax2.set_ylim(len(pairs_clean) - 0.4, -1.35)
    ax2.set_xlim(100, max(old_vals) * 14.0)
    ax2.set_xlabel("Single-thread p99 decode latency at p = 0.0020 (microseconds, log scale)")
    ax2.set_title("B. 8x-12x Tail-Latency Collapse via AVX2 Parallel-Ensemble (0% OSD)")
    ax2.grid(True, axis="x", which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    fig.suptitle(
        "koszul4d-qec v0.2.0: 4-Cycle-Free 4D-Koszul Codes (d=8..12) + AVX2 Zero-OSD Engine vs IBM Gross & Microsoft",
        fontsize=12.4, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    print(f"Saved v0.2.0 figure to {out_path}")


if __name__ == "__main__":
    main()
