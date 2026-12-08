"""Generate v0.3.0 3-panel reviewer-hardening figure from docs/v03_reviewer_audit.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    data_path = root / "docs" / "v03_reviewer_audit.json"
    out_path = root / "docs" / "benchmark_v03_reviewer_audit.png"

    with data_path.open("r", encoding="utf-8") as f:
        d = json.load(f)

    pa = d["part_a_bplsd_and_ablation"]
    pb = d["part_b_int6_fixed_point"]
    pc = d["part_c_si1000"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # -------------------------------------------------------------------------
    # Panel A: p99 Tail Latency vs External SOTA ldpc.BpLsdDecoder (p = 0.0020)
    # -------------------------------------------------------------------------
    items_a = [
        ("MS [[96,6,8]]\nStream W=2",            pa["ms96_w2_p002"]),
        ("4D-Koszul [[144,12,8]]\nStream W=2",  pa["koszul144_w2_p002"]),
        ("IBM Gross [[144,12,12]]\nFull R=12",  pa["gross144_full_r12_p002"]),
    ]
    y = np.arange(len(items_a))
    h = 0.25
    ax1.set_xscale("log")
    for i, (lbl, entry) in enumerate(items_a):
        lsd = entry["bplsd"]["p99_us"]
        w4 = entry["ablation_4w_nodecim"]["p99_us"]
        ch = entry["champion_2w_2decim"]["p99_us"]
        ax1.barh(i - h, lsd, height=h, color="#dc2626", alpha=0.82, label="External ldpc.BpLsdDecoder (LSD-0)" if i == 0 else "")
        ax1.barh(i,     w4,  height=h, color="#64748b", alpha=0.85, label="AVX2 4-Wave Relay-BP (0 Decim, 0% OSD)" if i == 0 else "")
        ax1.barh(i + h, ch,  height=h, color="#1d4ed8", alpha=0.92, label="AVX2 2W+2-Decim (0% OSD)" if i == 0 else "")
        sp = lsd / ch
        ax1.text(lsd * 1.12, i - h, f"{lsd/1000:.1f} ms", va="center", fontsize=7.8, color="#991b1b")
        ax1.text(ch * 1.12,  i + h, f"{ch/1000:.2f} ms ({sp:.1f}x faster)", va="center", fontsize=7.9, fontweight="bold", color="#1e3a8a")

    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in items_a], fontsize=8.5)
    ax1.set_ylim(len(items_a) - 0.45, -1.05)
    ax1.set_xlim(100, 6e5)
    ax1.set_xlabel("Single-thread p99 latency at p = 0.0020 (us, log)")
    ax1.set_title("A. vs External ldpc.BpLsdDecoder (15x-31x Faster p99)")
    ax1.grid(True, axis="x", which="both", linestyle=":", alpha=0.45)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # -------------------------------------------------------------------------
    # Panel B: Bit-Exact INT6 Fixed-Point ([-31,+31], 0 FP32) Iteration Budget
    # -------------------------------------------------------------------------
    items_b = [
        ("MS [[96,6,8]]\nW=2 p=0.001",        pb["ms96_w2_p0010"]["int6"]),
        ("MS [[96,6,8]]\nW=2 p=0.002",        pb["ms96_w2_p0020"]["int6"]),
        ("4D-Koszul [[144]]\nW=2 p=0.001",    pb["koszul144_w2_p0010"]["int6"]),
        ("4D-Koszul [[144]]\nW=2 p=0.002",    pb["koszul144_w2_p0020"]["int6"]),
        ("IBM Gross [[144]]\nR=12 p=0.002",   pb["gross144_full_p0020"]["int6"]),
    ]
    yb = np.arange(len(items_b))
    hb = 0.34
    for i, (lbl, it) in enumerate(items_b):
        im, i99 = it["iter_mean"], it["iter_p99"]
        # FPGA 250 MHz @ 4 cycles/iter = 16 ns/iter
        ax2.barh(i - hb / 2, im,  height=hb, color="#0f766e", alpha=0.90, label="INT6 Mean iters (16 ns/iter @ 250 MHz)" if i == 0 else "")
        ax2.barh(i + hb / 2, i99, height=hb, color="#0f766e", alpha=0.35, hatch="///", edgecolor="#0f766e", label="INT6 p99 iters (0% OSD, 0 FP32)" if i == 0 else "")
        ax2.text(im + 1.0,  i - hb / 2, f"{im:.1f} it (~{im*16:.0f} ns)", va="center", fontsize=7.6, fontweight="bold", color="#134e4a")
        ax2.text(i99 + 1.0, i + hb / 2, f"{i99:.0f} it (~{i99*16:.0f} ns)", va="center", fontsize=7.6, color="#334155")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in items_b], fontsize=8.2)
    ax2.set_ylim(len(items_b) - 0.4, -1.25)
    ax2.set_xlim(0, 96)
    ax2.set_xlabel("Bit-exact INT6 BP iterations (FPGA est. @ 4 cyc/it, 250 MHz)")
    ax2.set_title("B. Bit-Exact INT6 ([-31,+31]) Hardware Iteration Budget")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    # -------------------------------------------------------------------------
    # Panel C: Superconducting SI1000 Noise Model (p = 0.0015 & 0.0020, 20k shots)
    # -------------------------------------------------------------------------
    si_items = [
        ("4D-Koszul [[180]]\nW=3 (D12)",  "koszul180_w3_si1000",  "#1e3a8a"),
        ("4D-Koszul [[144]]\nW=3 (D12)",  "koszul144_w3_si1000",  "#1d4ed8"),
        ("4D-Koszul [[144]]\nW=2 (D12)",  "koszul144_w2_si1000",  "#0284c7"),
        ("MS [[96,6,8]]\nW=2 (D8)",       "ms96_w2_si1000",       "#d97706"),
        ("IBM Gross [[144]]\nR=12 (D7)",  "gross144_full_si1000", "#1e293b"),
        ("IBM Gross [[144]]\nW=2 (D7)",   "gross144_w2_si1000",   "#dc2626"),
    ]
    yc = np.arange(len(si_items))
    ax3.set_xscale("log")
    for i, (lbl, key, col) in enumerate(si_items):
        # Plot p = 0.0020 (20,000 shots) with exact 95% Wilson error bars!
        pt = [p for p in pc[key]["points"] if abs(p["p_circ"] - 0.0020) < 1e-6][0]
        eps = pt["eps_L"]
        lo, hi = pt["eps_L_ci95"]
        ax3.barh(i, eps, height=0.55, color=col, alpha=0.88)
        ax3.errorbar([eps], [i], xerr=[[max(eps - lo, 0)], [max(hi - eps, 0)]], fmt="none", ecolor="#0f172a", capsize=3, lw=1.2)
        ax3.text(hi * 1.18, i, f"{eps:.2e}", va="center", fontsize=8.0, fontweight="bold", color=col)

    ax3.set_yticks(yc)
    ax3.set_yticklabels([x[0] for x in si_items], fontsize=8.3)
    ax3.invert_yaxis()
    ax3.set_xlim(5e-7, 2e-3)
    ax3.set_xlabel(r"SI1000 $\varepsilon_L$ at $p = 0.0020$ (20k shots, 95% Wilson CI)")
    ax3.set_title("C. Superconducting SI1000 (p=0.0020, 0% OSD AVX2)")
    ax3.grid(True, axis="x", which="both", linestyle=":", alpha=0.45)

    fig.suptitle(
        "koszul4d-qec v0.3.0 Reviewer Hardening: External BpLsdDecoder, Bit-Exact INT6 Hardware Model & Superconducting SI1000",
        fontsize=12.0, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    print(f"Saved v0.3.0 figure to {out_path}")


if __name__ == "__main__":
    main()
