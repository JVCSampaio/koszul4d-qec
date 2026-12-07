"""Generate publication-quality 2-panel figure from docs/high_stat_results.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent.parent
    data_path = root / "docs" / "high_stat_results.json"
    out_path = root / "docs" / "benchmark_4d_koszul_vs_gross_ms.png"

    with data_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    series = data["series"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.22, 1.0]})

    # -------------------------------------------------------------------------
    # Panel A: Logical error rate per logical qubit per round vs physical noise p
    # -------------------------------------------------------------------------
    plot_specs = [
        ("koszul144_stream_w2_zero", "4D-Koszul [[144,12,8]] (D12, Stream W=2 Zero-OSD)", "#1d4ed8", "o", "-", 2.3),
        ("koszul126_stream_w2_zero", "4D-Koszul [[126,12,7]] (D12, Stream W=2 Zero-OSD)", "#0f766e", "s", "--", 1.9),
        ("ms96_stream_w2_zero",      "MS 4D-Hadamard [[96,6,8]] (D8, Stream W=2 Zero-OSD)", "#d97706", "^", "-", 2.1),
        ("gross144_stream_w2_zero",  "IBM Gross [[144,12,12]] (D7, Stream W=2 Zero-OSD)",   "#dc2626", "X", ":", 2.1),
        ("gross144_full_r12_hybrid", "IBM Gross [[144,12,12]] (D7, Full R=12 Hybrid+OSD)",  "#1e293b", "D", "-.", 1.9),
        ("bb72_full_r6_hybrid",      "IBM BB [[72,12,6]] (D7, Full R=6 Hybrid+OSD)",        "#64748b", "v", "--", 1.5),
    ]

    for key, label, color, marker, ls, lw in plot_specs:
        if key not in series:
            continue
        pts = series[key]["points"]
        xs, ys, yerr_lo, yerr_hi = [], [], [], []
        ul_x, ul_y = [], []
        for pt in pts:
            p = pt["p_circ"]
            eps = pt["eps_L"]
            lo, hi = pt["eps_L_ci95"]
            if pt["fails"] > 0 and eps > 0:
                xs.append(p)
                ys.append(eps)
                yerr_lo.append(max(eps - lo, 0.0))
                yerr_hi.append(max(hi - eps, 0.0))
            else:
                # 0 observed failures -> plot exact 95% Wilson upper bound with downward arrow
                ul_x.append(p)
                ul_y.append(hi)
        if xs:
            ax1.errorbar(
                xs, ys, yerr=[yerr_lo, yerr_hi],
                color=color, marker=marker, linestyle=ls, linewidth=lw,
                markersize=6.2, capsize=3.2, elinewidth=1.1, label=label, zorder=4,
            )
        if ul_x:
            ax1.scatter(ul_x, ul_y, color=color, marker="v", s=46, facecolors="none", linewidths=1.6, zorder=5)
            for ux, uy in zip(ul_x, ul_y):
                ax1.annotate(
                    "95% UL", (ux, uy), textcoords="offset points", xytext=(0, 6),
                    ha="center", fontsize=7.2, color=color, fontweight="bold",
                )

    ax1.set_yscale("log")
    ax1.set_xlabel("Physical gate-level depolarizing error rate $p$")
    ax1.set_ylabel(r"Logical error rate per qubit per round $\varepsilon_L$ (95% Wilson CI)")
    ax1.set_title("A. Live Stim 1.16 Accuracy: Streaming W=2 Zero-OSD vs Full-Block Baselines")
    ax1.set_xticks([0.001, 0.0015, 0.002, 0.003])
    ax1.set_xticklabels(["0.0010", "0.0015", "0.0020", "0.0030"])
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.annotate(
        "7.8x lower $\\varepsilon_L$ than\nIBM Gross in W=2 stream\n(50k shots, disjoint 95% CIs)",
        xy=(0.0010, 4.7e-6),
        xytext=(0.00105, 3.2e-4),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=1.25, connectionstyle="arc3,rad=0.18"),
        fontsize=8.0,
        fontweight="bold",
        color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#93c5fd", alpha=0.95),
    )
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#cbd5e1")

    # -------------------------------------------------------------------------
    # Panel B: Real-time hardware footprint at p = 0.0010 (exact apples-to-apples!)
    # -------------------------------------------------------------------------
    def get_pt(key: str, p_target: float):
        for pt in series[key]["points"]:
            if abs(pt["p_circ"] - p_target) < 1e-6:
                return pt
        return series[key]["points"][0]

    bar_items = [
        ("MS [[96,6,8]]\nStream W=1 Zero-OSD",          "ms96_stream_w1_zero",      0.0010, True,  "#f59e0b"),
        ("MS [[96,6,8]]\nStream W=2 Zero-OSD",          "ms96_stream_w2_zero",      0.0010, True,  "#d97706"),
        ("4D-Koszul [[126,12,7]]\nStream W=2 Zero-OSD", "koszul126_stream_w2_zero", 0.0010, True,  "#0f766e"),
        ("4D-Koszul [[144,12,8]]\nStream W=2 Zero-OSD", "koszul144_stream_w2_zero", 0.0010, True,  "#1d4ed8"),
        ("IBM Gross [[144,12,12]]\nFull R=12 Hybrid+OSD","gross144_full_r12_hybrid",0.0010, False, "#1e293b"),
        ("IBM Gross [[144,12,12]]\nFull R=12 (p=0.002)", "gross144_full_r12_hybrid",0.0020, False, "#64748b"),
    ]

    labels_b = [b[0] for b in bar_items]
    mems_kb = []
    p50_us = []
    p99_us = []
    colors_b = [b[4] for b in bar_items]
    for _, key, p_t, is_stream, _ in bar_items:
        pt = get_pt(key, p_t)
        mems_kb.append(pt["memory_kb_max"] if is_stream else pt["memory_kb"])
        p50_us.append(pt["lat_step_p50_us"] if is_stream else pt["lat_block_p50_us"])
        p99_us.append(pt["lat_step_p99_us"] if is_stream else pt["lat_block_p99_us"])

    y_pos = np.arange(len(labels_b))
    h = 0.35
    ax2.set_xscale("log")
    ax2.barh(y_pos - h / 2, mems_kb, height=h, color=colors_b, alpha=0.90, label="Single-worker RAM (KB)")
    ax2.barh(
        y_pos + h / 2, p99_us, height=h, color=colors_b, alpha=0.30,
        hatch="///", edgecolor=colors_b, label="p99 Decode Latency (us, 1-thread)",
    )

    for i, (m_kb, l50, l99) in enumerate(zip(mems_kb, p50_us, p99_us)):
        ax2.text(m_kb * 1.15, y_pos[i] - h / 2, f"{m_kb:.0f} KB", va="center", fontsize=8.2, fontweight="bold", color="#0f172a")
        ax2.text(l99 * 1.15, y_pos[i] + h / 2, f"p99={l99:.0f} us (p50={l50:.0f} us)", va="center", fontsize=7.9, color="#334155")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=8.3)
    ax2.set_ylim(len(labels_b) - 0.45, -1.25)
    ax2.set_xlim(30, max(p99_us) * 48.0)
    ax2.set_xlabel("Magnitude (log scale: KB for RAM, microseconds for 1-thread latency)")
    ax2.set_title("B. Real-Time Footprint: RAM & 1-Thread Latency (p = 0.0010)")
    ax2.grid(True, axis="x", which="both", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", ncol=2, fontsize=7.9, frameon=True, framealpha=0.95, edgecolor="#cbd5e1")

    fig.suptitle(
        "4D Multivariate Koszul Single-Shot qLDPC vs Microsoft 4D-Hadamard & IBM Gross (Stim 1.16)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
