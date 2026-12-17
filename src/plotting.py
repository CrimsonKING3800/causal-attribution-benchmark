import argparse
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


PALETTE = {
    "oracle_mean": "#222222",
    "ig": "#1f77b4",
    "grad_x_input": "#ff7f0e",
    "raw_attn": "#d62728",
    "rollout": "#9467bd",
    "random": "#7f7f7f",
}

LABELS = {
    "oracle_mean": "Causal Oracle (MeanAbl)",
    "ig": "Integrated Gradients",
    "grad_x_input": "Gradient × Input",
    "raw_attn": "Raw Last-Layer Attn",
    "rollout": "Attention Rollout",
    "random": "Random Baseline",
}


def generate_figures(
    results_dir: str = "results",
    figures_dir: str = "figures",
    show: bool = False,
) -> None:
    """Generate the 4 benchmark figures (300 DPI) from pickled evaluation outputs."""
    os.makedirs(figures_dir, exist_ok=True)

    with open(os.path.join(results_dir, "token_benchmark_results.pkl"), "rb") as f:
        tok_res = pickle.load(f)
    with open(os.path.join(results_dir, "head_patching_results.pkl"), "rb") as f:
        head_res = pickle.load(f)

    ioi_records, ret_records = tok_res["ioi"], tok_res["retrieval"]
    ioi_heads, ret_heads = head_res["ioi"], head_res["retrieval"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })

    # ==========================================================================
    # FIGURE 1: Layer-by-Head Causal Patching vs. Sink/Delimiter Attention Illusion
    # ==========================================================================
    fig, axes = plt.subplots(
        2, 3, figsize=(18.2, 9.6),
        gridspec_kw={"width_ratios": [1.08, 1.08, 1.15], "wspace": 0.42, "hspace": 0.30},
    )
    switch_heads = [(12, 1), (9, 9), (11, 1)]

    ioi_annots = {
        (19, 1): (10, -2),
        (22, 14): (10, -2),
        (18, 9): (10, -2),
        (18, 6): (-52, 36),
        (10, 8): (-52, 16),
    }
    ret_annots = {
        (12, 1): (10, -2),
        (17, 12): (10, -2),
        (9, 9): (10, -2),
        (11, 1): (10, -2),
        (1, 4): (-58, 42),
        (7, 11): (-58, 22),
        (21, 3): (-58, 62),
    }

    for row, (short_title, hdata, annot_offsets) in enumerate([
        ("IOI (N=160)", ioi_heads, ioi_annots),
        ("Retrieval (N=160)", ret_heads, ret_annots),
    ]):
        c_sgn = hdata["causal_signed"]
        c_abs = hdata["causal_abs"]
        sd_attn = (hdata["sink_last"] + hdata["delim_last"]) * 100.0
        vmax_c = np.max(np.abs(c_sgn))

        # Col 0: Signed Causal Patching Heatmap
        ax0 = axes[row, 0]
        im0 = ax0.imshow(c_sgn, aspect="auto", cmap="RdBu_r", vmin=-vmax_c, vmax=vmax_c, origin="lower")
        ax0.set_title(f"{short_title}: Causal Patching (Δ LD)")
        ax0.set_ylabel("Layer (0–23)")
        ax0.set_xlabel("Attention Head (0–15)")
        ax0.set_xticks(range(0, 16, 2))
        ax0.set_yticks(range(0, 24, 4))
        cbar0 = plt.colorbar(im0, ax=ax0, fraction=0.046, pad=0.03)
        cbar0.set_label("+ Supports / − Suppresses", fontsize=8.5)
        for (l, h) in switch_heads:
            ax0.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, edgecolor="#ffd700", lw=1.9))

        # Col 1: Sink + Delimiter Attention Heatmap
        ax1 = axes[row, 1]
        im1 = ax1.imshow(sd_attn, aspect="auto", cmap="magma", vmin=0, vmax=100, origin="lower")
        ax1.set_title(f"{short_title}: Sink + Delim Attn (%)")
        ax1.set_xlabel("Attention Head (0–15)")
        ax1.set_xticks(range(0, 16, 2))
        ax1.set_yticks(range(0, 24, 4))
        cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.03)
        cbar1.set_label("Attn to Pos 0 + Delims (%)", fontsize=8.5)
        for (l, h) in switch_heads:
            ax1.add_patch(Rectangle((h - 0.5, l - 0.5), 1, 1, fill=False, edgecolor="#00e5ff", lw=1.9))

        # Col 2: Scatter of Sink+Delim Attention vs |Causal Effect|
        ax2 = axes[row, 2]
        ax2.scatter(sd_attn.ravel(), c_abs.ravel(), s=18, alpha=0.42, color="#4a6fa5", edgecolors="none")
        sw_x = [sd_attn[l, h] for l, h in switch_heads]
        sw_y = [c_abs[l, h] for l, h in switch_heads]
        ax2.scatter(
            sw_x, sw_y, s=70, color="#e69f00", edgecolors="black", linewidths=0.9, zorder=5,
            label="Induction heads (L9H9, L11H1, L12H1)",
        )

        if row == 0:
            ax2.annotate(
                "L9H9, L11H1, L12H1\n(dormant sinks: 99% attn)",
                xy=(np.mean(sw_x), np.mean(sw_y)),
                xytext=(36, 0.68),
                fontsize=8.2, fontweight="bold", color="#8c5800",
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e1", ec="#e69f00", lw=0.9),
                arrowprops=dict(arrowstyle="->", color="#b37400", lw=1.0, connectionstyle="arc3,rad=0.18"),
            )

        for (l, h), (dx, dy) in annot_offsets.items():
            x, y = sd_attn[l, h], c_abs[l, h]
            is_sw = (l, h) in switch_heads
            ax2.annotate(
                f"L{l}H{h}", (x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=8.2, fontweight="bold" if is_sw else "normal",
                arrowprops=dict(arrowstyle="-", color="gray", lw=0.7),
            )

        ax2.set_title(f"{short_title}: Attention Illusion vs. Causality")
        ax2.set_xlabel("Sink + Delimiter Attention (%)")
        ax2.set_ylabel("|Causal Patching Effect| (Δ LD)")
        ax2.set_xlim(-3, 106)
        ax2.set_ylim(-0.06, c_abs.max() * 1.15)
        ax2.grid(alpha=0.25, linestyle="--")
        ax2.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        "GPT-2 Medium: Layer-by-Head Causal Circuits vs. Sink/Delimiter Attention",
        fontsize=14, fontweight="bold", y=0.99,
    )
    plt.savefig(os.path.join(figures_dir, "fig1_head_heatmaps.png"))
    if show:
        plt.show()
    else:
        plt.close(fig)

    # ==========================================================================
    # FIGURE 2: Quantitative Faithfulness (Spearman ρ, Comprehensiveness, Sufficiency)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.4), gridspec_kw={"wspace": 0.25, "hspace": 0.34})
    k_vals = [10, 20, 30]
    k_fracs = [0.10, 0.20, 0.30]
    methods_4 = ["ig", "raw_attn", "grad_x_input", "rollout"]
    methods_6 = ["oracle_mean", "ig", "raw_attn", "grad_x_input", "rollout", "random"]

    for row, (title, recs) in enumerate([("IOI (N=500)", ioi_records), ("Retrieval (N=512)", ret_records)]):
        # Col 0: Spearman |ρ| vs MeanAbl and ZeroAbl
        ax = axes[row, 0]
        x = np.arange(len(methods_4))
        w = 0.36
        m_means = [np.mean([r["spearman_mag"][m]["mean_abl"] for r in recs]) for m in methods_4]
        m_sems = [1.96 * np.std([r["spearman_mag"][m]["mean_abl"] for r in recs]) / np.sqrt(len(recs)) for m in methods_4]
        z_means = [np.mean([r["spearman_mag"][m]["zero_abl"] for r in recs]) for m in methods_4]
        z_sems = [1.96 * np.std([r["spearman_mag"][m]["zero_abl"] for r in recs]) / np.sqrt(len(recs)) for m in methods_4]

        ax.bar(x - w / 2, m_means, w, yerr=m_sems, capsize=3, color="#2b6cb0", label="vs. Mean Ablation")
        ax.bar(x + w / 2, z_means, w, yerr=z_sems, capsize=3, color="#ed8936", label="vs. Zero Ablation")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["IG", "Raw Attn", "Grad×In", "Rollout"], fontsize=9.5)
        ax.set_ylabel("Spearman |ρ| (± 95% CI)")
        ax.set_title(f"{title}: Rank Correlation")
        ax.set_ylim(-0.35, 0.45)
        ax.grid(axis="y", alpha=0.25, linestyle="--")
        if row == 0:
            ax.legend(fontsize=8.5, loc="upper right")

        # Col 1: Comprehensiveness (higher is better)
        ax = axes[row, 1]
        for m in methods_6:
            ys = [np.mean([r["comp"][m][f] for r in recs]) for f in k_fracs]
            ls = "--" if m in ("oracle_mean", "random") else "-"
            mk = "s" if m == "ig" else "o"
            lw = 2.4 if m == "ig" else 1.8
            ax.plot(k_vals, ys, marker=mk, linestyle=ls, linewidth=lw, color=PALETTE[m], label=LABELS[m])
        ax.set_xticks(k_vals)
        ax.set_xticklabels(["10%", "20%", "30%"])
        ax.set_xlabel("Top-k% Attributed Tokens Ablated")
        ax.set_ylabel("Logit Diff Drop (↑ more faithful)")
        ax.set_title(f"{title}: Comprehensiveness")
        ax.grid(alpha=0.25, linestyle="--")

        # Col 2: Sufficiency (lower is better)
        ax = axes[row, 2]
        for m in methods_6:
            ys = [np.mean([r["suff"][m][f] for r in recs]) for f in k_fracs]
            ls = "--" if m in ("oracle_mean", "random") else "-"
            mk = "s" if m == "ig" else "o"
            lw = 2.4 if m == "ig" else 1.8
            ax.plot(k_vals, ys, marker=mk, linestyle=ls, linewidth=lw, color=PALETTE[m], label=LABELS[m])
        ax.axhline(0, color="gray", lw=0.8, linestyle=":")
        ax.set_xticks(k_vals)
        ax.set_xticklabels(["10%", "20%", "30%"])
        ax.set_xlabel("Top-k% Attributed Tokens Retained")
        ax.set_ylabel("Logit Diff Drop (↓ more faithful)")
        ax.set_title(f"{title}: Sufficiency")
        ax.grid(alpha=0.25, linestyle="--")
        if row == 0:
            ax.legend(fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)

    fig.suptitle(
        "Attribution Faithfulness Benchmark vs. Causal Activation Patching (1,012 Prompts)",
        fontsize=13.5, fontweight="bold", y=0.99,
    )
    plt.savefig(os.path.join(figures_dir, "fig2_faithfulness_benchmark.png"))
    if show:
        plt.show()
    else:
        plt.close(fig)

    # ==========================================================================
    # FIGURE 3: Sink & Delimiter Mass Leakage vs. True Causal Mass
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), sharey=True, gridspec_kw={"wspace": 0.12})
    order_m = ["rollout", "raw_attn", "grad_x_input", "ig", "mean_abl", "zero_abl"]
    nice_names = [
        "Attention Rollout",
        "Raw Last-Layer Attn",
        "Gradient × Input",
        "Integrated Gradients",
        "Causal GT (MeanAbl)",
        "Causal GT (ZeroAbl)",
    ]

    for ax, (title, recs) in zip(axes, [("IOI (N=500)", ioi_records), ("Multi-Key Retrieval (N=512)", ret_records)]):
        sink = np.array([np.mean([r["mass_shares"][m]["sink_pos0"] for r in recs]) * 100 for m in order_m])
        delim = np.array([np.mean([r["mass_shares"][m]["delimiters"] for r in recs]) * 100 for m in order_m])
        crit = np.array([np.mean([r["mass_shares"][m]["task_critical"] for r in recs]) * 100 for m in order_m])
        other = np.clip(100.0 - sink - delim - crit, 0, 100)

        y = np.arange(len(order_m))[::-1]
        ax.barh(y, sink, color="#d62728", label="Sink Token (Pos 0)")
        ax.barh(y, delim, left=sink, color="#ff9800", label="Delimiters (, : ; =)")
        ax.barh(y, crit, left=sink + delim, color="#2ca02c", label="Task-Critical Tokens")
        ax.barh(y, other, left=sink + delim + crit, color="#d9d9d9", label="Other Content Tokens")

        ax.axhline(1.5, color="black", linestyle="--", lw=1.1)
        for yi, s_v, d_v, c_v in zip(y, sink, delim, crit):
            if s_v >= 10:
                ax.text(s_v / 2, yi, f"{s_v:.1f}%", va="center", ha="center", color="white", fontsize=8.3, fontweight="bold")
            if d_v >= 10:
                ax.text(s_v + d_v / 2, yi, f"{d_v:.1f}%", va="center", ha="center", color="white", fontsize=8.3, fontweight="bold")
            if c_v >= 10:
                ax.text(s_v + d_v + c_v / 2, yi, f"{c_v:.1f}%", va="center", ha="center", color="white", fontsize=8.3, fontweight="bold")

        ax.set_yticks(y)
        ax.set_yticklabels(nice_names, fontsize=9.5)
        ax.set_xlabel("Share of Total |Attribution| or |Causal Impact| (%)")
        ax.set_title(title)
        ax.set_xlim(0, 100)

    axes[1].legend(loc="upper center", bbox_to_anchor=(-0.06, -0.15), ncol=4, frameon=False, fontsize=9.5)
    fig.suptitle(
        "Where Explanations Look vs. Where Causal Computation Actually Happens",
        fontsize=13.5, fontweight="bold", y=1.02,
    )
    plt.savefig(os.path.join(figures_dir, "fig3_sink_delimiter_leakage.png"))
    if show:
        plt.show()
    else:
        plt.close(fig)

    # ==========================================================================
    # FIGURE 4: Multi-Key Positional Degradation (Slots 0 -> 7)
    # ==========================================================================
    slots = list(range(8))
    acc_s, ld_s = [], []
    rho_by_slot = {m: [] for m in methods_4}
    ci_by_slot = {m: [] for m in methods_4}

    for s in slots:
        sub = [r for r in ret_records if r["meta"]["key_slot"] == s]
        acc_s.append(np.mean([r["correct"] for r in sub]) * 100)
        ld_s.append(np.mean([r["clean_ld"] for r in sub]))
        for m in methods_4:
            vals = [r["spearman_mag"][m]["mean_abl"] for r in sub]
            rho_by_slot[m].append(np.mean(vals))
            ci_by_slot[m].append(1.96 * np.std(vals) / np.sqrt(len(vals)))

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.45]}
    )

    color_acc, color_ld = "#2b6cb0", "#c53030"
    l1 = ax_top.plot(slots, acc_s, marker="o", lw=2.2, color=color_acc, label="Retrieval Accuracy (%)")
    ax_top.set_ylabel("Accuracy (%)", color=color_acc)
    ax_top.tick_params(axis="y", labelcolor=color_acc)
    ax_top.set_ylim(65, 106)
    ax_top.grid(alpha=0.25, linestyle="--")

    ax_top2 = ax_top.twinx()
    ax_top2.spines["top"].set_visible(False)
    l2 = ax_top2.plot(slots, ld_s, marker="s", lw=2.0, linestyle="--", color=color_ld, label="Clean Logit Diff")
    ax_top2.set_ylabel("Mean Clean Logit Diff", color=color_ld)
    ax_top2.tick_params(axis="y", labelcolor=color_ld)
    ax_top2.set_ylim(0.5, 4.6)

    lines = l1 + l2
    ax_top.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=9)
    ax_top.set_title(
        "Multi-Key Positional Retrieval: Task Competence & Attribution Faithfulness Across Sequence Depth"
    )

    for m in methods_4:
        ys = np.array(rho_by_slot[m])
        es = np.array(ci_by_slot[m])
        lw = 2.6 if m == "ig" else 2.0
        ax_bot.plot(slots, ys, marker="o", lw=lw, color=PALETTE[m], label=LABELS[m])
        ax_bot.fill_between(slots, ys - es, ys + es, color=PALETTE[m], alpha=0.12)

    ax_bot.axhline(0, color="black", lw=0.9, linestyle=":")
    ax_bot.set_xticks(slots)
    ax_bot.set_xticklabels(
        [f"Slot {s}\n({'Earliest' if s == 0 else 'Latest' if s == 7 else f'Pair {s + 1}'})" for s in slots]
    )
    ax_bot.set_ylabel("Spearman |ρ| vs. MeanAbl (± 95% CI)")
    ax_bot.set_ylim(-0.62, 0.52)
    ax_bot.grid(alpha=0.25, linestyle="--")
    ax_bot.legend(loc="lower left", ncol=2, fontsize=9, frameon=True)

    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "fig4_positional_degradation.png"))
    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"Saved all 4 figures to {figures_dir}/:")
    for fn in sorted(os.listdir(figures_dir)):
        print("  -", fn)


def main():
    parser = argparse.ArgumentParser(description="Generate 300-DPI benchmark figures.")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    generate_figures(results_dir=args.results_dir, figures_dir=args.figures_dir, show=args.show)


if __name__ == "__main__":
    main()
