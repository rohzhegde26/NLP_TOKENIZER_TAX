"""Publication-Ready Figures for Future Works 1, 2, 4, and 7."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 220,
})


def plot_fw4_extended_parity() -> None:
    per_lang_p = TABLES_DIR / "fw4_extended_per_language.csv"
    sum_p = TABLES_DIR / "fw4_extended_summary.csv"
    if not per_lang_p.exists():
        return
    df = pd.read_csv(per_lang_p)
    sdf = pd.read_csv(sum_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), gridspec_kw={"width_ratios": [1.65, 1.0]})

    # Left panel: Per-language parity across 21 non-English languages (SPARSE-INDIC vs Qwen2.5 vs o200k)
    sub_si = df[(df["tokenizer"].str.contains("SPARSE-INDIC")) & (df["language"] != "eng_Latn")].copy()
    sub_si = sub_si.sort_values("parity_ratio", ascending=True)
    langs = sub_si["language"].tolist()

    x = np.arange(len(langs))
    w = 0.27
    p_si = [float(sub_si[sub_si["language"] == l]["parity_ratio"].iloc[0]) for l in langs]
    ax1.bar(x - w, p_si, width=w, label="SPARSE-INDIC Extended (21-Lang)", color="#1b9e77")

    for offset, key, color, label in [
        (0.0, "o200k_base", "#d95f02", "OpenAI o200k_base"),
        (w, "Qwen2.5", "#7570b3", "Qwen2.5 Byte-Level BPE"),
    ]:
        sub = df[df["tokenizer"].str.contains(key)]
        if not sub.empty:
            vals = [float(sub[sub["language"] == l]["parity_ratio"].iloc[0]) for l in langs]
            ax1.bar(x + offset, vals, width=w, label=label, color=color, alpha=0.88)

    ax1.axhline(1.0, color="black", linestyle="--", linewidth=0.9, label="Ideal Parity (1.0x)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, rotation=45, ha="right", fontsize=8.5)
    ax1.set_ylabel("Tokenization Parity Ratio ($P_L$, lower is better)")
    ax1.set_title("FW-4: 21-Language Parity Across Brahmic, Perso-Arabic, Ol Chiki, Thai & Ethiopic")
    ax1.legend(loc="upper left", frameon=True)
    ax1.grid(axis="y", alpha=0.25)

    # Right panel: Active Vocab vs Mean 21-Lang Parity (Sparsity Scaling: 69.2% -> 80.3%)
    for _, row in sdf.iterrows():
        is_ours = "SPARSE-INDIC" in str(row["tokenizer"])
        ax2.scatter(
            row["active_vocab"] / 1000.0,
            row["mean_parity_21lang"],
            s=190 if is_ours else 95,
            marker="*" if is_ours else "o",
            color="#1b9e77" if is_ours else "#555555",
            zorder=5 if is_ours else 3,
        )
        short = str(row["tokenizer"]).split("(")[0].strip()
        ax2.annotate(
            f"{short}\n({row['mean_parity_21lang']:.2f}x)",
            (row["active_vocab"] / 1000.0, row["mean_parity_21lang"]),
            textcoords="offset points",
            xytext=(6, 4 if not is_ours else -16),
            fontsize=8,
            fontweight="bold" if is_ours else "normal",
        )
    ax2.set_xlabel("Active GPU Vocabulary Size (thousands)")
    ax2.set_ylabel("Mean 21-Language Parity ($P_L$)")
    ax2.set_title("Active Vocab Sparsity Frontier (80.3% FLOP Reduction)")
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out = FIGURES_DIR / "fw4_extended_21lang_parity.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fw2_router_disambiguation() -> None:
    bench_p = TABLES_DIR / "fw2_router_benchmark.csv"
    mis_p = TABLES_DIR / "fw2_misrouting_parity_impact.csv"
    if not bench_p.exists():
        return
    bdf = pd.read_csv(bench_p)
    mdf = pd.read_csv(mis_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left: Heuristic vs Learned Shared-Script Accuracy
    langs = bdf["language"].tolist()
    x = np.arange(len(langs))
    w = 0.36
    ax1.bar(x - w / 2, bdf["baseline_heuristic_acc_pct"], width=w, label="Heuristic Unicode Router", color="#d95f02", alpha=0.85)
    ax1.bar(x + w / 2, bdf["learned_router_acc_pct"], width=w, label="Learned Char-NGram Router", color="#1b9e77")
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, rotation=40, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Shared-Script Routing Accuracy (%)")
    ax1.set_title("FW-2: Shared-Script Disambiguation (Deva, Beng, Arab — 11,132 devtest sents)")
    ax1.legend(loc="lower right")
    ax1.grid(axis="y", alpha=0.25)

    # Right: Token Parity Tax Eliminated by Proper Disambiguation
    mlangs = mdf["language"].tolist()
    mx = np.arange(len(mlangs))
    ax2.bar(mx - w / 2, mdf["parity_if_misrouted"], width=w, label="Misrouted to Default Script Bank", color="#e7298a", alpha=0.8)
    ax2.bar(mx + w / 2, mdf["parity_if_properly_routed"], width=w, label="Routed to Native Bank (Learned)", color="#1b9e77")
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=0.9)
    ax2.set_xticks(mx)
    ax2.set_xticklabels(mlangs, rotation=35, ha="right", fontsize=8.5)
    ax2.set_ylabel("Tokenization Parity Ratio ($P_L$)")
    ax2.set_title("Downstream Parity Cost of Shared-Script Misrouting")
    ax2.legend(loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = FIGURES_DIR / "fw2_router_disambiguation.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fw7_causal_scaling() -> None:
    sum_p = TABLES_DIR / "fw7_causal_scaling_summary.csv"
    gen_p = TABLES_DIR / "fw7_generative_output_tax.csv"
    if not sum_p.exists():
        return
    sdf = pd.read_csv(sum_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.9))

    # Left: Multi-Scale Causal Truncation Delta across 0.5B -> 14B (B=96 vs B=192)
    b96 = sdf[sdf["fixed_budget"] == 96]
    b192 = sdf[sdf["fixed_budget"] == 192]
    models = b96["model"].tolist()
    x = np.arange(len(models))
    w = 0.35

    y96 = b96["delta_truncation_pct"].values
    err96 = np.vstack([y96 - b96["ci_lower_pct"].values, b96["ci_upper_pct"].values - y96])
    ax1.bar(x - w / 2, y96, width=w, yerr=np.maximum(0, err96), capsize=4, label="Fixed Budget B=96 tok", color="#d95f02")

    if not b192.empty:
        b192_aligned = b192.set_index("model").reindex(models)
        y192 = b192_aligned["delta_truncation_pct"].values
        err192 = np.vstack([y192 - b192_aligned["ci_lower_pct"].values, b192_aligned["ci_upper_pct"].values - y192])
        ax1.bar(x + w / 2, y192, width=w, yerr=np.maximum(0, err192), capsize=4, label="Fixed Budget B=192 tok", color="#7570b3")

    ax1.axhline(0.0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=20, ha="right", fontsize=8.5)
    ax1.set_ylabel("Truncation Accuracy Loss Recovered: $\\Delta\\mathrm{Acc}$ (%)")
    ax1.set_title("FW-7: Causal Truncation Gap Persists Across Model Scales (0.5B–14B)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    # Right: Generative Output-Fertility Truncation & CoT Accuracy Recovery on Qwen2.5-7B
    if gen_p.exists():
        gdf = pd.read_csv(gen_p)
        glangs = gdf["language"].tolist()
        gx = np.arange(len(glangs))
        ax2.bar(gx - w / 2, gdf["truncation_rate_equal_cap_pct"], width=w, label="Premature Truncation @ Equal Cap (64 tok)", color="#e7298a", alpha=0.85)
        ax2.bar(gx + w / 2, gdf["truncation_rate_scaled_cap_pct"], width=w, label="Premature Truncation @ Parity-Scaled Cap", color="#1b9e77")
        ax2.set_xticks(gx)
        ax2.set_xticklabels(glangs, rotation=40, ha="right", fontsize=8.5)
        ax2.set_ylabel("Premature Generation Truncation Rate (%)")
        ax2.set_title("Generative Output-Fertility Tax (Qwen2.5-7B-Instruct)")
        ax2.legend(loc="upper right", fontsize=8)
        ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    out = FIGURES_DIR / "fw7_causal_scaling_and_output_tax.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_fw1_llm_adaptation() -> None:
    bpb_p = TABLES_DIR / "fw1_bpb_flores.csv"
    abl_p = TABLES_DIR / "fw1_init_ablation_curves.csv"
    lat_p = TABLES_DIR / "fw1_e2e_generation_latency.csv"
    if not bpb_p.exists():
        return
    bpb_df = pd.read_csv(bpb_p)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.9))

    # Left: Tokenizer-Invariant Bits-Per-Byte (BPB) across all 13 languages
    langs = bpb_df["language"].tolist()
    x = np.arange(len(langs))
    w = 0.27
    ax1.bar(x - w, bpb_df["base_qwen_bpb"], width=w, label="Base Qwen2.5-1.5B", color="#888888", alpha=0.85)
    ax1.bar(x, bpb_df["dense_adapted_bpb"], width=w, label="Dense LoRA Qwen2.5-1.5B", color="#7570b3", alpha=0.9)
    ax1.bar(x + w, bpb_df["sparse_indic_bpb"], width=w, label="SPARSE-INDIC Qwen2.5-1.5B (Ours)", color="#1b9e77")
    ax1.set_xticks(x)
    ax1.set_xticklabels(langs, rotation=40, ha="right", fontsize=8.5)
    ax1.set_ylabel("Bits-Per-Byte (BPB, lower is better)")
    ax1.set_title("FW-1: Tokenizer-Invariant FLORES-200 devtest BPB (Qwen2.5-1.5B)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(axis="y", alpha=0.25)

    # Right: Initialization Ablation Convergence (PanIndicSubspace vs mean_subword vs random)
    if abl_p.exists():
        adf = pd.read_csv(abl_p)
        styles = {
            "random": ("#d95f02", "--", "o", "Random Init"),
            "mean_subword": ("#7570b3", "-.", "s", "Mean-Subword Init"),
            "pan_indic_subspace": ("#1b9e77", "-", "^", "PanIndicSubspace Init (Ours)"),
        }
        for mode, (col, ls, mk, lbl) in styles.items():
            sub = adf[adf["init_mode"] == mode].sort_values("step")
            if not sub.empty:
                ax2.plot(sub["step"], sub["mean_low_resource_bpb"], color=col, linestyle=ls, marker=mk, linewidth=2.0, label=lbl)
        ax2.set_xlabel("Adaptation Steps (Embedding + Sparse LM-Head)")
        ax2.set_ylabel("Mean Low-Resource FLORES BPB (ory, asm, kan, tam)")
        ax2.set_title("PanIndicSubspace Initialization Ablation Curve")
        ax2.legend()
        ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out = FIGURES_DIR / "fw1_llm_adaptation_results.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_fw4_extended_parity()
    plot_fw2_router_disambiguation()
    plot_fw7_causal_scaling()
    plot_fw1_llm_adaptation()


if __name__ == "__main__":
    main()
