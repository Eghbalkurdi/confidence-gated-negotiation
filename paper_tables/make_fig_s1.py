"""Redraw Supplementary Fig. S1 from the same data as Table II.

Usage: python make_fig_s1.py <provider_level_sensitivity_v1.csv> <final_canonical_evaluation_v1.csv> <out.pdf>

Effects are the scenario-level rank-biserial correlations r_rb printed in Table II. A filled marker
means Holm p < 0.05 at the provider level (n = 25); a dagger marks significance at the scenario
level (n = 75) only. Panel (b) separates records the method accepted from accepted records that
changed a model parameter (an accepted maximum at or above the domain maximum changes nothing).
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
LABEL = {"spearman_rho": r"Spearman $\rho$", "kendall_tau": r"Kendall $\tau$", "utility_mae": "Utility MAE",
         "weight_mae": "Issue-weight MAE", "preference_regret": "Preference regret",
         "final_step": "Rounds to agreement", "operator_utility": "Operator utility",
         "provider_utility": "Provider utility", "social_welfare": "Social welfare",
         "delivered_flexibility_kw": "Delivered flexibility", "delivered_flexibility_energy_kwh": "Delivered energy",
         "residual_unserved_energy_proxy_kwh": "Residual unserved energy",
         "unserved_energy_reduction_fraction": "Unserved-energy reduction", "flexibility_cost_eur": "Flexibility cost"}
H1 = ["spearman_rho", "kendall_tau", "utility_mae", "weight_mae", "preference_regret"]
H3 = ["final_step", "operator_utility", "provider_utility", "social_welfare", "delivered_flexibility_kw",
      "delivered_flexibility_energy_kwh", "residual_unserved_energy_proxy_kwh",
      "unserved_energy_reduction_fraction", "flexibility_cost_eur"]
STYLE = [("o", "#1f5fa8"), ("s", "#d9731a")]


def effects(ax, df, metrics, contrasts, title, legend_loc):
    for k, (contrast, name) in enumerate(contrasts):
        marker, color = STYLE[k]
        offset = 0.17 if k == 0 else -0.17
        for i, metric in enumerate(metrics):
            r = df[(df["contrast"] == contrast) & (df["metric"] == metric)].iloc[0]
            x, y = r["rank_biserial_75"], len(metrics) - 1 - i + offset
            assert -1 <= x <= 1, (contrast, metric, x)
            ax.plot(x, y, marker, ms=5, mec=color, mfc=color if r["sig_25"] else "white", mew=1.0,
                    label=name if i == 0 else None, zorder=3)
            if r["sig_75"] and not r["sig_25"]:
                ax.text(x + 0.06, y, "†", va="center", fontsize=8, color=color)
    ax.axvline(0, color="0.4", lw=0.6, zorder=1)
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-0.6, len(metrics) - 0.4)
    ax.set_yticks(range(len(metrics)), [LABEL[m] for m in reversed(metrics)])
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel(r"Effect $r_{rb}$ (positive: first method better)")
    ax.set_title(title, loc="left", fontsize=9, fontweight="bold")
    ax.grid(axis="x", color="0.9", lw=0.5, zorder=0)
    ax.legend(loc=legend_loc, fontsize=7.5, frameon=False, handletextpad=0.3)


def events(ax, canonical):
    rows = []
    for method, name in [("A1_corrupted", "A1 (ungated)"), ("P_corrupted", "P (gated)")]:
        g = canonical[canonical["method"] == method]
        weighted = g["mean_effective_language_weight"] > 0
        rows.append((name, g["language_events"].mean(), (g["language_events"] * weighted).mean(),
                     g["language_update_events"].mean()))
    labels = ["Messages reached", "Records accepted", "Parameter-changing updates"]
    colors = ["#9db8d9", "#1f5fa8", "#d9731a"]
    width = 0.26
    for j, (label, color) in enumerate(zip(labels, colors)):
        for i, row in enumerate(rows):
            value = row[j + 1]
            ax.bar(i + (j - 1) * width, value, width, color=color, label=label if i == 0 else None)
            ax.text(i + (j - 1) * width, value + 0.05, f"{value:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(0, 4.5)
    ax.set_ylabel("Mean per negotiation (75 runs)")
    ax.set_title("(b) Corrupted messages", loc="left", fontsize=9, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")


def main(sens_csv, canonical_csv, out_pdf):
    df, canonical = pd.read_csv(sens_csv), pd.read_csv(canonical_csv)
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 6.4), gridspec_kw={"height_ratios": [5, 9]})
    effects(axes[0, 0], df, H1, [("P_clean_vs_B1", "P vs. B1"), ("A1_clean_vs_B1", "A1 vs. B1")],
            "(a) H1: clean language", "center left")
    events(axes[0, 1], canonical)
    effects(axes[1, 0], df, H1, [("A1_corrupted_vs_B1", "A1 vs. B1"), ("P_corrupted_vs_B1", "P vs. B1")],
            "(c) H2: corrupted language", "upper left")
    effects(axes[1, 1], df, H3, [("P_clean_vs_B1", "P vs. B1"), ("P_clean_vs_B0", "P vs. B0")],
            "(d) H3: clean language, downstream", "lower right")
    fig.text(0.01, 0.005, "Filled marker: Holm p < 0.05 at the provider level (n = 25). †: Holm p < 0.05 at the "
             "scenario level (n = 75) only. Open marker: neither.", fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(out_pdf)
    print(f"Saved {out_pdf}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
