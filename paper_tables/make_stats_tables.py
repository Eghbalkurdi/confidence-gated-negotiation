"""Build revised Tables I-III and Supplementary Table S5 (Holm families) from
results/provider_level_sensitivity_v1.csv (written by provider_level_stats_cell.py).

Usage: python make_stats_tables.py <provider_level_sensitivity_v1.csv> <output.tex>
"""
import sys

import pandas as pd

LABEL = {"spearman_rho": r"Spearman $\rho$", "kendall_tau": r"Kendall $\tau$",
         "utility_mae": r"Utility MAE ($\times10^{-3}$)", "weight_mae": "Issue-weight MAE",
         "preference_regret": "Preference regret", "final_step": "Rounds to agreement",
         "operator_utility": "Operator utility", "provider_utility": "Provider utility",
         "social_welfare": "Social welfare", "delivered_flexibility_kw": "Delivered flexibility (kW)",
         "delivered_flexibility_energy_kwh": "Delivered energy (kWh)",
         "residual_unserved_energy_proxy_kwh": "Residual unserved energy (kWh)",
         "avoided_unserved_energy_proxy_kwh": "Avoided unserved energy (kWh)",
         "unserved_energy_reduction_fraction": "Unserved-energy reduction (fraction)",
         "flexibility_cost_eur": "Flexibility cost (EUR/activation)"}
SCALE = {"utility_mae": 1e3}   # shown x10^3 so the cells stay short


def num(x):
    """Compact number: about 3 significant digits, scientific notation only when tiny."""
    if x == 0:
        return "0"
    if abs(x) < 1e-3:
        mantissa, exponent = f"{x:.1e}".split("e")
        return rf"{mantissa}\times10^{{{int(exponent)}}}"
    if abs(x) < 0.01:
        return f"{x:.3g}"
    if abs(x) < 0.1:
        return f"{x:.4f}"
    if abs(x) < 1:
        return f"{x:.3f}"
    if abs(x) < 100:
        return f"{x:.3g}"
    return f"{x:.1f}"


def signed(x):
    return ("+" if x > 0 else "") + num(x)


def change(row):
    if row["a_better"] == 0 and row["a_worse"] == 0:
        return "identical (75/75 ties)"
    k = SCALE.get(row["metric"], 1)
    return (rf"${signed(k * row['mean_change_a_minus_b'])}$ "
            rf"[${num(k * row['ci95_low'])}$, ${num(k * row['ci95_high'])}$]")


def p(x, significant):
    mark = r"\textsuperscript{*}" if significant else ""   # outside math: no double superscripts
    if x < 1e-6:
        return r"$<10^{-6}$" + mark
    if x < 1e-3:
        mantissa, exponent = f"{x:.2e}".split("e")
        return rf"${mantissa}\times10^{{{int(exponent)}}}$" + mark
    return f"${x:.3f}$" + mark


def rows_for(df, contrast, metrics):
    sub = df[df["contrast"] == contrast].set_index("metric").loc[metrics].reset_index()
    return sub


def table(caption, labels, panels, df, footnote):
    """panels: list of (title, contrast, metrics), stacked vertically so the table stays 6 columns wide."""
    lines = [r"\begin{table*}[!t]", r"\centering", rf"\caption{{{caption}}}",
             *[rf"\label{{{label}}}" for label in labels],
             r"\footnotesize", r"\begin{tabular}{@{}lrlrrr@{}}", r"\toprule",
             r"Metric & Baseline & Change [95\% CI] & $r_{rb}$ & Holm $p$ ($n{=}75$) & "
             r"Holm $p_{\mathrm{prov}}$ ($n{=}25$) \\"]
    for title, contrast, metrics in panels:
        lines += [r"\midrule", rf"\multicolumn{{6}}{{@{{}}l}}{{\textit{{{title}}}}} \\"]
        for metric in metrics:
            r = df[(df["contrast"] == contrast) & (df["metric"] == metric)].iloc[0]
            k = SCALE.get(metric, 1)
            lines.append(" & ".join([
                LABEL[metric], f"${num(k * r['baseline_mean_b'])}$", change(r),
                f"${r['rank_biserial_75']:.3f}$",
                p(r["p_holm_75"], r["sig_75"]), p(r["p_holm_25"], r["sig_25"])]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip", footnote, r"\end{table*}"]
    return "\n".join(lines)


def main(csv_path, out_path):
    df = pd.read_csv(csv_path)
    h1 = ["spearman_rho", "kendall_tau", "utility_mae", "weight_mae", "preference_regret"]
    h3 = ["final_step", "operator_utility", "provider_utility", "social_welfare",
          "delivered_flexibility_kw", "delivered_flexibility_energy_kwh",
          "residual_unserved_energy_proxy_kwh",
          "unserved_energy_reduction_fraction", "flexibility_cost_eur"]
    # Avoided unserved energy equals delivered energy in every scenario; its tests stay in the H3 family.
    dup = df[df["metric"].isin(["delivered_flexibility_energy_kwh", "avoided_unserved_energy_proxy_kwh"])]
    spread = dup.groupby("contrast")[["mean_change_a_minus_b", "p_holm_75"]].agg(lambda s: s.max() - s.min())
    assert (spread.abs() < 1e-9).all().all(), spread
    common = (r"{\footnotesize Baseline: mean of the comparison method over 75 scenarios. "
              r"Change: mean paired difference (first minus second method) in the metric's units; "
              r"for MAE, regret, rounds, residual energy and cost, negative is better. "
              r"95\% CI: provider-clustered bootstrap (25 providers, 10{,}000 resamples). "
              r"$r_{rb}$: matched-pairs rank-biserial correlation, positive when the first method is better. "
              r"Holm $p_{\mathrm{prov}}$: Wilcoxon test on severity-averaged provider changes ($n=25$), "
              r"the independent unit on which conclusions rest; Holm $p$: the frozen scenario-level test "
              r"($n=75$), reported alongside. "
              r"$^{*}$Holm-adjusted $p<0.05$ within the frozen ")
    out = ["% Generated by make_stats_tables.py from provider_level_sensitivity_v1.csv. Do not edit by hand.",
           "% The first table replaces Tables I, II AND III of the submission (merged, four panels;",
           "% one float instead of two for the word limit). Table S5 is new (supplement).", ""]
    identical = df[(df["contrast"] == "P_corrupted_vs_B1")]
    assert (identical["a_better"] == 0).all() and (identical["a_worse"] == 0).all()
    # The three labels keep every text reference valid; they all print this table's number.
    out.append(table(
        "Opponent-model metrics (H1, H2) and downstream negotiation and grid outcomes (H3). "
        "H1: confidence-gated clean language (P) versus bids-only learning (B1). H2: corrupted "
        "language; with the gate (P), every metric was identical to B1 in all 75 scenarios "
        "(75/75 ties, Holm $p=1$), so the panel shows ungated fusion (A1) of the same messages. "
        "H3: P (clean) versus B1 and the time-dependent baseline B0.",
        ["tab:h1-opponent-model", "tab:h2-robustness", "tab:h3-downstream"],
        [("H1: P (clean) vs.\\ B1", "P_clean_vs_B1", h1),
         ("H2: A1 (corrupted) vs.\\ B1", "A1_corrupted_vs_B1", h1),
         ("H3: P (clean) vs.\\ B1", "P_clean_vs_B1", h3),
         ("H3: P (clean) vs.\\ B0", "P_clean_vs_B0", h3)], df,
        common + r"family (H1, H2: 15 tests each; H3: 50 tests). Grid metrics are procurement proxies, "
        r"not power-flow results: delivered flexibility is the agreed power capped at the required power; "
        r"delivered energy is that power times the agreed duration; residual unserved energy is the "
        r"required power over the 240-minute horizon minus delivered energy, floored at zero. "
        r"Avoided unserved energy, also in the H3 family, equals delivered energy and is not shown.}"))
    out.append("")
    families = [("H1", 15, "P vs.\\ B1; A1 vs.\\ B1; P vs.\\ A1 (clean language)",
                 "5 opponent-model metrics"),
                ("H2", 15, "P vs.\\ A1; P vs.\\ B1; A1 vs.\\ B1 (corrupted language)",
                 "5 opponent-model metrics"),
                ("H3", 50, "P vs.\\ B1, A1 vs.\\ B1, P vs.\\ B0 (clean); P vs.\\ A1, P vs.\\ B1 (corrupted)",
                 "4 negotiation and 6 grid metrics")]
    out += [r"\begin{table}[t]", r"\centering",
            r"\caption{Frozen Holm families. Each test is a paired Wilcoxon signed-rank test; "
            r"Holm correction is applied within each family.}",
            r"\label{tab:holm-families}", r"\small",
            r"\begin{tabular}{@{}lr>{\raggedright\arraybackslash}p{0.42\columnwidth}"
            r">{\raggedright\arraybackslash}p{0.22\columnwidth}@{}}", r"\toprule",
            r"Family & Tests & Contrasts & Metrics \\", r"\midrule"]
    out += [f"{f} & {n} & {c} & {m} \\\\" for f, n, c, m in families]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
