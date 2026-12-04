# ============================================================
# PROVIDER-LEVEL SENSITIVITY ANALYSIS (Reviewer 3, comment 4)
#
# The 75 matched scenarios per variant are 25 held-out providers x 3
# severities, so the three scenarios of a provider are not independent.
# This cell:
#   1. reproduces the frozen scenario-level analysis (n = 75; Wilcoxon,
#      Pratt zeros, normal approximation; Holm within the H1/H2/H3 families)
#      and checks it against the published paper tables;
#   2. repeats every test at the provider level (severities averaged within
#      provider, n = 25; same test, same Holm families);
#   3. adds provider-clustered bootstrap 95% CIs for the mean paired change,
#      baseline levels, and the intraclass correlation of paired changes
#      within provider (ICC, design effect, effective n).
#
# Paste as a new cell at the end of the notebook. Needs only PROJECT.
# Reads:  results/final_canonical_evaluation_v1.csv
#         results/paper_table_h{1,2,3}_*.csv  (reproduction check)
# Writes: results/provider_level_sensitivity_v1.csv
#         results/holm_families_v1.csv
# ============================================================

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

assert "PROJECT" in globals(), "Define PROJECT (the Drive project folder) first."
RESULTS = PROJECT / "results"

ALPHA = 0.05
ZERO_TOL = 1e-12
N_BOOT = 10_000
BOOT_SEED = 20260909

H1_METRICS = ["spearman_rho", "kendall_tau", "utility_mae", "weight_mae", "preference_regret"]
H3_METRICS = ["final_step", "operator_utility", "provider_utility", "social_welfare",
              "delivered_flexibility_kw", "delivered_flexibility_energy_kwh",
              "residual_unserved_energy_proxy_kwh", "avoided_unserved_energy_proxy_kwh",
              "unserved_energy_reduction_fraction", "flexibility_cost_eur"]
DIRECTION = {"spearman_rho": "higher", "kendall_tau": "higher", "utility_mae": "lower",
             "weight_mae": "lower", "preference_regret": "lower", "final_step": "lower",
             "operator_utility": "higher", "provider_utility": "higher",
             "social_welfare": "higher", "delivered_flexibility_kw": "higher",
             "delivered_flexibility_energy_kwh": "higher",
             "residual_unserved_energy_proxy_kwh": "lower",
             "avoided_unserved_energy_proxy_kwh": "higher",
             "unserved_energy_reduction_fraction": "higher", "flexibility_cost_eur": "lower"}
UNIT = {"final_step": "rounds", "delivered_flexibility_kw": "kW",
        "delivered_flexibility_energy_kwh": "kWh",
        "residual_unserved_energy_proxy_kwh": "kWh",
        "avoided_unserved_energy_proxy_kwh": "kWh",
        "unserved_energy_reduction_fraction": "fraction",
        "flexibility_cost_eur": "EUR per activation"}
FAMILIES = {   # frozen families (notebook cell 270)
    "H1": ([("P_clean", "B1"), ("A1_clean", "B1"), ("P_clean", "A1_clean")], H1_METRICS),
    "H2": ([("P_corrupted", "A1_corrupted"), ("P_corrupted", "B1"),
            ("A1_corrupted", "B1")], H1_METRICS),
    "H3": ([("P_clean", "B1"), ("A1_clean", "B1"), ("P_corrupted", "A1_corrupted"),
            ("P_corrupted", "B1"), ("P_clean", "B0")], H3_METRICS),
}
PAPER_TABLES = {"H1": "paper_table_h1_opponent_model_v1.csv",
                "H2": "paper_table_h2_robustness_v1.csv",
                "H3": "paper_table_h3_downstream_v1.csv"}


# ------------------------------------------------------------
# 1. Statistics (same definitions as notebook cell 272)
# ------------------------------------------------------------
def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(np.argsort(p_values)):
        running_max = max(running_max, min((m - rank) * p_values[idx], 1.0))
        adjusted[idx] = running_max
    return adjusted


def rank_biserial(diff):
    nonzero = diff[np.abs(diff) > ZERO_TOL]
    if len(nonzero) == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero), method="average")
    w_pos, w_neg = ranks[nonzero > 0].sum(), ranks[nonzero < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def wilcoxon_p(diff):
    if (np.abs(diff) > ZERO_TOL).sum() == 0:
        return 1.0                                   # all pairs identical
    return float(wilcoxon(diff, zero_method="pratt", correction=False,
                          alternative="two-sided", method="approx").pvalue)


def icc1(values, groups):
    """One-way random-effects ICC(1) of paired changes within provider."""
    frame = pd.DataFrame({"x": values, "g": groups})
    k = frame.groupby("g").size().iloc[0]
    n_groups = frame["g"].nunique()
    group_means = frame.groupby("g")["x"].transform("mean")
    msb = k * ((frame.groupby("g")["x"].mean() - frame["x"].mean()) ** 2).sum() / (n_groups - 1)
    msw = ((frame["x"] - group_means) ** 2).sum() / (n_groups * (k - 1))
    denominator = msb + (k - 1) * msw
    return float((msb - msw) / denominator) if denominator > 0 else np.nan


canonical = pd.read_csv(RESULTS / "final_canonical_evaluation_v1.csv")
assert len(canonical) == 450 and canonical.groupby("method").size().eq(75).all()
assert canonical.groupby(["provider_id", "method"]).size().eq(3).all()
canonical["pair_id"] = canonical[["provider_id", "severity", "seed"]].astype(str).agg("|".join, axis=1)
rng = np.random.default_rng(BOOT_SEED)
boot_index = rng.integers(0, 25, size=(N_BOOT, 25))   # same provider resamples for every test

rows = []
for family, (contrasts, metrics) in FAMILIES.items():
    for method_a, method_b in contrasts:
        for metric in metrics:
            a = canonical.loc[canonical["method"] == method_a, ["pair_id", "provider_id", metric]]
            b = canonical.loc[canonical["method"] == method_b, ["pair_id", metric]]
            paired = a.merge(b, on="pair_id", suffixes=("_a", "_b"), validate="one_to_one")
            assert len(paired) == 75
            raw_change = (paired[f"{metric}_a"] - paired[f"{metric}_b"]).to_numpy(float)
            improvement = raw_change if DIRECTION[metric] == "higher" else -raw_change

            provider_improvement = (pd.Series(improvement)
                                    .groupby(paired["provider_id"].to_numpy()).mean())
            provider_change = (pd.Series(raw_change)
                               .groupby(paired["provider_id"].to_numpy()).mean().to_numpy())
            assert len(provider_improvement) == 25
            boot_means = provider_change[boot_index].mean(axis=1)
            icc = icc1(improvement, paired["provider_id"].to_numpy())

            rows.append({
                "family": family, "contrast": f"{method_a}_vs_{method_b}",
                "method_a": method_a, "method_b": method_b, "metric": metric,
                "unit": UNIT.get(metric, "unitless"), "better_if": DIRECTION[metric],
                "baseline_mean_b": float(paired[f"{metric}_b"].mean()),
                "mean_a": float(paired[f"{metric}_a"].mean()),
                "mean_change_a_minus_b": float(raw_change.mean()),
                "ci95_low": float(np.percentile(boot_means, 2.5)),
                "ci95_high": float(np.percentile(boot_means, 97.5)),
                "a_better": int((improvement > ZERO_TOL).sum()),
                "ties": int((np.abs(improvement) <= ZERO_TOL).sum()),
                "a_worse": int((improvement < -ZERO_TOL).sum()),
                "rank_biserial_75": rank_biserial(improvement),
                "p_raw_75": wilcoxon_p(improvement),
                "rank_biserial_25": rank_biserial(provider_improvement.to_numpy()),
                "p_raw_25": wilcoxon_p(provider_improvement.to_numpy()),
                "providers_better": int((provider_improvement > ZERO_TOL).sum()),
                "providers_worse": int((provider_improvement < -ZERO_TOL).sum()),
                "icc_within_provider": icc,
                "design_effect": 1 + 2 * icc if np.isfinite(icc) else np.nan,
            })

results = pd.DataFrame(rows)
for family in FAMILIES:
    mask = results["family"] == family
    results.loc[mask, "p_holm_75"] = holm_adjust(results.loc[mask, "p_raw_75"])
    results.loc[mask, "p_holm_25"] = holm_adjust(results.loc[mask, "p_raw_25"])
results["sig_75"] = results["p_holm_75"] < ALPHA
results["sig_25"] = results["p_holm_25"] < ALPHA
results["effective_n"] = 75 / results["design_effect"]
results["conclusion_changed"] = results["sig_75"] != results["sig_25"]


# ------------------------------------------------------------
# 2. Reproduction check against the published tables
# ------------------------------------------------------------
print("=== REPRODUCTION OF THE PUBLISHED SCENARIO-LEVEL TESTS (n = 75) ===")
for family, file_name in PAPER_TABLES.items():
    paper = pd.read_csv(RESULTS / file_name)
    ours = results[results["family"] == family].merge(
        paper, on=["contrast", "metric"], suffixes=("", "_paper"), validate="one_to_one")
    assert len(ours) == len(paper), f"{family}: contrast/metric rows do not match"
    gap_p = float(np.max(np.abs(ours["p_holm_75"] - ours["p_holm"])))
    gap_r = float(np.max(np.abs(ours["rank_biserial_75"] - ours["rank_biserial"])))
    same_sig = bool((ours["sig_75"] == ours["significant_holm_005"]).all())
    same_counts = all((ours[c] == ours[f"{c}_paper"]).all()
                      for c in ["a_better", "ties", "a_worse"])
    print(f"{family}: {len(ours)} tests | max |Δ Holm p| = {gap_p:.2e} | "
          f"max |Δ r_rb| = {gap_r:.2e} | same counts: {same_counts} | "
          f"same significance: {same_sig}")
    differing = ours[(np.abs(ours["p_raw_75"] - ours["p_raw"]) > 1e-9)
                     | (np.abs(ours["rank_biserial_75"] - ours["rank_biserial"]) > 1e-9)]
    if len(differing):
        # Published H3 values for unserved_energy_reduction_fraction differ
        # slightly from this CSV (identical counts and Holm decisions).
        print("    rows not reproduced exactly:",
              ", ".join(f"{r.contrast}/{r.metric}" for r in differing.itertuples()))
    assert same_sig and same_counts and gap_p < 1e-3 and gap_r < 0.01


# ------------------------------------------------------------
# 3. Report
# ------------------------------------------------------------
show = ["family", "contrast", "metric", "baseline_mean_b", "mean_change_a_minus_b",
        "ci95_low", "ci95_high", "rank_biserial_75", "p_holm_75", "p_holm_25",
        "providers_better", "providers_worse", "icc_within_provider"]
pd.set_option("display.width", 250)
print("\n=== SIGNIFICANT AT EITHER LEVEL (Holm-adjusted) ===")
print(results.loc[results["sig_75"] | results["sig_25"], show]
      .to_string(index=False, float_format=lambda v: f"{v:.4g}"))

print("\n=== CONCLUSIONS THAT CHANGE AT THE PROVIDER LEVEL ===")
changed = results[results["conclusion_changed"]]
print(changed[show].to_string(index=False, float_format=lambda v: f"{v:.4g}")
      if len(changed) else "None: every Holm decision is the same at n = 25.")

print("\n=== SIGNIFICANT TESTS PER FAMILY AND CONTRAST ===")
print(results.groupby(["family", "contrast"])[["sig_75", "sig_25"]].sum()
      .astype(int).to_string())

icc_tested = results.loc[results["icc_within_provider"].notna(), "icc_within_provider"]
print(f"\nICC of paired changes within provider: median {icc_tested.median():.2f}, "
      f"range {icc_tested.min():.2f} to {icc_tested.max():.2f} "
      f"(design effect 1 + 2*ICC for 3 severities per provider).")

cost = results[(results["metric"] == "flexibility_cost_eur")
               & (results["contrast"] == "P_clean_vs_B1")].iloc[0]
print(f"\nFlexibility cost, P (clean) vs B1: {cost['baseline_mean_b']:.1f} -> "
      f"{cost['mean_a']:.1f} EUR per activation; change {cost['mean_change_a_minus_b']:+.2f} EUR "
      f"(95% CI {cost['ci95_low']:+.2f} to {cost['ci95_high']:+.2f}).")

families_df = pd.DataFrame(
    [{"family": f, "n_tests": len(c) * len(m), "contrasts": "; ".join(f"{a} vs {b}" for a, b in c),
      "metrics": ", ".join(m)} for f, (c, m) in FAMILIES.items()])

results.to_csv(RESULTS / "provider_level_sensitivity_v1.csv", index=False)
families_df.to_csv(RESULTS / "holm_families_v1.csv", index=False)
print("\n✓ Saved provider_level_sensitivity_v1.csv and holm_families_v1.csv")
