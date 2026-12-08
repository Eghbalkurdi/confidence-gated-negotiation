"""Holm decisions with and without providers 5 and 6, which were used in the pipeline check
(supplementary material, Protocol history: sensitivity without providers 5 and 6).

Usage:
    python -P revision_cells/sensitivity_excl_5_6.py revision_cells/provider_level_stats_cell.py results
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CELL = Path(sys.argv[1])          # revision_cells/provider_level_stats_cell.py
RESULTS = Path(sys.argv[2])       # results (holds final_canonical_evaluation_v1.csv)
src = CELL.read_text(encoding="utf-8").split("canonical = pd.read_csv")[0]
g = {"PROJECT": RESULTS.parent}
exec(src, g)                       # constants and test functions only

canonical = pd.read_csv(RESULTS / "final_canonical_evaluation_v1.csv")
canonical["pair_id"] = canonical[["provider_id", "severity", "seed"]].astype(str).agg("|".join, axis=1)


def run(exclude):
    data = canonical[~canonical["provider_id"].isin(exclude)]
    rows = []
    for family, (contrasts, metrics) in g["FAMILIES"].items():
        for a_m, b_m in contrasts:
            for metric in metrics:
                a = data.loc[data["method"] == a_m, ["pair_id", "provider_id", metric]]
                b = data.loc[data["method"] == b_m, ["pair_id", metric]]
                p = a.merge(b, on="pair_id", suffixes=("_a", "_b"), validate="one_to_one")
                raw = (p[f"{metric}_a"] - p[f"{metric}_b"]).to_numpy(float)
                imp = raw if g["DIRECTION"][metric] == "higher" else -raw
                prov = pd.Series(imp).groupby(p["provider_id"].to_numpy()).mean().to_numpy()
                rows.append({"family": family, "contrast": f"{a_m}_vs_{b_m}", "metric": metric,
                             "mean_change": raw.mean(), "p75": g["wilcoxon_p"](imp), "p25": g["wilcoxon_p"](prov)})
    df = pd.DataFrame(rows)
    for fam in g["FAMILIES"]:
        m = df["family"] == fam
        df.loc[m, "holm75"] = g["holm_adjust"](df.loc[m, "p75"])
        df.loc[m, "holm25"] = g["holm_adjust"](df.loc[m, "p25"])
    return df


full, excl = run([]), run([5, 6])
both = full.merge(excl, on=["family", "contrast", "metric"], suffixes=("_all", "_excl"))
both["sig75_all"], both["sig75_excl"] = both["holm75_all"] < 0.05, both["holm75_excl"] < 0.05
both["sig25_all"], both["sig25_excl"] = both["holm25_all"] < 0.05, both["holm25_excl"] < 0.05
pd.set_option("display.width", 250)
cols = ["family", "contrast", "metric", "holm75_all", "holm75_excl", "holm25_all", "holm25_excl"]
print("Significant somewhere (either analysis level, either data set):")
print(both[both[["sig75_all", "sig75_excl", "sig25_all", "sig25_excl"]].any(axis=1)][cols]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
changed = both[(both["sig75_all"] != both["sig75_excl"]) | (both["sig25_all"] != both["sig25_excl"])]
print(f"\nDecisions that change when providers 5 and 6 are excluded: {len(changed)}")
print(changed[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
