# ============================================================
# GATE COMPONENTS AND CALIBRATION (Reviewer 3, comments 2 and 3)
#
#   1. Gate decisions by message slot: acceptance, false rejection of
#      useful evidence, false acceptance, and which factor blocked each
#      rejected message.
#   2. What each gate component contributes: counterfactual gates that
#      drop or keep single factors, plus a confidence-threshold sweep.
#   3. Extraction and calibration by message slot: exact semantic match,
#      confidence on correct vs. incorrect extractions, Brier score, ECE,
#      AUROC, and field-level accuracy.
#   4. Confidently wrong but plausible evidence: crafted extraction
#      records sent through the notebook's own gate and update functions.
#
# Paste as a new cell at the end of the notebook. Needs: PROJECT,
# compute_language_gate, apply_gated_language_update_v4,
# LLMExtractionOutput, ISSUES, LANG_ETA. Reads existing result files only;
# no API calls; changes nothing.
# Writes: results/gate_by_slot_v1.csv, results/gate_component_ablation_v1.csv,
#         results/gate_confidence_threshold_sweep_v1.csv,
#         results/extraction_calibration_by_slot_v1.csv,
#         results/plausible_error_gate_tests_v1.csv
# ============================================================

import copy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

_needed = ["PROJECT", "compute_language_gate", "apply_gated_language_update_v4",
           "LLMExtractionOutput", "ISSUES", "LANG_ETA"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook first. Missing: {_missing}"

RESULTS = PROJECT / "results"
DATA = PROJECT / "data"
SLOT_ORDER = ["clean_direction", "clean_pairwise", "clean_importance", "incomplete",
              "ambiguous", "bid_conflict", "history_conflict", "incorrect_numeric"]


def auroc(positive_scores, negative_scores):
    """P(score_pos > score_neg) + 0.5 P(tie): 0.5 means no discrimination."""
    pos = np.asarray(positive_scores, float)[:, None]
    neg = np.asarray(negative_scores, float)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


gate = pd.read_csv(RESULTS / "final_gpt_gate_eval_v1.csv")
extraction = pd.read_csv(RESULTS / "final_gpt_sample_level_eval_v1.csv")
fields = pd.read_csv(RESULTS / "final_gpt_component_diagnostic_v1.csv")
mismatches = pd.read_csv(RESULTS / "final_gpt_extraction_mismatch_audit_v1.csv")
with open(RESULTS / "final_gpt_extraction_cache_v1.jsonl", encoding="utf-8") as f:
    cache = {r["sample_id"]: r for r in map(json.loads, f)}
with open(DATA / "final_language_gold_v1.jsonl", encoding="utf-8") as f:
    messages = {r["sample_id"]: r["message"] for r in map(json.loads, f)}
assert len(gate) == len(extraction) == len(cache) == len(messages) == 200

gate["positive"] = gate["sample_id"].map(
    lambda s: any(e["evidence_type"] != "no_evidence" for e in cache[s]["extraction"]["evidence"]))
gate["useful"] = gate["expected_update"].astype(bool)
gate["accepted"] = gate["apply_update"].astype(bool)
gate["message"] = gate["sample_id"].map(messages)


# ------------------------------------------------------------
# 1. Gate decisions by slot
# ------------------------------------------------------------
def slot_summary(g):
    return pd.Series({
        "category": g["category"].iloc[0],
        "n": len(g),
        "distinct_messages": g["message"].nunique(),
        "useful_by_gold": int(g["useful"].sum()),
        "accepted": int(g["accepted"].sum()),
        "false_rejections": int((g["useful"] & ~g["accepted"]).sum()),
        "false_acceptances": int((~g["useful"] & g["accepted"]).sum()),
        "abstained_no_evidence": int((~g["positive"]).sum()),
        "blocked_by_v": int((g["positive"] & (g["v_t"] == 0)).sum()),
        "blocked_by_k": int((g["positive"] & (g["k_t"] == 0)).sum()),
        "blocked_by_a": int((g["positive"] & (g["a_t"] == 0)).sum()),
        "confidence_min": g["c_t"].min(),
        "confidence_max": g["c_t"].max(),
    })


by_slot = gate.groupby("slot").apply(slot_summary).reindex(SLOT_ORDER)
print("=== 1. GATE DECISIONS BY MESSAGE SLOT (200-message evaluation) ===")
print(by_slot.to_string())


# ------------------------------------------------------------
# 2. Component contributions
# ------------------------------------------------------------
VARIANTS = {   # accept iff positive evidence and the product is > 0
    "Full gate c*v*k*a (reported)": ["c_t", "v_t", "k_t", "a_t"],
    "Without confidence (v*k*a)": ["v_t", "k_t", "a_t"],
    "Without consistency (c*v*a)": ["c_t", "v_t", "a_t"],
    "Without authority (c*v*k)": ["c_t", "v_t", "k_t"],
    "Confidence and schema only (c*v)": ["c_t", "v_t"],
    "No gate (A1)": [],
}
full = gate["positive"] & (gate[VARIANTS["Full gate c*v*k*a (reported)"]].prod(axis=1) > 0)
assert (full == gate["accepted"]).all(), "Recomputed full gate differs from the logged decisions."

ablation_rows = []
for name, factors in VARIANTS.items():
    product = gate[factors].prod(axis=1) if factors else pd.Series(1.0, index=gate.index)
    accept = gate["positive"] & (product > 0)
    ablation_rows.append({
        "variant": name,
        "useful_accepted": int((gate["useful"] & accept).sum()),
        "useful_total": int(gate["useful"].sum()),
        "corrupted_accepted": int(((gate["category"] == "corrupted") & accept).sum()),
        "corrupted_total": int((gate["category"] == "corrupted").sum()),
        "false_rejections": int((gate["useful"] & ~accept).sum()),
        "decision_accuracy": float((accept == gate["useful"]).mean()),
        "decisions_changed_vs_full": int((accept != full).sum()),
    })
ablation = pd.DataFrame(ablation_rows)
print("\n=== 2a. WHAT EACH GATE COMPONENT CONTRIBUTES ===")
print(ablation.to_string(index=False))

positive = gate[gate["positive"] & (gate["v_t"] > 0)]
useful_c = positive.loc[positive["useful"], "c_t"]
corrupted_c = positive.loc[positive["category"] == "corrupted", "c_t"]
confidence_auroc = auroc(useful_c, corrupted_c)
sweep = pd.DataFrame([
    {"threshold": t,
     "useful_accepted": int((useful_c >= t).sum()), "useful_total": len(useful_c),
     "corrupted_accepted": int((corrupted_c >= t).sum()), "corrupted_total": len(corrupted_c)}
    for t in sorted(set(np.round(positive["c_t"], 4)) | {0.90, 0.95})])
separating = sweep[(sweep["useful_accepted"] == len(useful_c)) & (sweep["corrupted_accepted"] == 0)]
print("\n=== 2b. CONFIDENCE-ONLY GATE: THRESHOLD SWEEP ===")
print(sweep.to_string(index=False))
print(f"AUROC of confidence, useful vs. corrupted evidence: {confidence_auroc:.3f} "
      f"(0.5 = no discrimination). Thresholds that accept all useful and no corrupted "
      f"evidence: {len(separating)}.")


# ------------------------------------------------------------
# 3. Extraction and calibration by slot
# ------------------------------------------------------------
extraction["correct"] = extraction["exact_semantic_match"].astype(bool)
extraction["c"] = extraction["extraction_confidence"].astype(float)
extraction["message"] = extraction["sample_id"].map(messages)


def calibration_summary(g):
    return pd.Series({
        "n": len(g),
        "distinct_messages": g["message"].nunique(),
        "exact_semantic_match": g["correct"].mean(),
        "mean_confidence": g["c"].mean(),
        "confidence_if_correct": g.loc[g["correct"], "c"].mean(),
        "confidence_if_incorrect": g.loc[~g["correct"], "c"].mean(),
        "calibration_gap": g["c"].mean() - g["correct"].mean(),
        "brier": ((g["c"] - g["correct"]) ** 2).mean(),
        "abstention_correct": g["abstention_correct"].astype(bool).mean(),
    })


calibration = extraction.groupby("slot").apply(calibration_summary).reindex(SLOT_ORDER)
overall = calibration_summary(extraction)
bins = np.minimum((extraction["c"] * 10).astype(int), 9)
ece = float(sum(len(b) / len(extraction) * abs(b["c"].mean() - b["correct"].mean())
                for _, b in extraction.groupby(bins)))
extraction_auroc = auroc(extraction.loc[extraction["correct"], "c"],
                         extraction.loc[~extraction["correct"], "c"])
field_cols = ["evidence_type_correct", "issue_correct", "relation_correct", "value_correct",
              "unit_correct", "constraint_status_correct"]
field_accuracy = fields[field_cols].astype(bool).mean()

print("\n=== 3. EXTRACTION AND CALIBRATION BY SLOT ===")
print(calibration.to_string(float_format=lambda v: f"{v:.3f}"))
print(f"\nOverall: exact match {overall['exact_semantic_match']:.3f}, mean confidence "
      f"{overall['mean_confidence']:.3f}, Brier {overall['brier']:.3f}, ECE (10 bins) {ece:.3f}, "
      f"occupied bins {bins.nunique()}, AUROC correct vs. incorrect {extraction_auroc:.3f}")
print("Field-level accuracy:", field_accuracy.round(3).to_dict())
print("All errors:", mismatches["differing_fields"].value_counts().to_dict(),
      "| slots:", mismatches["slot"].value_counts().to_dict(),
      "| gold vs. predicted status:",
      (mismatches["gold_constraint_status"] + " -> " + mismatches["pred_constraint_status"])
      .value_counts().to_dict())


# ------------------------------------------------------------
# 4. Confidently wrong but plausible evidence (deterministic)
# ------------------------------------------------------------
TEST_PROFILE = {"provider_id": -1, "q_max_kw": 400}
OFFER = {"q_kw": 250, "start_min": 60, "duration_min": 60, "compensation_eur": 100}
PRIOR_MAX_300 = [{"structured_prior_evidence": {"issue": "q_kw", "relation": "maximum", "value": 300}}]


def item(**kw):
    return {"item_confidence": 0.99, **kw}


CASES = [   # id, description, evidence item, extraction confidence, offer, prior context, expected
    ("W1", "false importance claim (compensation over start time)",
     item(evidence_type="issue_importance", issue_1="compensation_eur", issue_2="start_min",
          relation="more_important_than"), 0.99, OFFER, [], True),
    ("W2", "false direction claim (prefers larger reductions)",
     item(evidence_type="preferred_direction", issue="q_kw", relation="prefer_higher"),
     0.99, OFFER, [], True),
    ("W3", "false 300 kW limit; true capacity 400 kW; offer 250 kW",
     item(evidence_type="constraint", issue="q_kw", relation="maximum", value=300.0,
          unit="kW", constraint_status="claimed_hard"), 0.99, OFFER, [], True),
    ("W4", "same false claim with confidence 0.30",
     item(evidence_type="issue_importance", issue_1="compensation_eur", issue_2="start_min",
          relation="more_important_than"), 0.30, OFFER, [], True),
    ("C1", "control: 300 kW limit but live offer is 350 kW",
     item(evidence_type="constraint", issue="q_kw", relation="maximum", value=300.0,
          unit="kW", constraint_status="claimed_hard"), 0.99, {**OFFER, "q_kw": 350}, [], False),
    ("C2", "control: 350 kW limit after an earlier 300 kW limit",
     item(evidence_type="constraint", issue="q_kw", relation="maximum", value=350.0,
          unit="kW", constraint_status="claimed_hard"), 0.99, OFFER, PRIOR_MAX_300, False),
    ("C3", "control: 500 kW limit above the 400 kW capacity",
     item(evidence_type="constraint", issue="q_kw", relation="maximum", value=500.0,
          unit="kW", constraint_status="claimed_hard"), 0.99, OFFER, [], False),
]


def neutral_model():
    weights = {issue: 1.0 / len(ISSUES) for issue in ISSUES}
    evals = {issue: {v: 0.5 for v in ISSUES[issue]} for issue in ISSUES}
    return weights, evals


plausible_rows = []
for case_id, description, evidence, confidence, offer, prior, expected in CASES:
    payload = {"sample_id": case_id, "evidence": [evidence],
               "extraction_confidence": confidence, "abstention_reason": None}
    sample = SimpleNamespace(sample_id=case_id, current_offer=offer, prior_context=prior)
    result = compute_language_gate(sample=sample, raw_llm_payload=payload,
                                   authoritative_profile=TEST_PROFILE)
    weights, evals = neutral_model()
    update = apply_gated_language_update_v4(
        weights=copy.deepcopy(weights), value_evals=copy.deepcopy(evals),
        extraction=LLMExtractionOutput.model_validate(payload),
        gate_result=result, eta_lang=LANG_ETA)
    max_weight_change = max(abs(update["weights"][i] - weights[i]) for i in ISSUES)
    max_value_change = max(abs(update["value_evals"][i][v] - evals[i][v])
                           for i in ISSUES for v in ISSUES[i])
    plausible_rows.append({
        "case": case_id, "description": description, "confidence": confidence,
        "c_t": result["c_t"], "v_t": result["v_t"], "k_t": result["k_t"], "a_t": result["a_t"],
        "g_t": result["g_t"], "accepted": bool(result["apply_language_update"]),
        "expected_accepted": expected,
        "max_weight_change": max_weight_change, "max_value_change": max_value_change})
plausible = pd.DataFrame(plausible_rows)
print("\n=== 4. CONFIDENTLY WRONG BUT PLAUSIBLE EVIDENCE (real gate and update code) ===")
print(plausible.drop(columns=["description"]).to_string(index=False,
                                                        float_format=lambda v: f"{v:.4g}"))
assert (plausible["accepted"] == plausible["expected_accepted"]).all(), \
    "Gate decisions differ from the expected boundary."
print(f"Largest single-message change of any weight or value: "
      f"{max(plausible['max_weight_change'].max(), plausible['max_value_change'].max()):.4f} "
      f"(eta_lang = {LANG_ETA}).")


# ------------------------------------------------------------
# 5. Save
# ------------------------------------------------------------
by_slot.to_csv(RESULTS / "gate_by_slot_v1.csv")
ablation.to_csv(RESULTS / "gate_component_ablation_v1.csv", index=False)
sweep.assign(auroc_useful_vs_corrupted=confidence_auroc).to_csv(
    RESULTS / "gate_confidence_threshold_sweep_v1.csv", index=False)
calibration.assign(overall_ece_10_bins=ece, overall_brier=overall["brier"],
                   overall_auroc_correct_vs_incorrect=extraction_auroc).to_csv(
    RESULTS / "extraction_calibration_by_slot_v1.csv")
plausible.to_csv(RESULTS / "plausible_error_gate_tests_v1.csv", index=False)
print("\n✓ Saved gate_by_slot_v1, gate_component_ablation_v1, "
      "gate_confidence_threshold_sweep_v1, extraction_calibration_by_slot_v1, "
      "plausible_error_gate_tests_v1 (.csv)")
