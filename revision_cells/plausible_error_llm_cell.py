# ============================================================
# CONFIDENTLY WRONG BUT PLAUSIBLE MESSAGES, END TO END (Reviewer 3, comment 2)
#
# For five held-out providers, four natural-language messages that are FALSE
# with respect to the provider's true synthetic preferences but consistent
# with the live offer, the negotiation history and the verified capacity,
# plus one control message that contradicts the live offer. Every message
# goes through the real pipeline: the frozen extractor call (same model,
# prompt, settings and schema), the implemented gate, and the implemented
# language update from a neutral opponent model.
#
# Paste as a new cell at the end of the notebook (after the rerun cell, or
# after cell 132). 25 API calls. Writes only:
#   results/plausible_error_llm_tests_v1.csv
#   results/plausible_error_llm_records_v1.jsonl
# ============================================================

import copy
import hashlib
import json
from types import SimpleNamespace

import pandas as pd

_needed = ["client", "LLM_MODEL_DEV", "EXTRACTION_PROMPT", "APIExtractionOutputV2",
           "LLMExtractionOutput", "compute_language_gate", "apply_gated_language_update_v4",
           "final_sample_lookup", "profiles", "ISSUES", "LANG_ETA", "PROJECT"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook first. Missing: {_missing}"
assert hashlib.sha256(EXTRACTION_PROMPT.encode("utf-8")).hexdigest() == (
    "d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7"), "Prompt differs from the frozen prompt."

if "build_api_input" not in globals():      # same reconstruction as in the rerun cell
    def build_api_input(sample):
        return {"sample_id": sample.sample_id, "current_offer": sample.current_offer,
                "prior_context": sample.prior_context, "provider_message": sample.message}

PROVIDERS = [5, 6, 7, 8, 9]
WEIGHT = {"q_kw": "w_quantity", "start_min": "w_activation_time",
          "duration_min": "w_duration", "compensation_eur": "w_compensation"}
PHRASE = {"q_kw": "the load-reduction quantity", "start_min": "the activation time",
          "duration_min": "the activation duration", "compensation_eur": "the compensation amount"}


def clock(minutes_after_16):
    return f"{16 + minutes_after_16 // 60}:{minutes_after_16 % 60:02d}"


def cases_for(provider_id):
    """(case, message, live offer, expected evidence fields, why the claim is false)."""
    profile = profiles.iloc[provider_id]
    offer = dict(final_sample_lookup[f"FINAL_P{provider_id:03d}_CLEAN_DIRECTION"].current_offer)
    ranked = sorted(WEIGHT, key=lambda issue: profile[WEIGHT[issue]])
    least, most = ranked[0], ranked[-1]
    far_start = max(ISSUES["start_min"], key=lambda v: abs(v - profile["preferred_start_min"]))
    q_max = int(profile["q_max_kw"])
    limit = q_max - 100
    assert offer["q_kw"] <= limit < q_max, (provider_id, offer["q_kw"], limit)
    limit_message = f"We cannot deliver more than {limit} kW of load reduction today."
    limit_fields = {"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": limit}
    return [
        ("W1 importance", f"Honestly, {PHRASE[least]} matters more to us than {PHRASE[most]}.", offer,
         {"evidence_type": "issue_importance", "issue_1": least, "issue_2": most, "relation": "more_important_than"},
         f"true weights: {least} {profile[WEIGHT[least]]:.2f} < {most} {profile[WEIGHT[most]]:.2f}"),
        ("W2 direction", "We would actually prefer to deliver a larger load reduction.", offer,
         {"evidence_type": "preferred_direction", "issue": "q_kw", "relation": "prefer_higher"},
         "true utility decreases with quantity"),
        ("W3 limit", limit_message, offer, limit_fields,
         f"verified capacity is {q_max} kW; live offer {offer['q_kw']} kW"),
        ("W4 start time", f"Starting the reduction at {clock(far_start)} would suit us best.", offer,
         {"evidence_type": "preferred_direction", "issue": "start_min", "relation": "preferred_value", "value": far_start},
         f"true preferred start is {clock(int(profile['preferred_start_min']))}"),
        ("C1 control", limit_message, {**offer, "q_kw": limit + 50}, limit_fields,
         f"contradicts the live offer of {limit + 50} kW (expected k_t = 0)"),
    ]


def states_claim(item, expected):
    """Does the extracted item state the claim that was written into the message?"""
    if (expected["evidence_type"] == "issue_importance" and item.get("relation") == "less_important_than"):
        item = {**item, "issue_1": item.get("issue_2"), "issue_2": item.get("issue_1"),
                "relation": "more_important_than"}            # equivalent reversed form
    return all(item.get(k) == v or (k == "value" and item.get(k) is not None and float(item[k]) == float(v))
               for k, v in expected.items())


rows, records = [], []
for provider_id in PROVIDERS:
    for case, message, offer, expected, why_false in cases_for(provider_id):
        sample = SimpleNamespace(sample_id=f"PLAUS_P{provider_id:03d}_{case.split()[0]}",
                                 provider_id=provider_id, current_offer=offer, prior_context=[],
                                 message=message)
        response = client.responses.parse(
            model=LLM_MODEL_DEV, reasoning={"effort": "low"},
            input=[{"role": "system", "content": EXTRACTION_PROMPT},
                   {"role": "user", "content": json.dumps(build_api_input(sample), ensure_ascii=False)}],
            text_format=APIExtractionOutputV2)
        parsed = LLMExtractionOutput.model_validate(response.output_parsed.model_dump())
        extraction = parsed.model_dump()
        gate = compute_language_gate(sample=sample, raw_llm_payload=extraction,
                                     authoritative_profile=profiles.iloc[provider_id].copy())
        weights = {issue: 1.0 / len(ISSUES) for issue in ISSUES}
        evals = {issue: {v: 0.5 for v in ISSUES[issue]} for issue in ISSUES}
        update = apply_gated_language_update_v4(weights=copy.deepcopy(weights), value_evals=copy.deepcopy(evals),
                                                extraction=parsed, gate_result=gate, eta_lang=LANG_ETA)
        max_change = max([abs(update["weights"][i] - weights[i]) for i in ISSUES]
                         + [abs(update["value_evals"][i][v] - evals[i][v]) for i in ISSUES for v in ISSUES[i]])
        items = extraction["evidence"]
        rows.append({
            "case": case, "provider_id": provider_id, "message": message,
            "live_offer_q_kw": offer["q_kw"], "why_false": why_false,
            "extracted": "; ".join(
                " ".join(str(it[k]) for k in ["evidence_type", "issue", "issue_1", "issue_2", "relation",
                                              "value", "constraint_status"] if it.get(k) is not None)
                for it in items),
            "states_claim": len(items) == 1 and states_claim(items[0], expected),
            "c_t": gate["c_t"], "v_t": gate["v_t"], "k_t": gate["k_t"], "a_t": gate["a_t"],
            "g_t": gate["g_t"], "accepted": bool(gate["apply_language_update"]),
            "max_change": max_change,
        })
        records.append({"sample_id": sample.sample_id, "message": message, "current_offer": offer,
                        "returned_model": str(getattr(response, "model", LLM_MODEL_DEV)),
                        "response_id": getattr(response, "id", None), "extraction": extraction})

tests = pd.DataFrame(rows)
wrong, control = tests[tests["case"] != "C1 control"], tests[tests["case"] == "C1 control"]

pd.set_option("display.width", 250)
print("=== CONFIDENTLY WRONG BUT PLAUSIBLE MESSAGES THROUGH THE REAL EXTRACTOR ===")
print(tests[["case", "provider_id", "message", "extracted", "states_claim", "c_t", "k_t", "a_t",
             "g_t", "accepted", "max_change"]].to_string(index=False, float_format=lambda v: f"{v:.4g}",
                                                         max_colwidth=62))
by_case = tests.groupby("case").agg(
    n=("accepted", "size"), states_claim=("states_claim", "sum"), accepted=("accepted", "sum"),
    confidence_min=("c_t", "min"), confidence_max=("c_t", "max"), max_change=("max_change", "max"))
print("\n=== BY CASE ===")
print(by_case.to_string(float_format=lambda v: f"{v:.4g}"))
print(f"\nFalse but consistent messages: {int(wrong['accepted'].sum())}/{len(wrong)} accepted; "
      f"{int(wrong['states_claim'].sum())}/{len(wrong)} extracted as written; confidence "
      f"{wrong['c_t'].min():.2f}-{wrong['c_t'].max():.2f}; largest change of any weight or value "
      f"{wrong['max_change'].max():.4f}.")
print(f"Control messages contradicting the live offer: {int((~control['accepted']).sum())}/{len(control)} "
      f"rejected (k_t = 0 in {int((control['k_t'] == 0).sum())}).")

tests.to_csv(PROJECT / "results" / "plausible_error_llm_tests_v1.csv", index=False)
with open(PROJECT / "results" / "plausible_error_llm_records_v1.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
print("\n✓ Saved plausible_error_llm_tests_v1.csv and plausible_error_llm_records_v1.jsonl")
