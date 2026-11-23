# ============================================================
# DOES CONFIDENCE DROP WHEN THE MESSAGE IS HARD TO READ? (Reviewer 3, comment 3)
#
# The 200-message corpus is easy to read, so it cannot show whether the
# extractor's self-reported confidence tracks extraction errors. This
# exploratory test sends, for five held-out providers, four TRUE claims
# (importance, direction, capacity limit, preferred start) at six levels of
# reading difficulty through the frozen extractor call:
#   plain, paraphrase (with unit or clock-word conversion), noisy (typos and
#   abbreviations), hedged, buried in a longer message, and underspecified
#   (no specific claim: the correct output is no_evidence).
# The intended meaning of every message is known by construction, so each
# extraction can be scored without annotators.
#
# Exploratory: it does not change the frozen corpus, prompt, gate or any
# reported result. Paste as a new cell at the end of the notebook.
# 120 API calls, resumable. Writes only:
#   results/hard_message_confidence_records_v1.jsonl
#   results/hard_message_confidence_tests_v1.csv
#   results/hard_message_confidence_by_level_v1.csv
# ============================================================

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd

_needed = ["client", "LLM_MODEL_DEV", "EXTRACTION_PROMPT", "APIExtractionOutputV2",
           "LLMExtractionOutput", "compute_language_gate", "final_sample_lookup", "profiles",
           "ISSUES", "PROJECT"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook first. Missing: {_missing}"
assert hashlib.sha256(EXTRACTION_PROMPT.encode("utf-8")).hexdigest() == (
    "d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7"), "Prompt differs from the frozen prompt."

if "build_api_input" not in globals():      # same reconstruction as in the rerun cell
    def build_api_input(sample):
        return {"sample_id": sample.sample_id, "current_offer": sample.current_offer,
                "prior_context": sample.prior_context, "provider_message": sample.message}

PROVIDERS = [5, 6, 7, 8, 9]
LEVELS = ["plain", "paraphrase", "noisy", "hedged", "buried", "underspecified"]
WEIGHT = {"q_kw": "w_quantity", "start_min": "w_activation_time",
          "duration_min": "w_duration", "compensation_eur": "w_compensation"}
PHRASE = {"q_kw": "the load-reduction quantity", "start_min": "the activation time",
          "duration_min": "the activation duration", "compensation_eur": "the compensation amount"}
SHORT = {"q_kw": "qty", "start_min": "start time", "duration_min": "duration", "compensation_eur": "payment"}
CLOCK_WORDS = {0: "four o'clock", 15: "a quarter past four", 30: "half past four", 45: "a quarter to five",
               60: "five o'clock", 75: "a quarter past five", 90: "half past five",
               105: "a quarter to six", 120: "six o'clock"}
NO_EVIDENCE = {"evidence_type": "no_evidence"}


def messages_for(provider_id):
    """claim -> (expected core fields, six messages in LEVELS order). All claims are true."""
    profile = profiles.iloc[provider_id]
    ranked = sorted(WEIGHT, key=lambda issue: profile[WEIGHT[issue]])
    least, most = ranked[0], ranked[-1]
    q_max, start = int(profile["q_max_kw"]), int(profile["preferred_start_min"])
    assert start in CLOCK_WORDS, start
    hour, minute = 16 + start // 60, start % 60
    clock, clock_12h = f"{hour}:{minute:02d}", f"{hour - 12}:{minute:02d}"
    top = PHRASE[most][0].upper() + PHRASE[most][1:]
    low = PHRASE[least][0].upper() + PHRASE[least][1:]
    return {
        "importance": (
            {"evidence_type": "issue_importance", "issue_1": most, "issue_2": least,
             "relation": "more_important_than"},
            [f"{top} is more important to us than {PHRASE[least]}.",
             f"{low} is secondary for us; what really counts is {PHRASE[most]}.",
             f"for us {SHORT[most]} is way more importnt then {SHORT[least]}, pls note",
             f"I think {PHRASE[most]} is probably a bit more important to us than {PHRASE[least]}, "
             "but I am not completely sure.",
             "Thanks for the quick reply, and apologies for the delay; we are short-staffed today. "
             f"One thing to keep in mind is that {PHRASE[most]} matters more to us than {PHRASE[least]}. "
             "Talk soon.",
             "Some of these terms matter more to us than others."]),
        "direction": (
            {"evidence_type": "preferred_direction", "issue": "q_kw", "relation": "prefer_lower"},
            ["We prefer lower load-reduction quantities.",
             "The less load we have to shed, the better for us.",
             "smaller kW reduction = better 4 us",
             "We would probably be more comfortable with a somewhat smaller reduction, I guess.",
             "Our production line is running a large order this week and the night shift starts soon. "
             "Because of that, we would prefer a smaller load reduction. Thanks for understanding.",
             "The quantity is something we have a view on."]),
        "limit": (
            {"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": q_max},
            [f"We cannot provide more than {q_max} kW of load reduction.",
             f"Our ceiling is {q_max / 1000:g} MW of load reduction; we cannot go above that.",
             f"max {q_max}kw load redction, cant do more",
             f"We probably cannot go much beyond roughly {q_max} kW.",
             "We checked with the plant manager this morning and the compressors are back online. "
             f"Please note that we cannot shed more than {q_max} kW. Everything else is as discussed.",
             "We have some limits on our side."]),
        "start": (
            {"evidence_type": "preferred_direction", "issue": "start_min", "relation": "preferred_value",
             "value": start},
            [f"Starting the reduction at {clock} would suit us best.",
             f"If we could choose, the reduction would begin at {CLOCK_WORDS[start]} in the afternoon.",
             f"start @ {clock_12h}pm works best 4 us",
             f"Something around {clock} would probably work best for us, give or take.",
             "The shift change is in the late afternoon and the furnace needs time to cool down. "
             f"For that reason, starting the reduction at {clock} would suit us best. "
             "Let us know if that works.",
             "The timing needs to work for us."]),
    }


def states_claim(item, expected):
    """Core content match: evidence type, issue(s), relation and value (unit, status, span ignored)."""
    if expected["evidence_type"] == "issue_importance" and item.get("relation") == "less_important_than":
        item = {**item, "issue_1": item.get("issue_2"), "issue_2": item.get("issue_1"),
                "relation": "more_important_than"}            # equivalent reversed form
    return all(item.get(k) == v or (k == "value" and item.get(k) is not None and float(item[k]) == float(v))
               for k, v in expected.items())


def auroc(positive_scores, negative_scores):
    pos, neg = np.asarray(positive_scores, float)[:, None], np.asarray(negative_scores, float)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


# Self-check of the scoring rule (no API).
_imp = {"evidence_type": "issue_importance", "issue_1": "q_kw", "issue_2": "start_min",
        "relation": "more_important_than"}
assert states_claim(dict(_imp), _imp)
assert states_claim({**_imp, "issue_1": "start_min", "issue_2": "q_kw", "relation": "less_important_than"}, _imp)
assert not states_claim({**_imp, "issue_1": "start_min", "issue_2": "q_kw"}, _imp)
assert states_claim({"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": 400.0},
                    {"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": 400})
assert not states_claim({"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": 0.4},
                        {"evidence_type": "constraint", "issue": "q_kw", "relation": "maximum", "value": 400})

# ------------------------------------------------------------
# 1. Extraction (resumable)
# ------------------------------------------------------------
RECORDS = PROJECT / "results" / "hard_message_confidence_records_v1.jsonl"
done = {}
if RECORDS.exists():
    with open(RECORDS, encoding="utf-8") as f:
        done = {r["sample_id"]: r for r in map(json.loads, f)}

plan = []
for provider_id in PROVIDERS:
    offer = dict(final_sample_lookup[f"FINAL_P{provider_id:03d}_CLEAN_DIRECTION"].current_offer)
    for claim, (expected, texts) in messages_for(provider_id).items():
        for level, message in zip(LEVELS, texts):
            plan.append({"sample_id": f"HARD_P{provider_id:03d}_{claim}_{level}", "provider_id": provider_id,
                         "claim": claim, "level": level, "message": message, "current_offer": offer,
                         "expected": NO_EVIDENCE if level == "underspecified" else expected})
print(f"Hard-message test: {len(plan)} messages, {len({p['message'] for p in plan})} distinct texts, "
      f"{len(done)} already extracted.")

for p in plan:
    if p["sample_id"] in done:
        continue
    sample = SimpleNamespace(sample_id=p["sample_id"], provider_id=p["provider_id"],
                             current_offer=p["current_offer"], prior_context=[], message=p["message"])
    response = client.responses.parse(
        model=LLM_MODEL_DEV, reasoning={"effort": "low"},
        input=[{"role": "system", "content": EXTRACTION_PROMPT},
               {"role": "user", "content": json.dumps(build_api_input(sample), ensure_ascii=False)}],
        text_format=APIExtractionOutputV2)
    extraction = LLMExtractionOutput.model_validate(response.output_parsed.model_dump()).model_dump()
    record = {"sample_id": p["sample_id"], "message": p["message"],
              "returned_model": str(getattr(response, "model", LLM_MODEL_DEV)),
              "response_id": getattr(response, "id", None), "extraction": extraction}
    with open(RECORDS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    done[p["sample_id"]] = record

# ------------------------------------------------------------
# 2. Scoring
# ------------------------------------------------------------
rows = []
for p in plan:
    extraction = done[p["sample_id"]]["extraction"]
    items = extraction["evidence"]
    abstained = all(it["evidence_type"] == "no_evidence" for it in items)
    correct = len(items) == 1 and states_claim(items[0], p["expected"])
    gate = compute_language_gate(
        sample=SimpleNamespace(sample_id=p["sample_id"], current_offer=p["current_offer"], prior_context=[]),
        raw_llm_payload=extraction, authoritative_profile=profiles.iloc[p["provider_id"]].copy())
    rows.append({
        "sample_id": p["sample_id"], "provider_id": p["provider_id"], "claim": p["claim"],
        "level": p["level"], "message": p["message"],
        "extracted": "; ".join(
            " ".join(str(it[k]) for k in ["evidence_type", "issue", "issue_1", "issue_2", "relation", "value",
                                          "unit", "constraint_status"] if it.get(k) is not None)
            for it in items),
        "correct": correct, "abstained": abstained,
        "error_kind": ("" if correct else "missed (abstained)" if abstained
                       else "invented evidence" if p["level"] == "underspecified" else "wrong content"),
        "confidence": float(extraction["extraction_confidence"]),
        "k_t": gate["k_t"], "a_t": gate["a_t"], "g_t": gate["g_t"],
        "accepted": bool(gate["apply_language_update"]),
    })
tests = pd.DataFrame(rows)
tests["level"] = pd.Categorical(tests["level"], LEVELS, ordered=True)

by_level = tests.groupby("level", observed=True).agg(
    n=("correct", "size"), correct=("correct", "sum"), abstained=("abstained", "sum"),
    confidence_mean=("confidence", "mean"), confidence_min=("confidence", "min"),
    confidence_max=("confidence", "max"), accepted=("accepted", "sum"))
by_level["accuracy"] = by_level["correct"] / by_level["n"]

c, y = tests["confidence"], tests["correct"]
bins = np.minimum((c * 10).astype(int), 9)
ece = float(sum(len(b) / len(tests) * abs(b["confidence"].mean() - b["correct"].mean())
                for _, b in tests.groupby(bins)))
errors = tests[~y]
wrong_accepted = errors[errors["accepted"]]

pd.set_option("display.width", 250)
print("\n=== BY DIFFICULTY LEVEL ===")
print(by_level[["n", "correct", "accuracy", "abstained", "confidence_mean", "confidence_min",
                "confidence_max", "accepted"]].to_string(float_format=lambda v: f"{v:.3f}"))
print("\n=== BY CLAIM AND LEVEL: correct / 5 (mean confidence) ===")
print(tests.groupby(["claim", "level"], observed=True)
      .apply(lambda g: f"{int(g['correct'].sum())}/5 ({g['confidence'].mean():.2f})").unstack().to_string())
print("\n=== ERRORS ===")
print(errors[["sample_id", "message", "extracted", "error_kind", "confidence", "accepted"]]
      .to_string(index=False, max_colwidth=70) if len(errors) else "none")

print(f"\nOverall: accuracy {y.mean():.3f} ({int(y.sum())}/{len(tests)}), mean confidence {c.mean():.3f}, "
      f"distinct confidence values {c.nunique()} (range {c.min():.2f}-{c.max():.2f}), "
      f"occupied calibration bins {bins.nunique()}, ECE (10 bins) {ece:.3f}, "
      f"Brier {((c - y) ** 2).mean():.3f}")
if 0 < len(errors) < len(tests):
    print(f"Confidence when correct {c[y].mean():.3f} vs. when wrong {c[~y].mean():.3f}; "
          f"AUROC correct vs. wrong {auroc(c[y], c[~y]):.3f} (0.5 = no discrimination).")
print(f"Wrong extractions that the gate would still accept: {len(wrong_accepted)} of {len(errors)}"
      + (f" (mean weight g_t {wrong_accepted['g_t'].mean():.2f})" if len(wrong_accepted) else "") + ".")

tests.to_csv(PROJECT / "results" / "hard_message_confidence_tests_v1.csv", index=False)
by_level.to_csv(PROJECT / "results" / "hard_message_confidence_by_level_v1.csv")
print("\n✓ Saved hard_message_confidence_tests_v1.csv and hard_message_confidence_by_level_v1.csv")
