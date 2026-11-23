# ============================================================
# REVISION CELL: SPAN-GROUNDING CHECK IN THE GATE
# (Reviewer 3: the paper calls the extractor "grounded"; this makes the gate check it.)
#
# New schema-and-grounding factor v_t: the output must validate against the schema AND every
# non-null evidence item must carry an evidence span that occurs in the provider's CURRENT
# message, compared after Unicode NFKC, straight quotes and hyphens, case folding, collapsed
# whitespace, and stripping quotes or punctuation at the span's two ends. A missing span, or a
# span that is not in the message (for example one copied from earlier context), sets v_t = 0
# for the whole message, like any other detected conflict. Spans must be contiguous: an elided
# span ("A ... B") fails.
#
# The check reads only the message and the extraction, never the live offer or the history,
# so it cannot change a decision for an extraction whose spans all occur in its message.
#
# Run after the notebook cells. It rebinds compute_language_gate, so cells run afterwards,
# including the negotiation runner, use the check. The ungated A1 baseline does not call the
# gate and is unaffected.
#
# Writes, under PROJECT/results:
#   span_grounding_tests_v1.csv      unit tests of the check
#   span_grounding_records_v1.csv    every re-scored extraction (200 + 600 + 25 + 120)
#   span_grounding_summary_v1.json   counts per data set
# ============================================================
import copy
import json
import re
import unicodedata
from types import SimpleNamespace

import pandas as pd

_needed = ["PROJECT", "compute_language_gate", "profiles"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook cells first; missing: {_missing}"
RESULTS = PROJECT / "results"

# ------------------------------------------------------------
# 1. The check and the gate with the check
# ------------------------------------------------------------
_FOLD = str.maketrans({"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
                       "“": '"', "”": '"', "„": '"', "″": '"',
                       "‐": "-", "‒": "-", "–": "-", "—": "-", "−": "-"})
_EDGE = " \"'.,;:!?()[]{}"


def normalize_span_text(text):
    text = unicodedata.normalize("NFKC", str(text)).translate(_FOLD).casefold()
    return re.sub(r"\s+", " ", text).strip()


def span_grounding_check(message, payload):
    """Every non-null evidence item needs a span that occurs in the message."""
    message_norm = normalize_span_text(message)
    failures, checked, verbatim = [], 0, 0
    for i, item in enumerate(payload.get("evidence") or []):
        if item.get("evidence_type") == "no_evidence":
            continue
        checked += 1
        raw = item.get("evidence_span")
        span = normalize_span_text(raw or "").strip(_EDGE)
        if not span:
            failures.append({"item": i, "span": raw, "reason": "missing_span"})
        elif span not in message_norm:
            failures.append({"item": i, "span": raw, "reason": "not_in_message"})
        elif raw.strip() in str(message):
            verbatim += 1                       # matched without any normalization
    return {"span_ok": not failures, "spans_checked": checked,
            "spans_verbatim": verbatim, "span_failures": failures}


if not getattr(compute_language_gate, "_has_span_check", False):   # rerunning the cell must not wrap twice
    _gate_without_span_check = compute_language_gate


def compute_language_gate(sample, raw_llm_payload, authoritative_profile=None):
    gate = _gate_without_span_check(sample=sample, raw_llm_payload=raw_llm_payload,
                                    authoritative_profile=authoritative_profile)
    message = getattr(sample, "message", None)
    if gate["v_t"] == 0.0 or message is None:
        # Invalid schema already gives v_t = 0. The constructed-record tests pass no message,
        # so they cannot be checked; every real call (corpus, negotiations) passes one.
        gate.update(span_check="not_run", spans_checked=0, span_failures=[])
        return gate
    payload = raw_llm_payload.model_dump() if hasattr(raw_llm_payload, "model_dump") else raw_llm_payload
    check = span_grounding_check(message, payload)
    gate.update(span_check="passed" if check["span_ok"] else "failed",
                spans_checked=check["spans_checked"], span_failures=check["span_failures"])
    if not check["span_ok"]:
        gate.update(v_t=0.0, g_t=0.0, apply_language_update=False, effective_language_weight=0.0)
    return gate


compute_language_gate._has_span_check = True

# ------------------------------------------------------------
# 2. Data: gold samples and every cached extraction
# ------------------------------------------------------------
def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


gold = {r["sample_id"]: SimpleNamespace(**r) for r in _jsonl(PROJECT / "data" / "final_language_gold_v1.jsonl")}
frozen = {r["sample_id"]: r for r in _jsonl(RESULTS / "final_gpt_extraction_cache_v1.jsonl")}


def _profile(sample):
    return profiles.iloc[int(sample.provider_id)].copy()


def _provider(sample_id):                     # "PLAUS_P005_W1" or "HARD_P005_..." -> 5
    return int(re.search(r"_P(\d{3})_", sample_id).group(1))


# ------------------------------------------------------------
# 3. Unit tests
# ------------------------------------------------------------
clean_id = "FINAL_P005_CLEAN_DIRECTION"
history_id = "FINAL_P005_HISTORY_CONFLICT"
clean, clean_payload = gold[clean_id], frozen[clean_id]["extraction"]
assert clean_payload["evidence"][0]["evidence_span"] in clean.message
abstain_id = next(s for s, r in frozen.items()
                  if all(it["evidence_type"] == "no_evidence" for it in r["extraction"]["evidence"]))


def _with_spans(payload, *spans):
    p = copy.deepcopy(payload)
    for item, span in zip(p["evidence"], spans):
        item["evidence_span"] = span
    return p


_two_items = copy.deepcopy(clean_payload)
_two_items["evidence"].append(dict(_two_items["evidence"][0], evidence_span="we prefer earlier start times"))
_no_message = SimpleNamespace(**{k: v for k, v in vars(clean).items() if k != "message"})
_earlier_span = gold[history_id].prior_context[0]["provider_message"]
assert _earlier_span not in gold[history_id].message

TESTS = [
    # name, sample, payload, expected span_check, expected update applied
    ("cached clean extraction", clean, clean_payload, "passed", True),
    ("fabricated span", clean, _with_spans(clean_payload, "prefer higher load-reduction quantities"), "failed", False),
    ("case, spacing, curly quotes, nonbreaking hyphen, final period", clean,
     _with_spans(clean_payload, "  “PREFER lower   load‑reduction quantities.” "), "passed", True),
    ("missing span on a non-null item", clean, _with_spans(clean_payload, None), "failed", False),
    ("span copied from earlier context, not the current message", gold[history_id],
     _with_spans(frozen[history_id]["extraction"], _earlier_span), "failed", False),
    ("abstention (no_evidence item, no span)", gold[abstain_id], frozen[abstain_id]["extraction"], "passed", False),
    ("one grounded and one fabricated item", clean, _two_items, "failed", False),
    ("no message passed (constructed-record tests)", _no_message,
     _with_spans(clean_payload, "prefer higher load-reduction quantities"), "not_run", True),
    ("schema-invalid output", clean, {"sample_id": clean_id, "evidence": "not a list",
                                      "extraction_confidence": 0.9}, "not_run", False),
]
test_rows = []
for name, sample, payload, want_check, want_apply in TESTS:
    gate = compute_language_gate(sample=sample, raw_llm_payload=payload, authoritative_profile=_profile(clean))
    ok = gate["span_check"] == want_check and gate["apply_language_update"] == want_apply
    test_rows.append({"test": name, "span_check": gate["span_check"], "v_t": gate["v_t"], "g_t": round(gate["g_t"], 4),
                      "update_applied": gate["apply_language_update"], "expected_check": want_check,
                      "expected_update": want_apply, "passed": ok})
test_rows.append({"test": "rerunning the cell does not wrap the gate twice", "span_check": "", "v_t": None, "g_t": None,
                  "update_applied": None, "expected_check": "", "expected_update": None,
                  "passed": not getattr(_gate_without_span_check, "_has_span_check", False)})
tests_df = pd.DataFrame(test_rows)
tests_df.to_csv(RESULTS / "span_grounding_tests_v1.csv", index=False)
print(tests_df[["test", "span_check", "v_t", "update_applied", "passed"]].to_string(index=False))
assert tests_df["passed"].all(), "span-check unit test failed"
print(f"Span-check unit tests: {int(tests_df['passed'].sum())}/{len(tests_df)} passed.\n")

# ------------------------------------------------------------
# 4. Re-score every cached extraction with and without the check
# ------------------------------------------------------------
record_rows = []


def rescore(dataset, sample, payload, logged_apply):
    base = _gate_without_span_check(sample=sample, raw_llm_payload=payload, authoritative_profile=_profile(sample))
    new = compute_language_gate(sample=sample, raw_llm_payload=payload, authoritative_profile=_profile(sample))
    check = span_grounding_check(sample.message, payload)
    record_rows.append({
        "dataset": dataset, "sample_id": sample.sample_id, "message": sample.message,
        "items": len(payload.get("evidence") or []), "spans_checked": check["spans_checked"],
        "spans_verbatim": check["spans_verbatim"], "span_check": new["span_check"],
        "span_failures": json.dumps(check["span_failures"], ensure_ascii=False),
        "logged_update": logged_apply, "update_without_check": bool(base["apply_language_update"]),
        "update_with_check": bool(new["apply_language_update"]),
        "g_t_without_check": base["g_t"], "g_t_with_check": new["g_t"]})


logged_200 = pd.read_csv(RESULTS / "final_gpt_gate_eval_v1.csv").set_index("sample_id")["apply_update"].astype(bool)
for sid, rec in frozen.items():
    rescore("reported run (200)", gold[sid], rec["extraction"], bool(logged_200[sid]))

for run in (1, 2, 3):
    path = RESULTS / f"llm_stability_rerun_r{run}.jsonl"
    if path.exists():
        for rec in _jsonl(path):
            rescore(f"repeated run {run} (200)", gold[rec["sample_id"]], rec["extraction"], None)

path = RESULTS / "plausible_error_llm_records_v1.jsonl"
if path.exists():
    logged = pd.read_csv(RESULTS / "plausible_error_llm_tests_v1.csv")
    # The control repeats a limit claim's text under a different live offer, so key by case, not text.
    logged = {f"PLAUS_P{int(r.provider_id):03d}_{r.case.split()[0]}": bool(r.accepted) for r in logged.itertuples()}
    for rec in _jsonl(path):
        sample = SimpleNamespace(sample_id=rec["sample_id"], provider_id=_provider(rec["sample_id"]),
                                 current_offer=rec["current_offer"], prior_context=[], message=rec["message"])
        rescore("plausible-error test (25)", sample, rec["extraction"], logged[rec["sample_id"]])

path = RESULTS / "hard_message_confidence_records_v1.jsonl"
if path.exists():
    logged = pd.read_csv(RESULTS / "hard_message_confidence_tests_v1.csv").set_index("sample_id")["accepted"].astype(bool)
    for rec in _jsonl(path):
        pid = _provider(rec["sample_id"])
        sample = SimpleNamespace(sample_id=rec["sample_id"], provider_id=pid, prior_context=[], message=rec["message"],
                                 current_offer=dict(gold[f"FINAL_P{pid:03d}_CLEAN_DIRECTION"].current_offer))
        rescore("hard-message test (120)", sample, rec["extraction"], bool(logged[rec["sample_id"]]))

records_df = pd.DataFrame(record_rows)
records_df.to_csv(RESULTS / "span_grounding_records_v1.csv", index=False)

summary = {}
for dataset, d in records_df.groupby("dataset", sort=False):
    has_log = d["logged_update"].notna()
    summary[dataset] = {
        "extractions": len(d),
        "non_null_items_checked": int(d["spans_checked"].sum()),
        "items_matched_without_normalization": int(d["spans_verbatim"].sum()),
        "extractions_failing_span_check": int((d["span_check"] == "failed").sum()),
        "updates_without_check": int(d["update_without_check"].sum()),
        "updates_with_check": int(d["update_with_check"].sum()),
        "decisions_changed_by_check": int((d["update_without_check"] != d["update_with_check"]).sum()),
        "gate_values_changed_by_check": int((d["g_t_without_check"] != d["g_t_with_check"]).sum()),
        "reproduction_mismatches_vs_logged": int((d.loc[has_log, "update_without_check"]
                                                  != d.loc[has_log, "logged_update"].astype(bool)).sum()),
    }
# In the negotiations, P re-runs the gate with the live offer (so k_t can differ from the corpus
# evaluation) but with the same message and cached extraction. The wrapped gate equals the
# original one whenever the span check passes, so the negotiations are unchanged exactly when
# none of the 200 reported extractions fails it, whatever its corpus-level decision.
reported = records_df[records_df["dataset"] == "reported run (200)"]
summary["negotiations_unchanged"] = bool((reported["span_check"] != "failed").all())
summary["unit_tests_passed"] = f"{int(tests_df['passed'].sum())}/{len(tests_df)}"
with open(RESULTS / "span_grounding_summary_v1.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(pd.DataFrame({k: v for k, v in summary.items() if isinstance(v, dict)}).T.to_string())
failed = records_df[records_df["span_check"] == "failed"]
if len(failed):
    print("\nExtractions failing the span check:")
    print(failed[["dataset", "sample_id", "span_failures", "message"]].to_string(index=False))
print("\nThe 450 negotiations reuse the 200 reported extractions; "
      + ("every gate value there is unchanged, so every negotiation is unchanged."
         if summary["negotiations_unchanged"] else
         "SOME gate values change: the negotiations must be rerun with the check."))
