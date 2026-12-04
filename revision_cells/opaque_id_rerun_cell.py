# ============================================================
# DOES THE SAMPLE IDENTIFIER INFLUENCE EXTRACTION? (second-round review)
#
# Every extractor call sends the message together with its sample_id (build_api_input).
# The IDs of the 200-message corpus name the message category (for example
# FINAL_P005_HISTORY_CONFLICT), and the hard-message and plausible-error tests used IDs
# that name the claim and the difficulty level (for example HARD_P005_limit_underspecified).
# This cell repeats all 345 extractions with the SAME prompt, model, reasoning effort,
# schema, stored offer, context and message, and replaces only the ID by an opaque one
# (random hex, fixed seed). It then compares the paired outputs with the reported ones and,
# for the corpus, with the three same-ID repeats of the stability test, which measure how
# much two identical calls already differ.
#
# Exploratory: changes no frozen file and no reported result.
# Local run:  python -P run_cells_locally.py <notebook> <project> --api 2.5 --only opaque_id_rerun_cell.py
# 345 API calls, resumable. Writes only:
#   results/opaque_id_rerun_records_v1.jsonl
#   results/opaque_id_rerun_per_sample_v1.csv
#   results/opaque_id_rerun_summary_v1.json
# ============================================================
import hashlib
import json
import math
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

_needed = ["client", "LLM_MODEL_DEV", "EXTRACTION_PROMPT", "APIExtractionOutputV2", "LLMExtractionOutput",
           "semantic_signature", "compute_language_gate", "apply_gated_language_update_v4",
           "final_sample_lookup", "final_language_gold_index_df", "gold_gate_validation_df",
           "cache_record_lookup", "profiles", "ISSUES", "LANG_ETA", "PROJECT"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook first. Missing: {_missing}"
PROMPT_SHA256 = "d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7"
assert hashlib.sha256(EXTRACTION_PROMPT.encode("utf-8")).hexdigest() == PROMPT_SHA256, "Prompt differs."

CELL_DIR = Path(globals().get("CELL_DIR", "."))       # folder holding the earlier revision cells
RESULTS = PROJECT / "results"
RECORDS = RESULTS / "opaque_id_rerun_records_v1.jsonl"
OPAQUE_SEED = 20261202
STREAM_SLOTS = ["clean_direction", "clean_pairwise", "clean_importance",          # the messages that
                "bid_conflict", "history_conflict", "incorrect_numeric"]          # negotiations use
base_gate = globals().get("_gate_without_span_check", compute_language_gate)   # gate as in the reported runs


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def definitions_of(filename, stop):
    """Definitions and self-checks of an earlier cell, without its API calls."""
    src = (CELL_DIR / filename).read_text(encoding="utf-8")
    assert stop in src, (filename, stop)
    ns = dict(globals())
    exec(compile(src.split(stop)[0], filename, "exec"), ns)
    return ns


hard = definitions_of("hard_message_confidence_cell.py", "# 1. Extraction (resumable)")
plaus = definitions_of("plausible_error_llm_cell.py", "rows, records = [], []")
span = definitions_of("span_grounding_cell.py", "# 2. Data: gold samples")

# ------------------------------------------------------------
# 1. The 345 inputs, rebuilt exactly as in the reported tests
# ------------------------------------------------------------
SAMPLE_IDS = final_language_gold_index_df["sample_id"].tolist()
SLOT = final_language_gold_index_df.set_index("sample_id")["slot"].to_dict()
CATEGORY = final_language_gold_index_df.set_index("sample_id")["category"].to_dict()
EXPECTED_UPDATE = gold_gate_validation_df.set_index("sample_id")["expected_update"].astype(bool).to_dict()
hard_original = {r["sample_id"]: r for r in load_jsonl(RESULTS / "hard_message_confidence_records_v1.jsonl")}
plaus_original = {r["sample_id"]: r for r in load_jsonl(RESULTS / "plausible_error_llm_records_v1.jsonl")}

items = []
for sid in SAMPLE_IDS:
    s = final_sample_lookup[sid]
    items.append({"dataset": "corpus", "original_id": sid, "provider_id": int(s.provider_id),
                  "current_offer": s.current_offer, "prior_context": s.prior_context, "message": s.message,
                  "group": SLOT[sid], "expected": None})
for provider_id in hard["PROVIDERS"]:
    offer = dict(final_sample_lookup[f"FINAL_P{provider_id:03d}_CLEAN_DIRECTION"].current_offer)
    for claim, (expected, texts) in hard["messages_for"](provider_id).items():
        for level, message in zip(hard["LEVELS"], texts):
            sid = f"HARD_P{provider_id:03d}_{claim}_{level}"
            assert hard_original[sid]["message"] == message, sid
            items.append({"dataset": "hard", "original_id": sid, "provider_id": provider_id,
                          "current_offer": offer, "prior_context": [], "message": message, "group": level,
                          "expected": hard["NO_EVIDENCE"] if level == "underspecified" else expected})
for provider_id in plaus["PROVIDERS"]:
    for case, message, offer, expected, _ in plaus["cases_for"](provider_id):
        sid = f"PLAUS_P{provider_id:03d}_{case.split()[0]}"
        assert plaus_original[sid]["message"] == message and plaus_original[sid]["current_offer"] == offer, sid
        items.append({"dataset": "plausible", "original_id": sid, "provider_id": provider_id,
                      "current_offer": offer, "prior_context": [], "message": message, "group": case,
                      "expected": expected})
assert len(items) == 345 and len({it["original_id"] for it in items}) == 345

rng, used = random.Random(OPAQUE_SEED), set()
for it in items:
    code = f"M{rng.getrandbits(24):06x}"
    while code in used:
        code = f"M{rng.getrandbits(24):06x}"
    used.add(code)
    it["opaque_id"] = code


def payload(it):
    # Same keys, order and values as build_api_input(); only sample_id differs.
    return {"sample_id": it["opaque_id"], "current_offer": it["current_offer"],
            "prior_context": it["prior_context"], "provider_message": it["message"]}


for it in items:   # nothing in the payload names the category, claim or level any more
    text = json.dumps(payload(it), ensure_ascii=False)
    hint = it["original_id"].split("_", 2)[2]          # HISTORY_CONFLICT, limit_underspecified, W1, ...
    assert not any(t in text for t in ("FINAL_", "HARD_", "PLAUS_")) and hint not in text, it["original_id"]

# ------------------------------------------------------------
# 2. Extraction with opaque IDs (resumable)
# ------------------------------------------------------------
done = {r["original_id"]: r for r in load_jsonl(RECORDS)} if RECORDS.exists() else {}
todo = [it for it in items if it["original_id"] not in done]
print(f"Opaque-ID rerun: {len(items)} messages, {len(done)} already extracted, {len(todo)} to call "
      f"(model {LLM_MODEL_DEV}, reasoning effort low).", flush=True)
failures = []
for i, it in enumerate(todo, start=1):
    called_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    started = time.perf_counter()
    try:
        response = client.responses.parse(
            model=LLM_MODEL_DEV, reasoning={"effort": "low"},
            input=[{"role": "system", "content": EXTRACTION_PROMPT},
                   {"role": "user", "content": json.dumps(payload(it), ensure_ascii=False)}],
            text_format=APIExtractionOutputV2)
        latency_s = time.perf_counter() - started
        if response.output_parsed is None:
            raise RuntimeError("No parsed output returned.")
        internal = LLMExtractionOutput.model_validate(response.output_parsed.model_dump())
        if internal.sample_id != it["opaque_id"]:
            raise RuntimeError("Returned sample_id mismatch.")
    except Exception as e:
        if "budget cap" in str(e):
            print(f"  stopped: {e}")
            break
        # shortcut: no auto-retry; run the cell again to fill gaps (it resumes)
        failures.append((it["original_id"], f"{type(e).__name__}: {e}"))
        print(f"  x {it['original_id']}: {type(e).__name__}", flush=True)
        continue
    usage = response.usage
    record = {"dataset": it["dataset"], "original_id": it["original_id"], "opaque_id": it["opaque_id"],
              "prompt_sha256": PROMPT_SHA256, "requested_model": str(LLM_MODEL_DEV),
              "returned_model": str(getattr(response, "model", LLM_MODEL_DEV)),
              "response_id": getattr(response, "id", None), "extraction": internal.model_dump(),
              "usage": {"input_tokens": getattr(usage, "input_tokens", None),
                        "output_tokens": getattr(usage, "output_tokens", None)},
              "latency_s": round(latency_s, 4), "called_at_utc": called_at}
    with open(RECORDS, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    done[it["original_id"]] = record
    if i % 25 == 0:
        print(f"  {i}/{len(todo)} done", flush=True)
assert len(done) == len(items), (f"{len(items) - len(done)} extractions missing ({len(failures)} failed "
                                 "this pass): run the cell again to resume.")

# ------------------------------------------------------------
# 3. Scoring: each test's own correctness rule; the gate with the span check
# ------------------------------------------------------------
CORE = ["evidence_type", "issue", "issue_1", "issue_2", "relation", "value", "comparison_value", "unit",
        "constraint_status"]
NEUTRAL_W = {i: 1.0 / len(ISSUES) for i in ISSUES}
NEUTRAL_V = {i: {v: 0.5 for v in ISSUES[i]} for i in ISSUES}


def as_vector(weights, evals):
    return np.array([weights[i] for i in ISSUES] + [evals[i][v] for i in ISSUES for v in ISSUES[i]], float)


NEUTRAL = as_vector(NEUTRAL_W, NEUTRAL_V)


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v


def content_key(evidence):
    """Extracted content without span and confidence."""
    return tuple(sorted(repr(tuple(_num(e.get(k)) for k in CORE)) for e in evidence))


def score(it, extraction):
    sid = it["original_id"]
    if it["dataset"] == "corpus":
        sample = final_sample_lookup[sid]
        gold = Counter(semantic_signature(x) for x in sample.gold_evidence)
        pred = Counter(semantic_signature(x) for x in
                       LLMExtractionOutput.model_validate(extraction).model_dump()["evidence"])
        correct = gold == pred
    else:
        sample = SimpleNamespace(sample_id=sid, provider_id=it["provider_id"], current_offer=it["current_offer"],
                                 prior_context=[], message=it["message"])
        rule = hard["states_claim"] if it["dataset"] == "hard" else plaus["states_claim"]
        correct = len(extraction["evidence"]) == 1 and rule(extraction["evidence"][0], it["expected"])
    gate = base_gate(sample=sample, raw_llm_payload=extraction,
                     authoritative_profile=profiles.iloc[it["provider_id"]].copy())
    spans = span["span_grounding_check"](it["message"], extraction)
    accepted = bool(gate["apply_language_update"]) and spans["span_ok"]
    if accepted:   # the method's update from a neutral model: equal vectors mean equal updates from any state
        out = apply_gated_language_update_v4(weights=dict(NEUTRAL_W), value_evals={i: dict(v) for i, v in NEUTRAL_V.items()},
                                             extraction=LLMExtractionOutput.model_validate(extraction),
                                             gate_result=gate, eta_lang=LANG_ETA)
        update = as_vector(out["weights"], out["value_evals"])
    else:
        update = NEUTRAL
    return {"correct": bool(correct),
            "abstained": all(e["evidence_type"] == "no_evidence" for e in extraction["evidence"]),
            "confidence": float(extraction["extraction_confidence"]),
            "accepted": accepted, "g_t": float(gate["g_t"]) if accepted else 0.0,
            "span_failures": len(spans["span_failures"]),
            "content": content_key(extraction["evidence"]), "update": update}


corpus_runs = {"r0": cache_record_lookup}
for r in (1, 2, 3):
    path = RESULTS / f"llm_stability_rerun_r{r}.jsonl"
    if path.exists():
        corpus_runs[f"r{r}"] = {x["sample_id"]: x for x in load_jsonl(path)}
sources = {"corpus": corpus_runs, "hard": {"r0": hard_original}, "plausible": {"r0": plaus_original}}
for name, runs in sources.items():
    runs["opaque"] = {it["original_id"]: done[it["original_id"]] for it in items if it["dataset"] == name}
    assert all(len(recs) == len(runs["opaque"]) for recs in runs.values()), name

rows = []
for it in items:
    for run, recs in sources[it["dataset"]].items():
        rows.append({"dataset": it["dataset"], "run": run, "original_id": it["original_id"],
                     "opaque_id": it["opaque_id"], "group": it["group"],
                     **score(it, recs[it["original_id"]]["extraction"])})
scored = pd.DataFrame(rows)
corpus_mask = scored["dataset"] == "corpus"
scored.loc[corpus_mask, "gate_correct"] = [
    a == EXPECTED_UPDATE[s] for a, s in zip(scored.loc[corpus_mask, "accepted"], scored.loc[corpus_mask, "original_id"])]


def ece(df):
    bins = np.minimum((df["confidence"] * 10).astype(int), 9)
    return float(sum(len(b) / len(df) * abs(b["confidence"].mean() - b["correct"].mean())
                     for _, b in df.groupby(bins)))


def run_summary(df):
    out = {"n": len(df), "correct": int(df["correct"].sum()), "accuracy": float(df["correct"].mean()),
           "abstained": int(df["abstained"].sum()), "confidence_mean": float(df["confidence"].mean()),
           "confidence_min": float(df["confidence"].min()), "accepted": int(df["accepted"].sum()),
           "span_failures": int(df["span_failures"].sum()), "ece_10_bins": ece(df),
           "brier": float(((df["confidence"] - df["correct"]) ** 2).mean())}
    if df["dataset"].iloc[0] == "corpus":
        cat = df["original_id"].map(CATEGORY)
        out.update({"gate_correct": int(df["gate_correct"].sum()),
                    "accepted_clean": int(df.loc[cat == "clean", "accepted"].sum()),
                    "accepted_corrupted": int(df.loc[cat == "corrupted", "accepted"].sum()),
                    "accepted_noninformative": int(df.loc[cat == "noninformative", "accepted"].sum()),
                    "ambiguous_abstained": int(df.loc[df["group"] == "ambiguous", "abstained"].sum())})
    return out


def mcnemar_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def compare(dataset, a, b, mask=None):
    A = scored[(scored["dataset"] == dataset) & (scored["run"] == a)].set_index("original_id")
    B = scored[(scored["dataset"] == dataset) & (scored["run"] == b)].set_index("original_id").loc[A.index]
    if mask is not None:
        A, B = A[mask(A)], B[mask(A)]
    lost, gained = int((A["correct"] & ~B["correct"]).sum()), int((~A["correct"] & B["correct"]).sum())
    return {"dataset": dataset, "pair": f"{a} vs {b}", "n": len(A),
            "content_differs": int((A["content"] != B["content"]).sum()),
            "gate_flips": int((A["accepted"] != B["accepted"]).sum()),
            "update_differs": int(sum(np.max(np.abs(x - y)) > 1e-12 for x, y in zip(A["update"], B["update"]))),
            "correct_lost": lost, "correct_gained": gained, "mcnemar_p": mcnemar_exact(lost, gained),
            "confidence_mean_change": float((B["confidence"] - A["confidence"]).mean()),
            "confidence_changed": int((B["confidence"] != A["confidence"]).sum())}


summary_rows = [{"dataset": d, "run": r, **run_summary(g)} for (d, r), g in scored.groupby(["dataset", "run"], sort=False)]
summary = pd.DataFrame(summary_rows)
same_id_runs = [r for r in corpus_runs if r != "opaque"]
pairs = ([compare("corpus", a, b) for i, a in enumerate(same_id_runs) for b in same_id_runs[i + 1:]]
         + [compare("corpus", r, "opaque") for r in same_id_runs]
         + [compare("hard", "r0", "opaque"), compare("plausible", "r0", "opaque")])
in_stream = lambda df: df["group"].isin(STREAM_SLOTS)
stream_pairs = ([compare("corpus", a, b, in_stream) for i, a in enumerate(same_id_runs) for b in same_id_runs[i + 1:]]
                + [compare("corpus", r, "opaque", in_stream) for r in same_id_runs])
pairs_df, stream_df = pd.DataFrame(pairs), pd.DataFrame(stream_pairs)

opq = pd.DataFrame(done.values())
corpus_opq = opq[opq["dataset"] == "corpus"].set_index("original_id")
token_change = pd.Series({sid: corpus_opq.loc[sid, "usage"]["input_tokens"] - cache_record_lookup[sid]["usage"]["input_tokens"]
                          for sid in SAMPLE_IDS})
cost = (sum(u["input_tokens"] * INPUT_USD_PER_M + u["output_tokens"] * OUTPUT_USD_PER_M for u in opq["usage"]) / 1e6
        if "INPUT_USD_PER_M" in globals() else None)

# ------------------------------------------------------------
# 4. Report
# ------------------------------------------------------------
pd.set_option("display.width", 250)
cols = ["dataset", "run", "n", "correct", "accuracy", "abstained", "confidence_mean", "confidence_min", "accepted",
        "span_failures", "ece_10_bins", "brier", "gate_correct", "accepted_clean", "accepted_corrupted",
        "accepted_noninformative", "ambiguous_abstained"]
print("\n=== PER RUN (r0 = reported; r1-r3 = same-ID repeats; opaque = this cell) ===")
print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\n=== PAIRED DIFFERENCES (all messages) ===")
print(pairs_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("\n=== PAIRED DIFFERENCES, CORPUS MESSAGES USED IN NEGOTIATIONS (6 slots x 25) ===")
print(stream_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

for d in ["hard", "plausible"]:
    tab = scored[scored["dataset"] == d].groupby(["group", "run"], sort=False).agg(
        c=("correct", "sum"), n=("correct", "size"), conf=("confidence", "mean"), acc=("accepted", "sum"))
    tab["cell"] = [f"{int(c)}/{n} ({conf:.2f}; {int(a)})" for c, n, conf, a in zip(tab.c, tab.n, tab.conf, tab.acc)]
    print(f"\n=== {d.upper()}: correct / n (mean confidence; accepted) by group ===")
    print(tab["cell"].unstack().to_string())

same = pairs_df[pairs_df["pair"].isin([f"{a} vs {b}" for i, a in enumerate(same_id_runs) for b in same_id_runs[i + 1:]])]
vs_opaque = pairs_df[(pairs_df["dataset"] == "corpus") & pairs_df["pair"].str.endswith("opaque")]
corpus_summary = summary[summary["dataset"] == "corpus"].set_index("run")
print("\n=== IN SHORT ===")
print(f"Corpus exact match: opaque {corpus_summary.loc['opaque', 'correct']}/200; same-ID runs "
      f"{sorted(corpus_summary.drop(index='opaque')['correct'].astype(int).tolist())}/200.")
print(f"Content differences between two same-ID runs: {same['content_differs'].min()}-{same['content_differs'].max()} "
      f"of 200; opaque vs a same-ID run: {vs_opaque['content_differs'].min()}-{vs_opaque['content_differs'].max()}.")
print(f"Gate-decision flips: same-ID pairs {same['gate_flips'].min()}-{same['gate_flips'].max()}; "
      f"opaque vs same-ID {vs_opaque['gate_flips'].min()}-{vs_opaque['gate_flips'].max()}.")
print(f"Input tokens, opaque minus reported (corpus): min {token_change.min()}, median {token_change.median():.0f}, "
      f"max {token_change.max()}.")
print(f"Returned models: reported {sorted({r.get('returned_model') for r in cache_record_lookup.values()})}; "
      f"opaque {sorted(opq['returned_model'].unique())}.")
if cost is not None:
    print(f"Cost of the 345 opaque-ID calls at the notebook's prices: ${cost:.3f}")

per_sample = scored.pivot_table(index=["dataset", "original_id", "opaque_id", "group"], columns="run",
                                values=["correct", "confidence", "accepted"], aggfunc="first")
per_sample.columns = [f"{v}_{r}" for v, r in per_sample.columns]
per_sample = per_sample.reset_index()
ref = scored[scored["run"] == "r0"].set_index("original_id")
new = scored[scored["run"] == "opaque"].set_index("original_id").loc[ref.index]
per_sample = per_sample.merge(pd.DataFrame({
    "original_id": ref.index,
    "content_same_as_reported": (ref["content"] == new["content"]).values,
    "update_same_as_reported": [bool(np.max(np.abs(x - y)) <= 1e-12) for x, y in zip(ref["update"], new["update"])]}),
    on="original_id")
per_sample.to_csv(RESULTS / "opaque_id_rerun_per_sample_v1.csv", index=False)
with open(RESULTS / "opaque_id_rerun_summary_v1.json", "w", encoding="utf-8") as f:
    json.dump({"model": str(LLM_MODEL_DEV), "reasoning_effort": "low", "prompt_sha256": PROMPT_SHA256,
               "opaque_id_seed": OPAQUE_SEED, "calls": len(opq),
               "first_call_utc": opq["called_at_utc"].min(), "last_call_utc": opq["called_at_utc"].max(),
               "cost_usd_at_notebook_prices": cost,
               "input_token_change_vs_reported": {"min": int(token_change.min()), "median": float(token_change.median()),
                                                  "max": int(token_change.max())},
               "per_run": summary_rows, "paired": pairs, "paired_negotiation_messages": stream_pairs},
              f, indent=2, default=str)
print("\nSaved opaque_id_rerun_records_v1.jsonl, opaque_id_rerun_per_sample_v1.csv, opaque_id_rerun_summary_v1.json")
