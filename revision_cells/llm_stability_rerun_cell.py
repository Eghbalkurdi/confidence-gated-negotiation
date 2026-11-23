# ============================================================
# LLM EXTRACTION STABILITY TEST (Reviewer 3)
#
# Re-runs the SAME 200 frozen samples N_RERUNS more times with the
# SAME prompt, model, reasoning effort and schema as the frozen cache,
# then compares extraction quality and gate decisions across runs.
#
# Paste as a new cell at the END of
# Confidence_Gated_Negotiation_Implementation.ipynb, after running the
# notebook through cell 132 (final language + gate evaluation).
#
# Also measures latency and cost of every call and the local gate + update
# time (Reviewer 2; Reviewer 3, comment 6).
#
# Writes ONLY new files:
#   results/llm_stability_rerun_r{1..N}.jsonl   (resumable)
#   results/llm_stability_summary_v1.csv
#   results/llm_stability_per_sample_v1.csv
#   results/llm_latency_calls_v1.csv
#   results/llm_latency_summary_v1.json
# Never modifies final_gpt_extraction_cache_v1.jsonl.
# ============================================================

import json
import hashlib
import time
from collections import Counter
from datetime import datetime, timezone

import numpy as np
import pandas as pd

N_RERUNS = 3
FROZEN_PROMPT_SHA256 = (
    "d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7"
)

# ------------------------------------------------------------
# 0. Preconditions
# ------------------------------------------------------------
_needed = [
    "client", "LLM_MODEL_DEV", "EXTRACTION_PROMPT",
    "APIExtractionOutputV2", "LLMExtractionOutput",
    "final_sample_lookup", "final_language_gold_index_df",
    "semantic_signature", "compute_language_gate", "profiles",
    "gold_gate_validation_df", "cache_record_lookup", "PROJECT",
    "apply_gated_language_update_v4", "ISSUES", "LANG_ETA",
]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook through cell 132 first. Missing: {_missing}"

assert hashlib.sha256(
    EXTRACTION_PROMPT.encode("utf-8")
).hexdigest() == FROZEN_PROMPT_SHA256, "Prompt differs from the frozen cache prompt."

assert len(cache_record_lookup) == 200

# build_api_input() is called by the frozen-cache batch cells but its
# definition is not in the saved notebook. Rebuilt from the documented
# payload of the first API call (api_input_001). Section 3 checks
# input_tokens against the frozen cache to confirm the payload is identical.
if "build_api_input" not in globals():
    def build_api_input(sample):
        return {
            "sample_id": sample.sample_id,
            "current_offer": sample.current_offer,
            "prior_context": sample.prior_context,
            "provider_message": sample.message,
        }
    print("ℹ build_api_input() reconstructed from api_input_001.")

SAMPLE_IDS = final_language_gold_index_df["sample_id"].tolist()
CATEGORY = final_language_gold_index_df.set_index("sample_id")["category"].to_dict()
EXPECTED_UPDATE = {
    sid: bool(row["expected_update"])
    for sid, row in gold_gate_validation_df.set_index("sample_id").iterrows()
}

print("Model:", LLM_MODEL_DEV, "| reasoning effort: low | reruns:", N_RERUNS)


# ------------------------------------------------------------
# 1. Re-run extraction (identical call to the frozen cache run)
# ------------------------------------------------------------
def rerun_path(r):
    return PROJECT / "results" / f"llm_stability_rerun_r{r}.jsonl"


def load_jsonl(path):
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {rec["sample_id"]: rec for rec in map(json.loads, f) if rec}


def run_extraction(r):
    path = rerun_path(r)
    done = load_jsonl(path)
    todo = [sid for sid in SAMPLE_IDS if sid not in done]
    print(f"\n=== RERUN {r}: {len(done)} cached, {len(todo)} to call ===")

    failures = []
    for i, sid in enumerate(todo, start=1):
        sample = final_sample_lookup[sid]
        called_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        started = time.perf_counter()
        try:
            response = client.responses.parse(
                model=LLM_MODEL_DEV,
                reasoning={"effort": "low"},
                input=[
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": json.dumps(
                        build_api_input(sample), ensure_ascii=False)},
                ],
                text_format=APIExtractionOutputV2,
            )
            latency_s = time.perf_counter() - started   # wall clock, network included
            parsed = response.output_parsed
            if parsed is None:
                raise RuntimeError("No parsed output returned.")
            internal = LLMExtractionOutput.model_validate(parsed.model_dump())
            if internal.sample_id != sid:
                raise RuntimeError("Returned sample_id mismatch.")
        except Exception as e:
            # shortcut: no auto-retry; re-run this cell to fill gaps (it resumes)
            failures.append((sid, f"{type(e).__name__}: {e}"))
            print(f"  ✗ {sid}: {type(e).__name__}")
            continue

        usage = response.usage
        record = {
            "sample_id": sid,
            "rerun": r,
            "prompt_sha256": FROZEN_PROMPT_SHA256,
            "requested_model": str(LLM_MODEL_DEV),
            "returned_model": str(getattr(response, "model", LLM_MODEL_DEV)),
            "response_id": getattr(response, "id", None),
            "extraction": internal.model_dump(),
            "usage": {
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "total_tokens": getattr(usage, "total_tokens", None),
                "reasoning_tokens": getattr(getattr(usage, "output_tokens_details", None),
                                            "reasoning_tokens", None),
            },
            "latency_s": round(latency_s, 4),
            "called_at_utc": called_at,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
        done[sid] = record
        if i % 20 == 0:
            print(f"  {i}/{len(todo)} done")

    print(f"Rerun {r}: {len(done)}/200 complete, {len(failures)} failed this pass.")
    return done


reruns = {0: cache_record_lookup}
for r in range(1, N_RERUNS + 1):
    reruns[r] = run_extraction(r)

incomplete = {r: 200 - len(recs) for r, recs in reruns.items() if len(recs) < 200}
assert not incomplete, f"Incomplete reruns {incomplete}: run this cell again to resume."


# ------------------------------------------------------------
# 2. Per-sample evaluation (same logic as cell 132)
# ------------------------------------------------------------
def evaluate_record(sid, record):
    sample = final_sample_lookup[sid]
    pred = LLMExtractionOutput.model_validate(record["extraction"]).model_dump()

    gold = Counter(semantic_signature(it) for it in sample.gold_evidence)
    pred_sig = Counter(semantic_signature(it) for it in pred["evidence"])
    matched = sum(min(gold[k], pred_sig[k]) for k in gold)

    gate = compute_language_gate(
        sample=sample,
        raw_llm_payload=record["extraction"],
        authoritative_profile=profiles.iloc[int(sample.provider_id)].copy(),
    )
    update = bool(gate["apply_language_update"])
    return {
        "sample_id": sid,
        "category": CATEGORY[sid],
        "gold_n": sum(gold.values()),
        "pred_n": sum(pred_sig.values()),
        "matched_n": matched,
        "exact_match": gold == pred_sig,
        "signature": tuple(sorted(map(repr, pred_sig.elements()))),
        # same, without the hard/soft status of constraints (last field of their signature)
        "core_signature": tuple(sorted(repr(s[:-1] if s[0] == "constraint" else s)
                                       for s in pred_sig.elements())),
        "confidence": pred.get("extraction_confidence"),
        "apply_update": update,
        "gate_correct": update == EXPECTED_UPDATE[sid],
    }


rows = []
for r, recs in reruns.items():
    for sid in SAMPLE_IDS:
        rows.append({"run": r, **evaluate_record(sid, recs[sid])})
per_run_df = pd.DataFrame(rows)


# ------------------------------------------------------------
# 3. Run-level summary (run 0 = frozen cache used in the paper)
# ------------------------------------------------------------
def summarize(g):
    p = g["matched_n"].sum() / max(g["pred_n"].sum(), 1)
    rc = g["matched_n"].sum() / max(g["gold_n"].sum(), 1)
    corr = g[g["category"] == "corrupted"]
    clean = g[g["category"] == "clean"]
    return pd.Series({
        "micro_precision": p,
        "micro_recall": rc,
        "micro_f1": 2 * p * rc / (p + rc) if p + rc else 0.0,
        "exact_semantic_match_rate": g["exact_match"].mean(),
        "mean_confidence": g["confidence"].astype(float).mean(),
        "gate_decision_accuracy": g["gate_correct"].mean(),
        "invalid_language_update_rate": corr["apply_update"].mean(),
        "clean_accept_rate": clean["apply_update"].mean(),
    })


summary_df = per_run_df.groupby("run").apply(summarize)
summary_df.loc["mean (all runs)"] = summary_df.mean()
summary_df.loc["sd (all runs)"] = summary_df.iloc[:-1].std(ddof=1)


# ------------------------------------------------------------
# 4. Cross-run stability per sample
# ------------------------------------------------------------
stab = per_run_df.groupby("sample_id").agg(
    category=("category", "first"),
    n_distinct_extractions=("signature", "nunique"),
    n_distinct_core_contents=("core_signature", "nunique"),
    agreement=("signature", lambda s: s.value_counts().iloc[0] / len(s)),   # share of runs with the modal output
    n_distinct_gate_decisions=("apply_update", "nunique"),
    gate_correct_all_runs=("gate_correct", "all"),
).reset_index()

# Same prompt + same payload => same input token count as the frozen run.
token_match = {
    r: sum(
        recs[sid]["usage"]["input_tokens"]
        == cache_record_lookup[sid]["usage"]["input_tokens"]
        for sid in SAMPLE_IDS
    ) / len(SAMPLE_IDS)
    for r, recs in reruns.items() if r > 0
}
print("\n=== INPUT EQUIVALENCE CHECK (input_tokens == frozen cache) ===")
for r, share in token_match.items():
    print(f"Rerun {r}: {share:.1%} of samples")
if min(token_match.values()) < 1.0:
    print("⚠ Some inputs differ from the frozen run: check build_api_input() "
          "before reporting these results.")

n_runs = N_RERUNS + 1
extraction_stable = (stab["n_distinct_extractions"] == 1).mean()
gate_stable = (stab["n_distinct_gate_decisions"] == 1).mean()
gate_flips = stab[stab["n_distinct_gate_decisions"] > 1]

print("\n=== RUN-LEVEL SUMMARY (run 0 = frozen cache) ===")
print(summary_df.round(4).to_string())

print(f"\n=== CROSS-RUN STABILITY ({n_runs} runs x 200 samples) ===")
print(f"Identical semantic extraction in all runs: {extraction_stable:.1%}")
print(f"Identical gate decision in all runs:       {gate_stable:.1%}")
print(f"Gate correct in every run:                 {stab['gate_correct_all_runs'].mean():.1%}")
print("Gate-decision flips by category:")
print(gate_flips["category"].value_counts().to_string() if len(gate_flips) else "  none")

# Agreement across runs as an alternative confidence signal (exploratory; not used by the gate).
SLOT = final_language_gold_index_df.set_index("sample_id")["slot"].to_dict()
run0 = per_run_df[per_run_df["run"] == 0].set_index("sample_id")
signals = stab.set_index("sample_id")[["agreement"]].join(run0[["exact_match", "confidence"]])
signals["confidence"] = signals["confidence"].astype(float)
correct0 = signals["exact_match"].astype(bool)


def auroc(positive_scores, negative_scores):
    pos, neg = np.asarray(positive_scores, float)[:, None], np.asarray(negative_scores, float)[None, :]
    return float(((pos > neg).sum() + 0.5 * (pos == neg).sum()) / (pos.size * neg.size))


status_only = stab[(stab["n_distinct_extractions"] > 1) & (stab["n_distinct_core_contents"] == 1)]
print(f"\n=== AGREEMENT ACROSS RUNS AS A CONFIDENCE SIGNAL (exploratory) ===")
print(f"Core content (type, issue, relation, value) identical in all runs: "
      f"{(stab['n_distinct_core_contents'] == 1).mean():.1%}")
print(f"Messages whose only disagreement is the hard/soft constraint label: {len(status_only)}; by slot: "
      f"{status_only['sample_id'].map(SLOT).value_counts().to_dict()}")
if 0 < (~correct0).sum() < len(correct0):
    print("Predicting whether the reported (run 0) extraction matches the gold record:")
    for name in ["confidence", "agreement"]:
        s = signals[name]
        print(f"  {name:10s}: mean when correct {s[correct0].mean():.3f}, when wrong {s[~correct0].mean():.3f}, "
              f"AUROC {auroc(s[correct0], s[~correct0]):.3f}")

summary_df.to_csv(PROJECT / "results" / "llm_stability_summary_v1.csv")
stab.merge(
    per_run_df.pivot(index="sample_id", columns="run", values="apply_update")
    .add_prefix("apply_update_run"),
    on="sample_id",
).to_csv(PROJECT / "results" / "llm_stability_per_sample_v1.csv", index=False)

# ------------------------------------------------------------
# 5. Latency, cost, and local compute (Reviewer 2; Reviewer 3, comment 6)
# ------------------------------------------------------------
calls = pd.DataFrame([
    {"run": r, "sample_id": sid, "slot": SLOT[sid],
     "latency_s": rec.get("latency_s"), "called_at_utc": rec.get("called_at_utc"),
     "input_tokens": rec["usage"].get("input_tokens"),
     "output_tokens": rec["usage"].get("output_tokens"),
     "reasoning_tokens": rec["usage"].get("reasoning_tokens")}
    for r, recs in reruns.items() if r > 0 for sid, rec in recs.items()])
timed = calls["latency_s"].dropna().astype(float)
assert len(timed) > 0, "No timed calls: rerun records were created before timing was added."

frozen_usage = pd.DataFrame([rec["usage"] for rec in cache_record_lookup.values()])
has_prices = "INPUT_USD_PER_M" in globals() and "OUTPUT_USD_PER_M" in globals()


def cost_usd(input_tokens, output_tokens):
    # Prices are the notebook's own constants; check them against current OpenAI pricing.
    return (input_tokens * INPUT_USD_PER_M + output_tokens * OUTPUT_USD_PER_M) / 1e6


if has_prices:
    calls["cost_usd"] = cost_usd(calls["input_tokens"], calls["output_tokens"])


def local_step_seconds(sid, record, repeats=20):
    """Median time of the gate plus the language update for one message (no API)."""
    sample = final_sample_lookup[sid]
    profile = profiles.iloc[int(sample.provider_id)].copy()
    parsed = LLMExtractionOutput.model_validate(record["extraction"])
    weights = {issue: 1.0 / len(ISSUES) for issue in ISSUES}
    evals = {issue: {v: 0.5 for v in ISSUES[issue]} for issue in ISSUES}
    durations = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        gate_result = compute_language_gate(sample=sample, raw_llm_payload=record["extraction"],
                                            authoritative_profile=profile)
        apply_gated_language_update_v4(weights=weights, value_evals=evals, extraction=parsed,
                                       gate_result=gate_result, eta_lang=LANG_ETA)
        durations.append(time.perf_counter() - t0)
    return float(np.median(durations))


local_s = pd.Series({sid: local_step_seconds(sid, rec) for sid, rec in cache_record_lookup.items()})
MESSAGES_PER_NEGOTIATION = 3      # final_language_corpus_protocol_v1: 3 per clean/corrupted stream

latency_summary = {
    "model": str(LLM_MODEL_DEV), "reasoning_effort": "low",
    "calls_timed": int(len(timed)),
    "first_call_utc": calls["called_at_utc"].dropna().min(),
    "last_call_utc": calls["called_at_utc"].dropna().max(),
    "latency_s_mean": float(timed.mean()), "latency_s_median": float(timed.median()),
    "latency_s_p90": float(timed.quantile(0.90)), "latency_s_p95": float(timed.quantile(0.95)),
    "latency_s_max": float(timed.max()),
    "latency_s_median_by_slot": calls.groupby("slot")["latency_s"].median().round(3).to_dict(),
    "input_tokens_mean": float(calls["input_tokens"].mean()),
    "output_tokens_mean": float(calls["output_tokens"].mean()),
    "reasoning_tokens_mean": (float(calls["reasoning_tokens"].mean())
                              if calls["reasoning_tokens"].notna().any() else None),
    "llm_calls_per_message": 1,
    "llm_calls_per_negotiation_max": MESSAGES_PER_NEGOTIATION,
    "added_latency_per_negotiation_s_at_p95": MESSAGES_PER_NEGOTIATION * float(timed.quantile(0.95)),
    "local_gate_and_update_ms_median": 1000 * float(local_s.median()),
    "local_gate_and_update_ms_max": 1000 * float(local_s.max()),
    "frozen_run_input_tokens_mean": float(frozen_usage["input_tokens"].mean()),
    "frozen_run_output_tokens_mean": float(frozen_usage["output_tokens"].mean()),
}
if has_prices:
    frozen_cost = cost_usd(frozen_usage["input_tokens"], frozen_usage["output_tokens"])
    latency_summary.update({
        "prices_usd_per_million_tokens": {"input": INPUT_USD_PER_M, "output": OUTPUT_USD_PER_M},
        "cost_usd_per_call_mean": float(calls["cost_usd"].mean()),
        "cost_usd_per_negotiation_max": MESSAGES_PER_NEGOTIATION * float(calls["cost_usd"].mean()),
        "frozen_run_cost_usd_total": float(frozen_cost.sum()),
    })

print("\n=== LATENCY, COST, AND LOCAL COMPUTE ===")
print(f"Calls timed: {len(timed)} ({latency_summary['first_call_utc']} to "
      f"{latency_summary['last_call_utc']} UTC)")
print(f"Latency per call (s): median {timed.median():.2f}, p90 {timed.quantile(0.90):.2f}, "
      f"p95 {timed.quantile(0.95):.2f}, max {timed.max():.2f}")
print(f"Tokens per call: input {calls['input_tokens'].mean():.0f}, output "
      f"{calls['output_tokens'].mean():.0f}"
      + (f" (reasoning {calls['reasoning_tokens'].mean():.0f})"
         if calls["reasoning_tokens"].notna().any() else ""))
if has_prices:
    print(f"Cost per call: ${calls['cost_usd'].mean():.4f}; per negotiation (<= "
          f"{MESSAGES_PER_NEGOTIATION} messages): ${latency_summary['cost_usd_per_negotiation_max']:.4f}")
else:
    print("Cost not computed: INPUT_USD_PER_M / OUTPUT_USD_PER_M not defined.")
print(f"Added LLM latency per negotiation at p95: "
      f"{latency_summary['added_latency_per_negotiation_s_at_p95']:.1f} s")
print(f"Local gate + update per message: median {1000 * local_s.median():.3f} ms, "
      f"max {1000 * local_s.max():.3f} ms")

calls.to_csv(PROJECT / "results" / "llm_latency_calls_v1.csv", index=False)
with open(PROJECT / "results" / "llm_latency_summary_v1.json", "w", encoding="utf-8") as f:
    json.dump(latency_summary, f, indent=2, default=str)

print("\n✓ Saved llm_stability_summary_v1.csv, llm_stability_per_sample_v1.csv, "
      "llm_latency_calls_v1.csv, llm_latency_summary_v1.json")
print("✓ Frozen cache final_gpt_extraction_cache_v1.jsonl was not modified.")
