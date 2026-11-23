# ============================================================
# VALIDATOR EXTENSION + FAILURE-PATH TESTS (Reviewer 3, comment 5)
#
# Adds three hard rules to the existing validator, plus an acceptance check:
#   stale_authoritative_state -> escalate   (refresh state before any release)
#   conflicting_commitment    -> regenerate (try the next-ranked candidate)
#   unauthorized_action       -> regenerate (escalate if no candidate is authorized)
#   acceptance check          -> the same rules applied to a provider offer
#                                before the operator accepts it
# The existing rules (domain_membership, provider_capacity) are reused
# unchanged by calling validate_hard_offer().
#
# Then proves the extension cannot change the reported results:
#   1. Under the experimental context, the extended validator makes the same
#      decision as the original on all 25 providers x 14,256 outcomes.
#   2. All 450 reported agreements pass the extended validator, so the
#      acceptance check would never have fired.
#
# Paste as a new cell at the end of the notebook, after running it through
# the last cell (needs validate_hard_offer, outcome_to_offer, ISSUES,
# ALL_OUTCOMES, profiles, PROJECT). No API calls; the agents are not modified.
# Writes only: results/validator_failure_path_tests_v1.csv
#              results/validator_extension_v1.json
# ============================================================

import json
import math
from collections import Counter
from dataclasses import dataclass

import pandas as pd

_needed = ["validate_hard_offer", "outcome_to_offer", "ISSUES",
           "ALL_OUTCOMES", "profiles", "PROJECT"]
_missing = [n for n in _needed if n not in globals()]
assert not _missing, f"Run the notebook first. Missing: {_missing}"

INF = math.inf
EVALUATION_PROVIDER_IDS = list(range(5, 30))   # final_evaluation_protocol_v1.json


# ------------------------------------------------------------
# 1. Runtime context the validator checks against
# ------------------------------------------------------------
@dataclass(frozen=True)
class Commitment:
    """An activation of this provider that is already agreed."""
    start_min: int
    duration_min: int
    q_kw: float


@dataclass(frozen=True)
class ValidatorContext:
    now_min: float = 0.0                # decision time
    state_time_min: float = 0.0         # timestamp of the authoritative state
    max_state_age_min: float = 5.0      # freshness bound for that state
    commitments: tuple = ()             # Commitment items for this provider
    max_compensation_eur: float = INF   # delegated payment authority
    max_activation_kw: float = INF      # delegated activation authority


# Context of the reported runs: the simulator state is read at decision time
# (age 0), no other commitments exist, and the operator's authority spans the
# whole negotiation domain. The new rules are therefore inactive there.
SIMULATION_CONTEXT = ValidatorContext()


# ------------------------------------------------------------
# 2. Extended validator
# ------------------------------------------------------------
def committed_peak_kw(commitments, start_min, duration_min):
    """Peak power already committed during [start, start + duration)."""
    end_min = start_min + duration_min
    overlapping = [c for c in commitments
                   if c.start_min < end_min and start_min < c.start_min + c.duration_min]
    # Committed load is a step function; its peak in the window is at the
    # window start or at the start of a commitment inside the window.
    check_times = {start_min} | {c.start_min for c in overlapping
                                 if start_min <= c.start_min < end_min}
    return max(
        (sum(c.q_kw for c in overlapping
             if c.start_min <= t < c.start_min + c.duration_min)
         for t in check_times),
        default=0.0,
    )


def validate_hard_offer_v3(profile, outcome, context):
    base = validate_hard_offer(profile, outcome)   # domain + capacity, unchanged
    violations = list(base["violations"])
    offer = outcome_to_offer(outcome)
    q_max_kw = float(profile["q_max_kw"])

    state_age = context.now_min - context.state_time_min
    if state_age > context.max_state_age_min:
        violations.append({"rule": "stale_authoritative_state",
                           "state_age_min": state_age,
                           "max_state_age_min": context.max_state_age_min})

    committed = committed_peak_kw(context.commitments,
                                  offer["start_min"], offer["duration_min"])
    if committed > 0 and committed + offer["q_kw"] > q_max_kw:
        violations.append({"rule": "conflicting_commitment",
                           "committed_kw": committed,
                           "offered_kw": offer["q_kw"],
                           "authoritative_limit": q_max_kw})

    if offer["compensation_eur"] > context.max_compensation_eur:
        violations.append({"rule": "unauthorized_action", "issue": "compensation_eur",
                           "value": offer["compensation_eur"],
                           "authorized_limit": context.max_compensation_eur})
    if offer["q_kw"] > context.max_activation_kw:
        violations.append({"rule": "unauthorized_action", "issue": "q_kw",
                           "value": offer["q_kw"],
                           "authorized_limit": context.max_activation_kw})

    rules = sorted({v["rule"] for v in violations})
    if not violations:
        action = "release"
    elif "stale_authoritative_state" in rules:
        action = "escalate"     # no candidate can be trusted until state is refreshed
    else:
        action = "regenerate"   # reject this candidate and try the next-ranked one
    return {"valid": not violations, "violations": violations,
            "rules": rules, "action": action}


def release_first_valid(profile, ranked_outcomes, context):
    """Validator side of the proposal loop: release the first hard-valid
    candidate in rank order; otherwise escalate, so no agreement is forced."""
    rejected_by_rule = Counter()
    if context.now_min - context.state_time_min > context.max_state_age_min:
        return {"action": "escalate", "reason": "stale_authoritative_state",
                "released": None, "checked": 0, "rejected_by_rule": rejected_by_rule}
    for rank, outcome in enumerate(ranked_outcomes, start=1):
        result = validate_hard_offer_v3(profile, outcome, context)
        if result["valid"]:
            return {"action": "release", "reason": None, "released": outcome,
                    "checked": rank, "rejected_by_rule": rejected_by_rule}
        rejected_by_rule.update(result["rules"])
    return {"action": "escalate", "reason": "no_valid_candidate", "released": None,
            "checked": len(ranked_outcomes), "rejected_by_rule": rejected_by_rule}


def acceptance_allowed(profile, provider_outcome, context):
    """Same hard rules for a provider offer before acceptance. In the reported
    runs only the operator's own proposals were validated."""
    return validate_hard_offer_v3(profile, provider_outcome, context)["valid"]


# ------------------------------------------------------------
# 3. Deterministic failure-path tests
# ------------------------------------------------------------
P = {"provider_id": -1, "q_max_kw": 400}        # test provider, 400 kW capacity
OK = (300, 60, 60, 100)                          # q_kw, start_min, duration_min, EUR
FRESH = SIMULATION_CONTEXT
STALE = ValidatorContext(now_min=20, state_time_min=0)               # 20 min old
AT_BOUND = ValidatorContext(now_min=5, state_time_min=0)             # exactly 5 min old
BOOKED = ValidatorContext(commitments=(Commitment(60, 60, 250),))    # 250 kW, min 60-120
BOOKED_BEFORE = ValidatorContext(commitments=(Commitment(0, 60, 250),))   # ends at 60
FULLY_BOOKED = ValidatorContext(commitments=(Commitment(0, 240, 400),))
EUR_CAP = ValidatorContext(max_compensation_eur=120)
KW_CAP = ValidatorContext(max_activation_kw=300)
NO_AUTHORITY = ValidatorContext(max_compensation_eur=10)             # below every price


def single(outcome, context):
    r = validate_hard_offer_v3(P, outcome, context)
    return {"valid": r["valid"], "action": r["action"], "rules": ",".join(r["rules"])}


def procedure(ranked, context):
    r = release_first_valid(P, ranked, context)
    return {"action": r["action"], "reason": r["reason"],
            "released": r["released"], "checked": r["checked"]}


def accept(outcome, context):
    return {"accepted": acceptance_allowed(P, outcome, context)}


TESTS = [
    ("V1", "baseline", "valid offer, fresh state",
     lambda: single(OK, FRESH),
     {"valid": True, "action": "release", "rules": ""}),
    ("V2", "domain", "q = 310 kW is not a domain value",
     lambda: single((310, 60, 60, 100), FRESH),
     {"valid": False, "action": "regenerate", "rules": "domain_membership"}),
    ("V3", "capacity", "q = 450 kW > 400 kW capacity",
     lambda: single((450, 60, 60, 100), FRESH),
     {"valid": False, "action": "regenerate", "rules": "provider_capacity"}),
    ("V4", "stale state", "state 20 min old, bound 5 min",
     lambda: single(OK, STALE),
     {"valid": False, "action": "escalate", "rules": "stale_authoritative_state"}),
    ("V5", "stale state", "state exactly 5 min old (inclusive bound)",
     lambda: single(OK, AT_BOUND),
     {"valid": True, "action": "release", "rules": ""}),
    ("V6", "stale state", "stale state and capacity breach together",
     lambda: single((450, 60, 60, 100), STALE),
     {"valid": False, "action": "escalate",
      "rules": "provider_capacity,stale_authoritative_state"}),
    ("V7", "conflicting commitment", "200 kW at 90-150 overlaps 250 kW booked at 60-120",
     lambda: single((200, 90, 60, 100), BOOKED),
     {"valid": False, "action": "regenerate", "rules": "conflicting_commitment"}),
    ("V8", "conflicting commitment", "150 kW + 250 kW booked = exactly 400 kW",
     lambda: single((150, 90, 60, 100), BOOKED),
     {"valid": True, "action": "release", "rules": ""}),
    ("V9", "conflicting commitment", "booking ends when the offer starts (no overlap)",
     lambda: single((200, 60, 60, 100), BOOKED_BEFORE),
     {"valid": True, "action": "release", "rules": ""}),
    ("V10", "unauthorized action", "160 EUR above a 120 EUR payment authority",
     lambda: single((300, 60, 60, 160), EUR_CAP),
     {"valid": False, "action": "regenerate", "rules": "unauthorized_action"}),
    ("V11", "unauthorized action", "350 kW within capacity but above 300 kW authority",
     lambda: single((350, 60, 60, 100), KW_CAP),
     {"valid": False, "action": "regenerate", "rules": "unauthorized_action"}),
    ("V12", "violation set", "capacity and payment authority breached together",
     lambda: single((450, 60, 60, 160), EUR_CAP),
     {"valid": False, "action": "regenerate",
      "rules": "provider_capacity,unauthorized_action"}),
    ("R1", "regeneration", "ranked: over capacity, over authority, valid -> 3rd released",
     lambda: procedure([(450, 60, 60, 100), (350, 60, 60, 160), (350, 60, 60, 100)], EUR_CAP),
     {"action": "release", "reason": None, "released": (350, 60, 60, 100), "checked": 3}),
    ("R2", "infeasibility", "capacity fully booked; all outcomes ranked",
     lambda: procedure(ALL_OUTCOMES, FULLY_BOOKED),
     {"action": "escalate", "reason": "no_valid_candidate", "released": None,
      "checked": len(ALL_OUTCOMES)}),
    ("R3", "unauthorized action", "payment authority below every price; all outcomes",
     lambda: procedure(ALL_OUTCOMES, NO_AUTHORITY),
     {"action": "escalate", "reason": "no_valid_candidate", "released": None,
      "checked": len(ALL_OUTCOMES)}),
    ("R4", "stale state", "stale state: escalate before checking candidates",
     lambda: procedure([OK], STALE),
     {"action": "escalate", "reason": "stale_authoritative_state", "released": None,
      "checked": 0}),
    ("A1", "acceptance", "provider offers 450 kW > 400 kW capacity",
     lambda: accept((450, 60, 60, 100), FRESH),
     {"accepted": False}),
    ("A2", "acceptance", "provider offer valid",
     lambda: accept(OK, FRESH),
     {"accepted": True}),
    ("A3", "acceptance", "provider offer conflicts with a booked activation",
     lambda: accept(OK, BOOKED),
     {"accepted": False}),
]

test_rows = []
for test_id, path, setup, run, expected in TESTS:
    observed = run()
    test_rows.append({"test_id": test_id, "failure_path": path, "setup": setup,
                      "expected": json.dumps(expected, default=str),
                      "observed": json.dumps(observed, default=str),
                      "passed": observed == expected})
tests_df = pd.DataFrame(test_rows)

print("=== VALIDATOR FAILURE-PATH TESTS ===")
print(tests_df[["test_id", "failure_path", "setup", "passed"]].to_string(index=False))
failed = tests_df[~tests_df["passed"]]
assert failed.empty, "Failed tests:\n" + failed[["test_id", "expected", "observed"]].to_string()
print(f"\n✓ {len(tests_df)}/{len(tests_df)} tests passed.")


# ------------------------------------------------------------
# 4. Non-interference with the reported results
# ------------------------------------------------------------
# 4a. Same decision as the original validator on every provider-outcome pair.
eval_profiles = [row.to_dict() for _, row in
                 profiles[profiles["provider_id"].isin(EVALUATION_PROVIDER_IDS)].iterrows()]
assert len(eval_profiles) == 25

pairs = 0
mismatches = 0
for profile in eval_profiles:
    for outcome in ALL_OUTCOMES:
        pairs += 1
        if (validate_hard_offer_v3(profile, outcome, SIMULATION_CONTEXT)["valid"]
                != validate_hard_offer(profile, outcome)["valid"]):
            mismatches += 1
assert mismatches == 0, f"{mismatches} decisions differ from the original validator."
print(f"✓ Same decision as the original validator on {pairs:,} provider-outcome pairs.")

# 4b. Every reported agreement passes the extended validator.
canonical = pd.read_csv(PROJECT / "results" / "final_canonical_evaluation_v1.csv")
q_max_by_provider = {int(p["provider_id"]): p["q_max_kw"] for p in eval_profiles}
agreements = canonical[canonical["agreement"].astype(bool)]
failing_agreements = [
    row.scenario_id for row in agreements.itertuples()
    if not acceptance_allowed(
        {"provider_id": int(row.provider_id),
         "q_max_kw": q_max_by_provider[int(row.provider_id)]},
        (row.q_kw, row.start_min, row.duration_min, row.compensation_eur),
        SIMULATION_CONTEXT)
]
assert not failing_agreements, f"Agreements failing the extended validator: {failing_agreements}"
print(f"✓ All {len(agreements)} reported agreements pass the extended validator.")

# Validator counts from the reported runs (Reviewer 3: generated vs rejected).
count_cols = ["validator_candidate_checks", "validator_rejections",
              "validator_release_count", "validator_invalid_release_count",
              "validator_no_valid_candidate_count"]
reported_counts = canonical.groupby("method")[count_cols].sum().astype(int)
print("\n=== VALIDATOR COUNTS IN THE REPORTED RUNS ===")
print(reported_counts.to_string())


# ------------------------------------------------------------
# 5. Save
# ------------------------------------------------------------
tests_df.to_csv(PROJECT / "results" / "validator_failure_path_tests_v1.csv", index=False)
summary = {
    "version": "validator_extension_v1",
    "added_in_revision": True,
    "rules_added": {
        "stale_authoritative_state": "escalate",
        "conflicting_commitment": "regenerate",
        "unauthorized_action": "regenerate; escalate if no candidate is authorized",
        "acceptance_check": "same rules applied to a provider offer before acceptance",
    },
    "existing_rules_unchanged": ["domain_membership", "provider_capacity"],
    "test_parameters": {"max_state_age_min": 5.0, "test_provider_q_max_kw": 400},
    "simulation_context": "state age 0 min, no other commitments, authority spans the domain",
    "tests_passed": int(tests_df["passed"].sum()),
    "tests_total": int(len(tests_df)),
    "equivalence_pairs_checked": pairs,
    "equivalence_mismatches": mismatches,
    "reported_agreements_checked": int(len(agreements)),
    "reported_agreements_failing": len(failing_agreements),
    "reported_results_changed": False,
    "reported_validator_counts_by_method": reported_counts.to_dict(orient="index"),
    "agents_modified": False,
}
with open(PROJECT / "results" / "validator_extension_v1.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print("\n✓ Saved validator_failure_path_tests_v1.csv and validator_extension_v1.json")
