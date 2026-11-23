"""Build Table I (main text) and Supplementary Tables S6-S10 from the CSVs written by
gate_component_tables_cell.py, plausible_error_llm_cell.py, hard_message_confidence_cell.py
and span_grounding_cell.py.

Usage: python make_gate_tables.py <results_dir> <output.tex>
"""
import re
import sys
from pathlib import Path

import pandas as pd

SLOT_LABEL = {"clean_direction": "Clean: direction", "clean_pairwise": "Clean: pairwise",
              "clean_importance": "Clean: importance", "incomplete": "Incomplete",
              "ambiguous": "Ambiguous", "bid_conflict": "Bid conflict",
              "history_conflict": "History conflict", "incorrect_numeric": "Incorrect number"}


def conf_range(lo, hi):
    return f"{lo:.2f}" if abs(lo - hi) < 1e-9 else f"{lo:.2f}--{hi:.2f}"


def rejected_by(r):
    parts = []
    if r["abstained_no_evidence"]:
        parts.append(f"abstained ({int(r['abstained_no_evidence'])})")
    for factor, col in [("v_t", "blocked_by_v"), ("k_t", "blocked_by_k"), ("a_t", "blocked_by_a")]:
        if r[col]:
            parts.append(f"${factor}=0$ ({int(r[col])})")
    return ", ".join(parts) if parts else "--"


def table_iv(gate, calib):
    rows = []
    for slot, r in gate.iterrows():
        c = calib.loc[slot]
        rows.append(f"{SLOT_LABEL[slot]} & {int(r['n'])} ({int(r['distinct_messages'])}) & "
                    f"{c['exact_semantic_match']:.2f} & {conf_range(r['confidence_min'], r['confidence_max'])} & "
                    f"{int(r['useful_by_gold'])} & {int(r['accepted'])} & {rejected_by(r)} \\\\")
    total_exact = (calib["exact_semantic_match"] * calib["n"]).sum() / calib["n"].sum()
    total = (f"All & {int(gate['n'].sum())} ({int(gate['distinct_messages'].sum())}) & {total_exact:.3f} & "
             f"{conf_range(gate['confidence_min'].min(), gate['confidence_max'].max())} & "
             f"{int(gate['useful_by_gold'].sum())} & {int(gate['accepted'].sum())} & "
             f"{int(gate['false_rejections'].sum())} false rej., {int(gate['false_acceptances'].sum())} false acc. \\\\")
    return "\n".join([
        r"\begin{table*}[!t]", r"\centering",
        r"\caption{Extraction, confidence, and gate decisions by message slot on the 200-message evaluation.}",
        r"\label{tab:gate-by-slot}", r"\footnotesize",
        r"\begin{tabular}{@{}lrrcrrl@{}}", r"\toprule",
        r"Slot & Messages (texts) & Exact match & Confidence & Useful & Accepted & Not accepted because \\",
        r"\midrule", *rows, r"\midrule", total, r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"{\footnotesize Texts: distinct message texts. Exact match: evidence type, issue(s), relation, "
        r"value, unit (when a value is present), and constraint status equal the gold record. "
        r"Confidence: range of the extractor's self-reported confidence. Useful: messages that should "
        r"update the opponent model according to the gold labels. Accepted: messages that updated it.}",
        r"\end{table*}"])


def math_factors(name):
    """'Without confidence (v*k*a)' -> 'Without confidence ($v_t k_t a_t$)'."""
    return re.sub(r"[cvka](?:\*[cvka])+",
                  lambda m: "$" + " ".join(f"{x}_t" for x in m.group(0).split("*")) + "$", name)


def table_s6(ablation, sweep):
    auroc = sweep["auroc_useful_vs_corrupted"].iloc[0]
    var_rows = [f"{math_factors(r.variant)} & {r.useful_accepted}/{r.useful_total} & "
                f"{r.corrupted_accepted}/{r.corrupted_total} & {r.decisions_changed_vs_full} \\\\"
                for r in ablation.itertuples()]
    sweep_rows = [f"$c_t\\ge{r.threshold:.2f}$ & {r.useful_accepted}/{r.useful_total} & "
                  f"{r.corrupted_accepted}/{r.corrupted_total} & -- \\\\" for r in sweep.itertuples()]
    return "\n".join([
        r"\begin{table}[t]", r"\centering",
        rf"\caption{{Contribution of each gate component (200-message evaluation). Each variant accepts "
        rf"positive evidence when the product of its factors is positive; the lower panel replaces the "
        rf"gate with a confidence threshold. AUROC of confidence for useful versus corrupted evidence: "
        rf"{auroc:.2f}.}}",
        r"\label{tab:gate-ablation}", r"\small",
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Gate variant & Useful accepted & Corrupted accepted & Decisions changed \\", r"\midrule",
        *var_rows, r"\midrule",
        r"\multicolumn{4}{@{}l}{\textit{Confidence threshold instead of the gate}} \\",
        *sweep_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])


LLM_CASE = {"W1 importance": "False importance claim", "W2 direction": "False direction claim",
            "W3 limit": "False capacity limit", "W4 start time": "False preferred start",
            "C1 control": "Control: same limit, below the live offer"}


def table_s7(records, messages):
    """Panel A: real messages through extractor, gate and update. Panel B: constructed records."""
    a_rows = []
    for case, g in messages.groupby("case", sort=False):
        assert g["k_t"].nunique() == 1 and g["a_t"].nunique() == 1, case
        a_rows.append(f"{LLM_CASE[case]} & ``{g['message'].iloc[0]}'' & {len(g)} & "
                      f"{conf_range(g['c_t'].min(), g['c_t'].max())} & {g['k_t'].iloc[0]:.0f} & "
                      f"{g['a_t'].iloc[0]:.0f} & {int(g['accepted'].sum())}/{len(g)} & "
                      f"{g['max_change'].max():.4f} \\\\")
    b_rows = []
    for i, r in enumerate(records.itertuples(), start=1):
        change = max(r.max_weight_change, r.max_value_change)
        b_rows.append(f"Record {i} & {r.description[0].upper() + r.description[1:]} & 1 & {r.confidence:.2f} & "
                      f"{r.k_t:.0f} & {r.a_t:.0f} & {int(r.accepted)}/1 & {change:.4f} \\\\")
    written = int(messages["states_claim"].sum())
    return "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Confidently wrong but plausible evidence (added in the revision). Panel A: "
        rf"{len(messages)} author-written natural-language messages ({messages['message'].nunique()} "
        r"distinct texts) that are "
        r"false with respect to the provider's true preferences but consistent with the live offer, the "
        r"history, and the verified capacity, sent through the frozen extractor, the gate, and the update "
        rf"for five held-out providers (the message shown is for provider~5); {written} of {len(messages)} "
        r"messages were extracted as written. Panel B: structured records sent directly through the gate "
        r"and update (test provider with 400~kW capacity; live offer 250~kW unless stated). Max change: "
        r"largest change of any issue weight or value evaluation after one message ($\eta_l=0.025$).}",
        r"\label{tab:plausible-errors}", r"\footnotesize",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.17\textwidth}"
        r">{\raggedright\arraybackslash}p{0.36\textwidth}rcrrrr@{}}", r"\toprule",
        r"Case & Message or record & $n$ & $c_t$ & $k_t$ & $a_t$ & Accepted & Max change \\", r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{A. Messages through the extractor}} \\", *a_rows, r"\midrule",
        r"\multicolumn{8}{@{}l}{\textit{B. Constructed records}} \\", *b_rows,
        r"\bottomrule", r"\end{tabular}", r"\end{table}"])


LEVEL_LABEL = {"plain": "Plain", "paraphrase": "Paraphrase with unit or clock conversion",
               "noisy": "Typos and abbreviations", "hedged": "Hedged",
               "buried": "Buried in a longer message", "underspecified": "Underspecified"}


def table_s9(hard):
    rows = []
    for level, label in LEVEL_LABEL.items():
        g = hard[hard["level"] == level]
        example = g[(g["claim"] == "limit") & (g["provider_id"] == 5)]["message"].iloc[0]
        if level == "buried":                      # show only the sentence that carries the claim
            example = r"[\ldots] " + example.split(". ")[1] + r". [\ldots]"
        rows.append(f"{label} & ``{example}'' & {int(g['correct'].sum())}/{len(g)} & "
                    f"{g['confidence'].mean():.2f} ({g['confidence'].min():.2f}--{g['confidence'].max():.2f}) & "
                    f"{int(g['accepted'].sum())}/{len(g)} \\\\")
    c, y = hard["confidence"], hard["correct"].astype(bool)
    return "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Extraction and confidence at six levels of reading difficulty (exploratory test added "
        r"in the revision). Four true claims (issue importance, preferred direction, capacity limit, "
        rf"preferred start time) for five held-out providers at each level: {len(hard)} author-written "
        rf"messages, {hard['message'].nunique()} distinct texts. The example is the capacity claim for "
        r"provider~5. Correct: evidence type, issue, relation, and value equal the intended claim; for "
        r"underspecified messages the correct output is an abstention, so no update is applied. "
        rf"Overall {int(y.sum())} of {len(hard)} correct; the {int((~y).sum())} errors are limits stated "
        r"in MW that were extracted as the same number in kW, and the gate rejected all of them because "
        r"they contradicted the live offer.}",
        r"\label{tab:hard-messages}", r"\footnotesize",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.19\textwidth}"
        r">{\raggedright\arraybackslash}p{0.37\textwidth}rcr@{}}", r"\toprule",
        r"Difficulty level & Example message & Correct & Confidence: mean (range) & Applied \\", r"\midrule",
        *rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"])


def table_s8():
    return "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Information available to the gate at runtime versus labels used only for evaluation.}",
        r"\label{tab:runtime-vs-evaluation}", r"\small",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.45\textwidth}"
        r">{\raggedright\arraybackslash}p{0.45\textwidth}@{}}", r"\toprule",
        r"Read by the gate at runtime & Used only for evaluation \\", r"\midrule",
        r"The provider's message and its structured extraction, including evidence spans and "
        r"self-reported confidence & "
        r"Gold evidence records and slot, condition, and category labels \\",
        r"Live provider offer & Expected gate factors ($k_t$, $a_t$) and expected update decisions \\",
        r"Bounds stated earlier in the negotiation (a predefined prior claim in the history-conflict stream) & "
        r"Synthetic true issue weights, value functions, and utilities \\",
        r"Provider's verified capacity $\bar q_o$ (the simulator's capacity, assumed known to the operator) & "
        r"Opponent-model accuracy metrics (rank correlation, MAE, regret) \\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}"])


SPAN_TEST_LABEL = {
    "cached clean extraction": "Cached extraction of a clean message",
    "fabricated span": "Same extraction, span not in the message",
    "case, spacing, curly quotes, nonbreaking hyphen, final period":
        "Span differing only in case, spacing, quotation marks, hyphen, final period",
    "missing span on a non-null item": "Non-null item without a span",
    "span copied from earlier context, not the current message": "Span copied from an earlier message",
    "abstention (no_evidence item, no span)": "Abstention (null item without a span)",
    "one grounded and one fabricated item": "Two items, one span not in the message",
    "no message passed (constructed-record tests)": "No message passed (constructed records)",
    "schema-invalid output": "Schema-invalid output",
    "rerunning the cell does not wrap the gate twice": "Re-running the definition adds no second check",
}
SPAN_DATASETS = [("reported run", "Reported run (frozen cache)"), ("repeated run", "Repeated runs 1--3"),
                 ("plausible-error", "Plausible-error test (Table~S7)"),
                 ("hard-message", "Hard-message test (Table~S9)")]


def table_s10(tests, records):
    shown = lambda v: "--" if pd.isna(v) or v == "" else str(v).replace("_", " ")
    yes_no = lambda v: "--" if pd.isna(v) else ("yes" if str(v) == "True" else "no")
    test_rows = [f"{SPAN_TEST_LABEL[t.test]} & {shown(t.span_check)} & {yes_no(t.update_applied)} \\\\"
                 for t in tests.itertuples()]

    def data_row(label, d):
        return (f"{label} & {len(d)} & {int(d['spans_checked'].sum())} & {int(d['spans_verbatim'].sum())} & "
                f"{int((d['span_check'] == 'failed').sum())} & "
                f"{int(d['update_without_check'].sum())} / {int(d['update_with_check'].sum())} \\\\")

    data_rows = [data_row(label, records[records["dataset"].str.startswith(key)]) for key, label in SPAN_DATASETS]
    assert sum(records["dataset"].str.startswith(k).sum() for k, _ in SPAN_DATASETS) == len(records)
    return "\n".join([
        r"\begin{table}[t]", r"\centering",
        r"\caption{Span-grounding check added to the gate in the revision: $v_t=0$ unless every non-null "
        r"evidence item carries a span that occurs in the provider's current message (after normalizing "
        rf"case, whitespace, quotation marks, and hyphens). Panel~A: unit tests; all {int(tests['passed'].sum())} "
        r"passed. Panel~B: every cached extraction re-scored with and without the check. Spans checked: "
        r"spans of non-null items; verbatim: matched without normalization. The 450 negotiations reuse the "
        r"200 reported extractions, so every negotiation is unchanged.}",
        r"\label{tab:span-check}", r"\footnotesize",
        r"\textit{A. Unit tests}\par\smallskip",
        r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{0.56\textwidth}ll@{}}", r"\toprule",
        r"Test case & Span check & Update applied \\", r"\midrule", *test_rows, r"\bottomrule", r"\end{tabular}",
        r"\par\medskip\textit{B. Re-scoring of all cached extractions}\par\smallskip",
        r"\begin{tabular}{@{}lrrrrc@{}}", r"\toprule",
        r"Data set & Extractions & Spans checked & Verbatim & Failing & Updates without / with check \\",
        r"\midrule", *data_rows, r"\midrule", data_row("All", records), r"\bottomrule", r"\end{tabular}",
        r"\end{table}"])


def main(results_dir, out_path):
    r = Path(results_dir)
    gate = pd.read_csv(r / "gate_by_slot_v1.csv", index_col=0)
    calib = pd.read_csv(r / "extraction_calibration_by_slot_v1.csv", index_col=0)
    ablation = pd.read_csv(r / "gate_component_ablation_v1.csv")
    sweep = pd.read_csv(r / "gate_confidence_threshold_sweep_v1.csv")
    plausible = pd.read_csv(r / "plausible_error_gate_tests_v1.csv")
    plausible_llm = pd.read_csv(r / "plausible_error_llm_tests_v1.csv")
    hard = pd.read_csv(r / "hard_message_confidence_tests_v1.csv")
    span_tests = pd.read_csv(r / "span_grounding_tests_v1.csv")
    span_records = pd.read_csv(r / "span_grounding_records_v1.csv")
    parts = ["% Generated by make_gate_tables.py from the outputs of the revision cells.",
             "% The first table goes in the main text (new results subsection); S6-S10 go in the supplement.", "",
             table_iv(gate, calib), "", table_s6(ablation, sweep), "",
             table_s7(plausible, plausible_llm), "", table_s8(), "", table_s9(hard), "",
             table_s10(span_tests, span_records)]
    Path(out_path).write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
