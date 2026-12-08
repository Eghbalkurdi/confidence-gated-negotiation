# Confidence-Gated LLM-Augmented Opponent Modeling — code and data

Code, frozen inputs, and results for the article *Confidence-Gated LLM-Augmented Opponent Modeling for Emergency Flexibility Negotiation Agents in Networked Energy Systems* (IEEE Internet Computing, revised version).

## Contents

| Folder | What it holds |
|---|---|
| `notebook/` | `Confidence_Gated_Negotiation_Implementation.ipynb`: the implementation (corpus generation, checks and correction, extractor, gate, opponent models B1/A1/P, baseline B0, validator, 450 negotiation runs, frozen analysis), with outputs. The corpus generator (cell 121), four cells of the continuation after the runtime reset (cells 193, 227, 258, and 264), and the H2 test cell (cell 273) are restored without their output (see below) |
| `configs/` | Frozen protocol, development freeze, evaluation scenarios, extraction schema, validator policy |
| `data/` | Provider profiles, grid outage candidates, and the 200-message gold corpus (`final_language_gold_v1.jsonl`) |
| `results/` | Frozen outputs of the reported runs (extraction cache, gate evaluation, negotiation results) and the outputs of the revision tests |
| `revision_cells/` | Tests and analyses added in the revision, the extraction prompt, and a local runner |
| `paper_tables/` | Scripts that build the article's tables and the supplementary tables from `results/` |

## Reproducing the reported results

The reported negotiations used the cached extractions in `results/final_gpt_extraction_cache_v1.jsonl` and made no API calls. They have not been re-executed for this release (see **Provenance** below): the release supports offline checks of the archived gate decisions, statistics, and tables, but regenerating the 450 negotiation trajectories has not been verified. The per-run results give event counts (`language_events`, `language_update_events`) but no round-by-round traces, so the event counts of Supplementary Fig. S1(b) cannot be audited against trajectories, and no row-level rerun of the V2 evaluation is included.

**The notebook is the development record, not a script.** It was executed interactively in Google Colab, and the order of execution differs from the order of the cells:

- **Corpus generation and correction.** Cell 121 generated the corpus. It was not saved in the notebook during the original session and is restored unchanged from the author's development records, without its output. Its gate check failed for the 25 history-conflict records, so it wrote no file. Before any extraction (cell 125 onward), cells 122–124 diagnosed the failure and rewrote the 25 records in the format that the frozen consistency checker reads; cell 124 wrote the corpus, its index, the gate check, and `configs/final_language_gold_v1_manifest.json`, which records the reason. Replayed offline, these cells reproduce the four files byte for byte (see **Provenance**). The frozen corpus protocol (`configs/final_language_corpus_protocol_v1.json`) fixes the bid-conflict trigger and the use of the live offer by the gate.

- **Validator V2.** Cells 179–185 add the feasibility-aware validator integration (V2, frozen on 17 Aug 2026; `configs/final_validator_integration_v2.json`). With V2, when every candidate that meets the operator's aspiration is hard-invalid, the operator continues to the ranked rational fallback instead of reaching a dead end. The validator policy itself is unchanged. Cell 185 rebinds the operator classes to their V2 versions and backs up the 18 runs completed with V1 (`results/final_canonical_evaluation_pre_validator_v2.csv`). Under V1, the 12 medium- and high-severity runs among them had ended without agreement.
- **Canonical evaluation.** After cell 185 the Colab runtime was reset. The evaluation was completed in a second copy of the notebook, whose later cells are copied into this notebook unchanged, with their outputs (cells 187–266; cell 186 summarizes them). These cells rebuilt the definitions that the evaluation needs from the code above and the stored files. Cells 241–256 reran provider 5 with each method at medium and high severity and compared each run with the result of the V2 regression in cell 184 before the reset; after cell 246 corrected the rebuilt fusion of direction statements that name no value, all 12 runs matched (agreement, final step, agreed quantity, start and duration, and validator counts). Cells 258–260 recomputed these 12 runs and wrote them into `results/final_canonical_evaluation_v1.csv`, and cell 262 ran the other 432 runs. Of the 450 reported runs, 444 thus ran under V2. The 6 low-severity runs were kept from V1 without a rerun: the validator rejected no candidate in them, and V2 acts differently only after a rejection. Cells 193, 227, 258, and 264 were run but not saved in that copy; they are restored unchanged from the author's development records, without their output.
- **Statistical analysis.** Cells 268–276 ran the frozen hypothesis tests on `results/final_canonical_evaluation_v1.csv` and wrote `results/paper_table_h1_opponent_model_v1.csv`, `results/paper_table_h2_robustness_v1.csv`, `results/paper_table_h3_downstream_v1.csv`, and `results/paper_hypothesis_summary_v1.json`. They were run after the canonical evaluation and saved in the same copy of the notebook as cells 187–266; they are copied here unchanged, with their outputs. Cell 268 sets the path of the per-run results, which cell 234 had set in that session. Cell 273 (the H2 tests) was not saved in that copy and is restored unchanged from the author's development records, without its output. After computing the 15 H2 tests, it stops at its last check, which wrongly expected three language updates in every A1 run with corrupted language; cell 274 replaces that check.
- **Stored error outputs.** The outputs of cells 162, 163, 177 and 183–185 show `NameError`, and cell 64 shows an `AssertionError` from an early development test of B1. These come from a later, partial Colab session in which those cells were run without the cells that define their inputs. They do not affect the stored results. A top-to-bottom "Run all" stops at cell 64.
- **First ten-seed runs.** `results/final_negotiation_evaluation_v1.csv` holds the first 60 runs of the frozen ten-seed design (provider 5, low severity, 10 seeds × 6 methods). Every metric agreed across the ten seeds to numerical precision (largest spread below 2 × 10⁻¹⁶), which led to the one-seed determinism policy (`configs/final_determinism_policy_v1.json`) and the 450-run canonical evaluation. The article's statistics do not use these runs.
- **Pipeline check.** `results/unseen_B0_B1_pipeline_smoke_v1.csv` holds the B0 and B1 runs for providers 5 and 6 made after the protocol was frozen (`configs/unseen_pipeline_smoke_audit_v1.json`). No parameter was changed on them.

The supplementary material of the article (Protocol history) describes these steps and a sensitivity analysis without providers 5 and 6.

**Provenance.** The stored results are the outputs of these interactive sessions. Neither the listed nor the recorded order of the cells reruns the canonical evaluation without changes: for example, cell 185 asserts that the results file holds exactly the 18 runs completed under V1, which held only at that point of the original session. The full sequence has not been re-executed for this release, so no rerun recipe for the canonical evaluation is given. The stored results can be checked without rerunning it:

- `revision_cells/run_cells_locally.py` (below) loads the gate, schema, and validator definitions from the notebook (cells before the runtime reset) and checks that they reproduce all 200 logged gate decisions.
- `revision_cells/replay_corpus_generation.py` replays the corpus generator and the correction (cells 121–124) without API calls. The corpus, index, gate check, and manifest it writes equal the released files byte for byte. Run it with `python -P revision_cells/replay_corpus_generation.py notebook/Confidence_Gated_Negotiation_Implementation.ipynb .`
- `revision_cells/replay_statistics.py` replays the statistics cells (268–276) on the stored per-run results without API calls. Every cell prints its stored output except cell 275 (H3), and the hypothesis summary it writes equals the released one byte for byte. Counts and Holm decisions equal the notebook's export (`results/paper_table_h*_v1.csv`) in all 80 tests. Rank-biserial effects agree except in the three tests of the unserved-energy fraction, where the stored output and the export hold −0.153, −0.153, and 0.252 and the replay gives −0.157, −0.157, and 0.253; the raw p-values of these tests and of four others differ slightly (largest Holm-adjusted difference 1.5 × 10⁻⁶). The cause could not be traced: the stored per-run results reproduce every other printed value of these cells. The article reports the replayed values. Run it with `python -P revision_cells/replay_statistics.py notebook/Confidence_Gated_Negotiation_Implementation.ipynb .`
- `revision_cells/provider_level_stats_cell.py` recomputes every frozen scenario-level test from the per-run results, with the same values as the replay in all 80 tests, and adds the provider-level analysis and the clustered bootstrap.
- `revision_cells/sensitivity_excl_5_6.py` repeats the 80 frozen tests without providers 5 and 6, the providers of the pipeline check, and lists the Holm decisions that change (supplementary material, Protocol history). Run it with `python -P revision_cells/sensitivity_excl_5_6.py revision_cells/provider_level_stats_cell.py results`
- The scripts in `paper_tables/` rebuild every table of the article, and Supplementary Fig. S1, from `results/`.

Cell numbers count every cell, code or text, from 0 in file order. The cells need the pinned packages in `requirements.txt` (`negmas==0.15.7`, `pandapower==3.5.4`); new extractor calls need an OpenAI key in `OPENAI_API_KEY`.

**Locally**, after `pip install -r requirements.txt`:

```bash
python -P revision_cells/run_cells_locally.py notebook/Confidence_Gated_Negotiation_Implementation.ipynb .
```

The runner loads the gate, schema, and validator definitions from the notebook cells before the runtime reset. It checks that they reproduce all 200 logged gate decisions, then runs the revision cells that need no API. Inputs are copied to `revision_cells/local_run/` first, so the originals are never written. Add `--api 3` to also run the three cells that call the extractor for the repeated runs and Tables S7 and S9, capped at 3 USD at the notebook's prices, and `--only <cell>.py` to run one cell; the opaque-identifier rerun runs only this way (`--only opaque_id_rerun_cell.py --api 3`). If NumPy fails with an OpenBLAS memory error on Windows, set `OPENBLAS_NUM_THREADS=1`.

## Revision cells (`revision_cells/`)

The local runner above runs them in this order and writes their outputs to `results/` of its working copy; the stored outputs in `results/` were produced this way. Running them as Colab cells after the notebook has not been tested.

| Cell | Article |
|---|---|
| `validator_failure_paths_cell.py` | Extended validator and 19 failure-path tests (Supplementary Table S4) |
| `provider_level_stats_cell.py` | Provider-level sensitivity analysis and clustered bootstrap (Table II, Table S5) |
| `gate_component_tables_cell.py` | Gate decisions by slot, component ablation, constructed records (Table I, Tables S6–S7) |
| `span_grounding_cell.py` | Span-grounding check added to the gate, with unit tests and re-scoring of the 945 extractions made before the opaque-identifier rerun (Table S10) |
| `llm_stability_rerun_cell.py` | Three repeated extraction runs, latency and cost (API) |
| `plausible_error_llm_cell.py` | 25 author-written plausible but false messages (Table S7, panel A; API) |
| `hard_message_confidence_cell.py` | 120 author-written messages at six levels of reading difficulty (Table S9; API) |
| `opaque_id_rerun_cell.py` | One extraction of each of the 345 distinct test messages repeated with opaque sample identifiers (Table S11; API) |

The author-written test messages are defined in `plausible_error_llm_cell.py` and `hard_message_confidence_cell.py`. Their extractions are stored in `results/plausible_error_llm_records_v1.jsonl` and `results/hard_message_confidence_records_v1.jsonl`.

`opaque_id_rerun_cell.py` addresses one input of the extractor: every call sends a sample identifier, and in the reported runs it named the message category (for example `FINAL_P005_BID_CONFLICT`). The cell rebuilds the 345 inputs from the stored files: the corpus inputs come from `data/final_language_gold_v1.jsonl`, whose file hash and per-sample hashes every original extraction record stores, and for the 145 added test messages it checks the messages (and, for Table S7, the offers) against the stored records. It replaces only the identifier by a random code (`M` and six hex digits, seed 20261202) and repeats each call once with the same prompt, model, and settings; the 600 calls of the repeated runs were not repeated. It writes `results/opaque_id_rerun_records_v1.jsonl`, `results/opaque_id_rerun_per_sample_v1.csv`, and `results/opaque_id_rerun_summary_v1.json`. Every gate decision was unchanged, and every evidence span occurs verbatim in its message. Six corpus records (hard/soft labels) and 30 confidences changed, and corpus calibration (ECE 0.110, Brier 0.120) lies within the range of the repeated runs with the original identifiers. None of the changes concerns the clean messages used in the negotiations, so P's negotiations are unaffected. A1 updates with unit weight and ignores confidence; the six changed labels could alter at most 9 of its 75 corrupted-language runs (providers 10, 13, and 15, three severities each), which were not rerun.

The scripts in `paper_tables/` build the LaTeX tables and Supplementary Fig. S1 from these outputs:

```bash
python paper_tables/make_stats_tables.py results/provider_level_sensitivity_v1.csv stats_tables.tex
python paper_tables/make_gate_tables.py results gate_tables.tex
python paper_tables/make_fig_s1.py results/provider_level_sensitivity_v1.csv results/final_canonical_evaluation_v1.csv fig_s1_results.pdf
```

## Extractor

All reported extractions used `gpt-5.6-terra` through the OpenAI Responses API, with low reasoning effort and schema-constrained output. No sampling parameters were set. The system prompt is `revision_cells/EXTRACTION_PROMPT.txt`. Its SHA-256 hash, `d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7`, is stored with every corpus extraction and every record of the opaque-identifier rerun; the cells for Tables S7 and S9 check it before any call. New API calls can return slightly different extractions; the repeated runs in `results/llm_stability_*` quantify this.

## Notes

- Provider utilities, the language corpus, and its gold labels are synthetic; see the article's Limitations.
- The negotiation results do not depend on new API calls: every negotiation reuses the 200 cached extractions.
- In `results/final_canonical_evaluation_v1.csv`, `language_events` counts the provider messages a run reached, and `language_update_events` counts language updates that changed a model parameter. An accepted record can change nothing: in 24 of the 75 A1 runs with corrupted language, the incorrect-number record claims a maximum at or above 900 kW, the largest power in the issue domain, so A1 accepted three records but changed parameters only twice.

## License

MIT (see `LICENSE`). The data and results in this repository are released under the same terms.
