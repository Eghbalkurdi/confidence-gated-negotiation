# Confidence-Gated LLM-Augmented Opponent Modeling — code and data

Code, frozen inputs, and results for the article *Confidence-Gated LLM-Augmented Opponent Modeling for Emergency Flexibility Negotiation Agents in Networked Energy Systems* (IEEE Internet Computing, revised version).

## Contents

| Folder | What it holds |
|---|---|
| `notebook/` | `Confidence_Gated_Negotiation_Implementation.ipynb`: the full implementation (corpus, extractor, gate, opponent models B1/A1/P, baseline B0, validator, 450 negotiation runs, frozen analysis), with outputs |
| `configs/` | Frozen protocol, development freeze, evaluation scenarios, extraction schema, validator policy |
| `data/` | Provider profiles, grid outage candidates, and the 200-message gold corpus (`final_language_gold_v1.jsonl`) |
| `results/` | Frozen outputs of the reported runs (extraction cache, gate evaluation, negotiation results) and the outputs of the revision tests |
| `revision_cells/` | Tests and analyses added in the revision, the extraction prompt, and a local runner |
| `paper_tables/` | Scripts that build the article's tables and the supplementary tables from `results/` |

## Reproducing the reported results

The reported negotiations use the cached extractions in `results/final_gpt_extraction_cache_v1.jsonl`, so they can be rerun without API access.

**The notebook is the development record, not a script.** It was executed interactively in Google Colab, and the order of execution differs from the order of the cells:

- **Validator V2.** Cells 177–183 add the feasibility-aware validator integration (V2, frozen on 17 Aug 2026; `configs/final_validator_integration_v2.json`). With V2, when every candidate that meets the operator's aspiration is hard-invalid, the operator continues to the ranked rational fallback instead of reaching a dead end. The validator policy itself is unchanged. Cell 183 rebinds the operator classes to their V2 versions and backs up the 18 runs completed with V1 (`results/final_canonical_evaluation_pre_validator_v2.csv`).
- **Canonical evaluation.** The evaluation in cell 173 was then run again, after cells 177–183. All 450 reported runs in `results/final_canonical_evaluation_v1.csv` therefore use V2. Running the cells in their listed order would run the evaluation with V1.
- **Stored error outputs.** The outputs of cells 160, 161, 175 and 181–183 show `NameError`, and cell 64 shows an `AssertionError` from an early development test of B1. These come from a later, partial Colab session in which those cells were run without the cells that define their inputs. They do not affect the stored results. A top-to-bottom "Run all" stops at cell 64.
- **Abandoned design.** `results/final_negotiation_evaluation_*_v1` (60 of 4,500 runs) belong to an earlier, larger design that was abandoned in favour of the 450-run canonical evaluation (cell 173). The article does not use them.

**To rerun the canonical evaluation in Colab:**

1. Copy this folder to Google Drive as `MyDrive/Confidence_Gated_SmartGrid_Negotiation`.
2. To call the extractor again, add an OpenAI key as the Colab secret `OPENAI_API_KEY`. Cached runs do not need it.
3. Run cells 0–63 and 65–172 in order, skipping the development test in cell 64. The first cell installs the pinned packages (`negmas==0.15.7`, `pandapower==3.5.4`).
4. Run cells 177–183 to switch to validator V2.
5. Move `results/final_canonical_evaluation_v1.csv` aside, then run cell 173. The cell resumes from that file and skips completed runs, so it must start without it.

Cell numbers count every cell, code or text, from 0 in file order. This sequence follows the recorded execution and has not been re-executed end to end for this release. The stored results, and every analysis in `revision_cells/`, need none of this. They read the frozen files directly.

**Locally**, after `pip install -r requirements.txt`:

```bash
python -P revision_cells/run_cells_locally.py notebook/Confidence_Gated_Negotiation_Implementation.ipynb .
```

The runner loads the gate, schema, and validator definitions from the notebook. It checks that they reproduce all 200 logged gate decisions, then runs the revision cells that need no API. Inputs are copied to `revision_cells/local_run/` first, so the originals are never written. Add `--api 3` to also run the three cells that call the extractor, capped at 3 USD at the notebook's prices.

## Revision cells (`revision_cells/`)

Run them in Colab as new cells after the notebook, in this order. Each one writes its outputs to `results/`.

| Cell | Article |
|---|---|
| `validator_failure_paths_cell.py` | Extended validator and 19 failure-path tests (Supplementary Table S4) |
| `provider_level_stats_cell.py` | Provider-level sensitivity analysis and clustered bootstrap (Table II, Table S5) |
| `gate_component_tables_cell.py` | Gate decisions by slot, component ablation, constructed records (Table I, Tables S6–S7) |
| `span_grounding_cell.py` | Span-grounding check added to the gate, with unit tests and re-scoring of every cached extraction (Table S10) |
| `llm_stability_rerun_cell.py` | Three repeated extraction runs, latency and cost (API) |
| `plausible_error_llm_cell.py` | 25 author-written plausible but false messages (Table S7, panel A; API) |
| `hard_message_confidence_cell.py` | 120 author-written messages at six levels of reading difficulty (Table S9; API) |

The author-written test messages are defined in the last two cells. Their extractions are stored in `results/plausible_error_llm_records_v1.jsonl` and `results/hard_message_confidence_records_v1.jsonl`.

`paper_tables/make_stats_tables.py` and `paper_tables/make_gate_tables.py` build the LaTeX tables from these outputs:

```bash
python paper_tables/make_stats_tables.py results/provider_level_sensitivity_v1.csv stats_tables.tex
python paper_tables/make_gate_tables.py results gate_tables.tex
```

## Extractor

All reported extractions used `gpt-5.6-terra` through the OpenAI Responses API, with low reasoning effort and schema-constrained output. No sampling parameters were set. The system prompt is `revision_cells/EXTRACTION_PROMPT.txt`. Its SHA-256 hash, `d4028b7a5a41b2a36eefbeabbcc4fd7dece6b1f849ffb1d96297f91e661e97d7`, is stored with every cached output. New API calls can return slightly different extractions; the repeated runs in `results/llm_stability_*` quantify this.

## Notes

- Provider utilities, the language corpus, and its gold labels are synthetic; see the article's Limitations.
- The negotiation results do not depend on new API calls: every negotiation reuses the 200 cached extractions.

## License

MIT (see `LICENSE`). The data and results in this repository are released under the same terms.
