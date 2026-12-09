# Style, Not Capability

**Question-Type Invariance Reveals What Distillation Transfers**

Jiawei Xin, Minjie Chen

- arXiv: [2612.10488](https://arxiv.org/abs/2612.10488) · DOI: [10.48550/arXiv.2612.10488](https://doi.org/10.48550/arXiv.2612.10488)
- 16 pages, 4 figures, 12 tables · cs.CL (primary), cs.AI, cs.LG · CC BY 4.0

## What this paper shows

Domain-specific distillation pipelines often regenerate a teacher's answers with a stronger
model and report the resulting score gain as a capability gain. Using a full-data 2×2×2
provenance ablation (SFT background × chain-of-thought source × final-answer source; 8 cells,
7,999 training rows each) on Qwen3.5-9B, with 64,000 generations scored by four LLM judges
(249,200 valid judgments), we find the observed gain is driven primarily by **output format**
rather than by improved reasoning capability.

The discriminating evidence is **question-type invariance**: the provenance effect is as large
on factoid questions that require no reasoning as on reasoning questions, and it disappears
entirely when the student answers without thinking. A direct intervention confirms the
mechanism — stripping markdown markers while preserving every character of prose collapses one
judge's measured effect from +0.192 to +0.005, while leaving two other judges essentially
unaffected.

## Repository layout

```
src/
  data/       build the eight 2×2×2 training cells from the two corpora
  train/      LoRA SFT launch scripts (ms-swift, DDP)
  generate/   inference over the 1000-question evaluation set
  judge/      LLM-as-judge scoring, claim-level verification, format normalization
  analysis/   the scripts that produce the paper's tables and statistics
  figures/    figures 1–4
  ops/        monitoring / merging / validation helpers
prompts/
  judge_prompt_v3.txt    the judge rubric (Appendix A of the paper)
config/
  judge.env.example      template for the API-key file the judge scripts read
```

## Paper artifact → script

Table numbers follow the paper.

| Paper artifact | Script | Notes |
|---|---|---|
| Table 1 (design) | — | design table, no computation |
| Table 2 (truncation, mean length) | `src/analysis/table2_truncation.py` | lengths average over all generations, truncated ones included |
| Table 3 (main effects) | `src/analysis/final_numbers.py` | pools the 5 thinking / 3 non-thinking conditions |
| Table 3 (per condition) | `src/analysis/contrast2x2.py` | same contrasts, reported per decoding condition |
| Table 4 (question-type strata) | `src/analysis/subsets.py`, `final_numbers.py` | |
| Table 5 (format share, student rows) | `src/analysis/format_fingerprint.py` | reads `style_features.csv` |
| Table 5 (format share, training rows) | `src/analysis/table5_training_rows.py` | reads the training cells (not redistributed) |
| Table 6 (provenance attribution) | `src/analysis/provenance_attribution.py` | 29-feature logistic classifier |
| Table 7 (format intervention) | `src/analysis/fmt_effect.py` | before / after marker stripping |
| Table 8 (per-dimension effects) | `src/analysis/dimension_effects.py` | |
| Table 9 (dimension × intervention) | `src/analysis/table9_dimension_intervention.py` | Table 7 disaggregated by dimension |
| Table 10 (length decomposition) | `src/analysis/length_decomposition.py` | bootstrapped CIs |
| Table 11 (objective benchmarks) | `src/analysis/extbench.py` | C-Eval accuracy, IFEval prompt-level strict; main effects |
| Table 12 (decoding parameters) | — | transcribed from `src/generate/run_*.sh` |
| §4.1 (scale non-portability) | `src/analysis/scale.py` | |
| §4.4 (claim-level anchor) | `src/judge/claim_anchor*.py` | |
| Figures 1–4 | `src/figures/make_figures.py` | |
| Feature extraction | `src/analysis/style_features.py` | produces `style_features.csv` |

Exploratory analyses that the paper does not report directly are kept for completeness:
`slopetest.py`, `verbosity.py`, `lengthctl.py`, `mech.py`, `selfpref.py`, `g8four.py`,
`cellmatrix.py`, `kimicount.py`, `decomp.py` (early no-CI version of Table 10) and
`final_table.py` (truncation counts and the qwen3.8 teacher-bias diagnostic).

## Reproducing

These are the scripts as they were run for the paper. Each script resolves paths relative
to the repository root, so run them from there after arranging the data as described below.
The judge scripts read the API key from `config/judge.env` (`JUDGE_API_KEY=...`) or from
the `JUDGE_API_KEY` environment variable; copy `config/judge.env.example` and fill it in.
**Never commit the real `judge.env`.** The scoring endpoint comes from `JUDGE_API_URL`
and defaults to a placeholder.

The expected layout is

```
data/
  corpora/                                  the two source corpora
  train_cells/s{0,1}_{oo,or,ro,rr}.jsonl    the eight training cells
  general_qa/{fact,reasoning}.jsonl         the 1000-question evaluation set
  generations/                              student generations (68 runs x 1000 questions)
  generations_16k/                          the 16k-token decoding condition
  generations_pilot/                        the earlier four-cell pilot
  generations_extbench/{cell}/{run}/reports/{cell}/{ceval,ifeval}.json
  judge_stage/                              judge inputs and staging
  judge_outputs/main_grid/                  judge records (main grid + base anchor)
  judge_outputs/formatnorm/                 format-normalized judge records
  legacy/                                   the earlier CoT-ablation run
  style_features.csv                        style feature table
runs/                                       LoRA training runs
logs/
prompts/judge_prompt_v3.txt                 judge rubric
config/judge.env                            API key (never committed)
```

Dependencies are minimal — see `requirements.txt` (numpy and matplotlib; everything else is
the standard library).

## Verification

Every table and figure in the paper has a script here, and each was run against the
original artifacts to confirm that it reproduces the published numbers: Table 2 (16
truncation rates and 16 mean lengths), Table 3 (24 main effects and 12 question-type
strata), Table 9 (15 before/after pairs), Table 11 (16 per-cell scores, both answer-source
means and the three main effects) and the style feature table (62,315 rows, identical keys
and ordering).

Two notes on how published values were obtained:

- Table 11's main effects are computed from the per-cell scores rounded to one decimal,
  i.e. from the numbers printed in the table itself; `extbench.py` prints both that and the
  full-precision variant, which differs by at most 0.04 points.
- Table 5's regenerated-answer mean length is 2,626 characters when the four cells are
  pooled; the paper reports 2,625, which is the single cell `s1_rr` (2,625.3).

## Data

Released on Zenodo (DOI forthcoming):

| Artifact | Content |
|---|---|
| `adapters/` | the eight LoRA adapters (`s0_oo` ... `s1_rr`), 166 MB each |
| `judge_records/` | 249,200 main-grid + 4,000 base-anchor + 11,972 format-normalized records, each holding only `judge`, `sub`, `idx`, `dims` |
| `claim_anchor/` | 1,100 claim-level verification records (`idx`, `cell`, `fmt`, `verifier`, `n_claims`, `n_supported`) |
| `style_features.csv` | 62,315 rows x 37 columns of numeric style features, no text columns |

Deliberately **not** released, because it may carry corpus-derived text:

- the source corpus / OCR text and the 1,000 evaluation questions
- the eight training files (`train_cells/*.jsonl`)
- the 68,000 student generations
- the judges' free-text rationales (`reason`), which quote the source corpus

The judge records and the feature table are keyed by `(cell, group, sub, idx)`, so every
number in the paper can be recomputed from the released scripts without the corpus.

## License

Code: MIT (see `LICENSE`). The paper is CC BY 4.0.

## Citation

```bibtex
@article{xin2026style,
  title   = {Style, Not Capability: Question-Type Invariance Reveals What Distillation Transfers},
  author  = {Xin, Jiawei and Chen, Minjie},
  journal = {arXiv preprint arXiv:2612.10488},
  year    = {2026}
}
```
