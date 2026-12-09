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

| Paper artifact | Script | Notes |
|---|---|---|
| Table 2 (main effects) | `src/analysis/final_numbers.py` | pools the 5 think / 3 non-think conditions |
| Table 2 (per-condition) | `src/analysis/contrast2x2.py` | same contrasts, reported per decoding condition |
| Table 3 (question-type strata) | `src/analysis/subsets.py`, `final_numbers.py` | |
| Table 4 (format share, student rows) | `src/analysis/format_fingerprint.py` | reads `style_features.csv` |
| Table 5 (provenance attribution) | `src/analysis/provenance_attribution.py` | 29-feature logistic classifier |
| Table 6 (format intervention) | `src/analysis/fmt_effect.py` | before / after marker stripping |
| Table 7 (length decomposition) | `src/analysis/length_decomposition.py` | bootstrapped CIs |
| Table 8 (objective benchmarks) | `src/analysis/extbench.py` | reads IFEval / C-Eval reports |
| Table 9 (per-dimension effects) | `src/analysis/dimension_effects.py` | |
| Table 10 (dimension × intervention) | — | see *Known gaps* |
| Table 11 (truncation rates) | `src/analysis/final_table.py` | |
| §4.1 (scale non-portability) | `src/analysis/scale.py` | |
| §4.4 (claim-level anchor) | `src/judge/claim_anchor*.py` | |
| Figures 1–4 | `src/figures/make_figures.py` | |
| Feature extraction | `src/analysis/style_features.py` | produces `style_features.csv` |

Exploratory analyses that the paper does not report directly are kept for completeness:
`slopetest.py`, `verbosity.py`, `lengthctl.py`, `mech.py`, `selfpref.py`, `g8four.py`,
`cellmatrix.py`, `kimicount.py`.

## Reproducing

These are the scripts exactly as they were run for the paper. They are **not** path-agnostic:
each script sets its input/output locations in a small block at the top of the file. The
expected layout is

```
data/
  corpora/                                  the two source corpora
  train_cells/s{0,1}_{oo,or,ro,rr}.jsonl    the eight training cells
  general_qa/{fact,reasoning}.jsonl         the 1000-question evaluation set
  generations/                              student generations (68 runs x 1000 questions)
  generations_16k/                          the 16k-token decoding condition
  generations_pilot/                        the earlier four-cell pilot
  judge_stage/                              judge inputs and staging
  judge_outputs/main_grid/                  judge records (main grid + base anchor)
  judge_outputs/formatnorm/                 format-normalized judge records
  legacy/                                   the earlier CoT-ablation run
runs/                                       LoRA training runs
logs/
prompts/judge_prompt_v3.txt                 judge rubric
config/judge.env                            API key (never committed)
```

Adjust the path constants at the top of each script to match your layout. The judge scripts
read the API key from a `judge.env` file (`JUDGE_API_KEY=...`); copy
`config/judge.env.example` and fill it in. **Never commit the real `judge.env`.**

Dependencies are minimal — see `requirements.txt` (numpy and matplotlib; everything else is
the standard library).

## Known gaps

Four numbers in the paper were produced by ad-hoc computations that were not preserved as
standalone scripts, and are therefore not reproduced here:

- the **training-row** half of Table 4 (markdown share and mean answer length of the training
  corpora: 0.0% / 97.0% with mean lengths 388 and 2,625 characters for CoT rows; 33.4% / 77.2%
  with 774 and 1,334 for non-CoT rows)
- the **three-factor decomposition** of Table 8 (the per-cell benchmark scores are read by
  `extbench.py`, but the 2×2×2 contrast over them is not)
- **Table 10** (format intervention disaggregated by scoring dimension)
- the **mean answer length** column of Table 11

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
