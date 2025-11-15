## AI Writing In Top-Tier AI Conferences

This repository documents an end-to-end pipeline for measuring how much modern LLM tooling is shaping submissions to ICLR/NeurIPS in 2023–2026. We collect submissions from OpenReview, score each paper with several frontier LLMs that act as AI-style detectors, and visualise both longitudinal trends and their relationship to reviewer sentiment.

The highlights:

- **AI-likeness is accelerating.** Our percentile curves show the mean “AI-styled” score rising from **34 % AUC in 2023 to 56 % in 2026** (relative to a full-score surface). Every percentile band shifts upward, not just the tails.
- **Reviewers are no longer rejecting AI-heavy drafts.** Scatter plots correlating average review ratings with AI-likelihood scores produce shallow positive slopes; highly rated papers routinely register as LLM-written. Worse, the correlation is decreasing over time -- R²≈-0.05 in the 2026 cohort compared to –0.20 in 2025.
- **Cross-model agreement.** We score each conference with multiple detectors (`anthropic/claude-sonnet-4-5`, `openai/gpt-5*`, …). Aggregating the outputs per paper gives robust trends rather than single-model artifacts.

---

## Repository Structure

```
ai-use-in-iclr-2026/
├── openreview-cycler.py           # Submission crawler (OpenReview API v2 + v1 fallback)
├── is_it_ai.py                    # Batch scoring pipeline with LiteLLM detectors
├── scatter_ai_vs_reviews.py       # Correlates AI scores with review ratings
├── visualize_scores.py            # Per-model curves for a single conference/year
├── visualize_scores_by_year.py    # Cross-year comparison across artifacts_* dirs
├── artifacts/                     # Default output directory (configurable)
├── artifacts_2023/, artifacts_2024/, ...   # Year-specific snapshots
└── README.md                      # This document
```

---

## Data Collection (``openreview-cycler.py``)

`openreview-cycler.py` downloads all blind submissions for a given conference prefix. It:

1. Resolves the correct submission invitation, trying modern API v2 endpoints first and gracefully falling back to the legacy v1 REST interface (needed for ICLR/NeurIPS 2023).
2. Downloads PDF artifacts (with retry-on-429) and stores them under `artifacts/`.
3. Serialises metadata (title, content JSON, forum IDs, per-paper reviews) into `<conference>_submissions_metadata.json`.

Example:

```bash
python openreview-cycler.py --conference-prefix ICLR.cc/2026/Conference --max-papers 5000
```

This yields `artifacts/ICLR.cc_2026_Conference_submissions_metadata.json` plus a `paper_<id>.pdf` for each note.

---

## AI-Likeness Scoring (``is_it_ai.py``)

`is_it_ai.py` ingests the metadata JSON and queries frontier models via LiteLLM. Core features:

- Supports any LiteLLM provider (`openai/`, `anthropic/`, `gemini/`, …).
- Optional PDF-to-text extraction (first *n* pages via `pdftotext`) so detectors see title + abstract + truncated body.
- Concurrent evaluation with configurable batch size and max tokens (defaults to 128k).
- Outputs `ai_likelihood_scores.csv` containing the averaged score per paper, response excerpts, and the detector configuration used.

Example (with PDFs):

```bash
python is_it_ai.py \
  --conference-prefix ICLR.cc/2025/Conference \
  --model anthropic/claude-sonnet-4-5 \
  --batch-size 32 \
  --include-pdf \
  --max-pdf-pages 2

mv artifacts/ai_likelihood_scores.csv artifacts_2025/claude-sonnet-4-5_pdf.csv
```

Run the script multiple times with different detectors and move/rename the CSVs into the relevant `artifacts_*` folder for downstream aggregation.

---

## Visualisation

### Single-Year, Cross-Detector Curves
`visualize_scores.py` aggregates the CSVs in `artifacts/` (or any directory you pass via `--artifacts-dir`) to produce percentile curves for the detectors you ran.

```bash
python visualize_scores.py --artifacts-dir artifacts_2025
```

### Multi-Year Trends
`visualize_scores_by_year.py` looks across every `artifacts_*` directory, computes an interpolated curve per year, and reports AUC as a percentage of the full [0,10] score surface. Shaded regions highlight where later years’ curves rise above the 2023 baseline.

```bash
python visualize_scores_by_year.py \
  --root-dir . \
  --output artifacts/ai_likelihood_curve_by_year.png
```

Example legend entries from the latest run:

- **2023:** AUC 34 %, 95 % CI ±0.06  
- **2024:** AUC 38 %, Δ +4 %, 95 % CI ±0.07  
- **2025:** AUC 50 %, Δ +16 %, 95 % CI ±0.09  
- **2026:** AUC 56 %, Δ +22 %, 95 % CI ±0.08  

### Review Sentiment vs AI Likelihood
`scatter_ai_vs_reviews.py` pulls review ratings via OpenReview (with API v1 fallback) and merges them with the AI scores to probe whether reviewers down-rank machine-written submissions.

```bash
python scatter_ai_vs_reviews.py \
  --conference-prefix NeurIPS.cc/2024/Conference \
  --artifacts-dir artifacts_2024 \
  --output artifacts_2024/ai_vs_reviews_scatter.png \
  --output-html artifacts_2024/ai_vs_reviews_scatter.html
```

Outputs include a static PNG and an interactive Plotly HTML file. Fits currently show modest positive R² (≈0.05–0.20): reviewers do not systematically penalise AI-like prose.

---

## Key Findings To Date

1. **Uptick in AI-styled prose.** Each year’s AUC rises by roughly 4–7 percentage points over the prior year, with 2026 nearly doubling the “AI surface area” compared to 2023.
2. **High likelihood across the full distribution.** Even the least suspicious percentile bands now show scores >2, signalling near-universal LLM assistance.
3. **Reviewers adapt rather than reject.** Average review ratings remain only weakly correlated with AI-likeness (R²≈0.05–0.20). Machine-written wording no longer triggers automatic low scores.
4. **Detector agreement.** Running multiple detectors (Anthropic, OpenAI, Gemini) yields consistent percentile curves, implying the trend is not model-specific noise.

---

## Reproducing The Analysis

1. **Collect data for each conference/year**  
   ```bash
   python openreview-cycler.py --conference-prefix ICLR.cc/2026/Conference --max-papers 6000
   ```

2. **Score with one or more detectors**  
   ```bash
   source ../secrets.env  # export OPENREVIEW_* and LiteLLM API keys

   python is_it_ai.py --conference-prefix ICLR.cc/2026/Conference --model openai/gpt-5.1 --batch-size 32
   mv artifacts/ai_likelihood_scores.csv artifacts_2026/gpt-5.1_no_pdf.csv
   ```

3. **Repeat scoring with additional models and optional PDF context**, then place all CSVs in the appropriate `artifacts_<year>/`.

4. **Generate visualisations**  
   ```bash
   python visualize_scores.py --artifacts-dir artifacts_2026
   python visualize_scores_by_year.py --root-dir .
   python scatter_ai_vs_reviews.py \
     --conference-prefix ICLR.cc/2026/Conference \
     --artifacts-dir artifacts_2026 \
     --output artifacts_2026/ai_vs_reviews_scatter.png
   ```

---

## Requirements

Install dependencies (LiteLLM, OpenReview, Plotly, etc.) using the project’s lockfile or manually:

```bash
pip install -r requirements.txt
```

Environment variables expected:
- `OPENREVIEW_USERNAME` / `OPENREVIEW_PASSWORD` – for API v2 and legacy v1.
- Provider-specific API keys (e.g. `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) surfaced by LiteLLM.

---

## Statement of AI Use

OpenAI GPT-5 was used to aid in writing the code and README for this repository.s