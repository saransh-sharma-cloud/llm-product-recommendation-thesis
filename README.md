# LLM-Enhanced Personalised Product Recommendation (Cold-Start)

Code, data and results for the MSc thesis *An LLM-Enhanced Personalised Product Recommendation System for E-commerce Using Semantic Search and Intent Extraction* (Saransh Sharma, Liverpool John Moores University / upGrad, 2026).

**Pipeline:** natural-language query → Gemini intent extraction (JSON) → Sentence-BERT (all-MiniLM-L6-v2) embedding fused with intent text → FAISS HNSW retrieval (top 100) → re-ranking by category and budget → LLM explanations.

**Systems compared:** Popularity, BM25, Dense, Dense+Intent, Full, Full−Budget, Full−Category.

**Dataset:** [milistu/AMAZON-Products-2023](https://huggingface.co/datasets/milistu/AMAZON-Products-2023), 20,000-product subset (10 categories × 2,000).

## Files

All files are in the top folder of this repository.

| Files | Contents |
|---|---|
| `LLM_RecSys_Experiment_v4.ipynb` | Full experiment: data preparation, indexing, query generation, intent extraction, retrieval and re-ranking |
| `LLM_RecSys_Export_v5.ipynb` | Runs the pipeline and exports the pooled judging tasks |
| `LLM_RecSys_Explanations_v6.ipynb` | Explanation generation and rating study (RQ4), live intent-latency probe |
| `llm_recsys_*.py` | The same code as plain Python (py:percent) files |
| `queries.csv`, `intents.jsonl`, `runs.json`, `qrels.json`, `judge_products.csv`, `dataset_stats.json` | Queries, extracted intents, system runs, relevance labels, judged products, dataset statistics |
| `analyze.py` | Computes every metric, test, table and figure in Chapter 5 from the data files |
| `*.csv`, `judge_*.json`, `fig_*.png` | Result tables and figures |
| `LLM_RecSys_Explanations_v7.ipynb`, `llm_recsys_explanations_v7.py` | Final explanation run (RQ4), also exports the re-ranking candidates |
| `explanations.csv`, `explanation_summary.json`, `intent_latency_live.json`, `run_info_explanations.json` | RQ4 explanations and ratings, live LLM latency, models used |
| `LLM_RecSys_EDA.ipynb`, `llm_recsys_eda.py`, `eda_stats.json`, `eda_category_table.csv`, `fig_eda_*.png` | Exploratory data analysis of the catalogue (thesis Section 4.4) |
| `candidates.json`, `sensitivity.py`, `sensitivity.csv`, `fig_sensitivity.png` | Top-100 candidates per query and the re-ranking weight sensitivity analysis (thesis Section 4.13) |

## Reproduce

1. Open a notebook in Google Colab, add `GEMINI_API_KEY` to Colab Secrets (never paste a key into code), and choose Run all. Outputs are cached on Google Drive.
2. To recompute the results from the saved data: `pip install -r requirements.txt` then `python analyze.py`.

`DRY_RUN=1 python llm_recsys_experiment.py` runs an offline smoke test with a stub LLM.

## Note on relevance labels

Relevance labels (0/1/2) were produced by Claude (Anthropic) acting as an LLM assessor on blind, shuffled pools, after the Gemini free-tier quota ran out. See thesis Sections 3.4 and 6.3.
