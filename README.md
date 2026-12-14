# Behavioral Credit Risk Scorecard & Portfolio Stress Testing

An end-to-end, reproducible Python & Excel credit risk modeling pipeline that builds, validates, benchmarks, and stress-tests an interpretable **Weight of Evidence (WoE) Logistic Regression behavioral credit scorecard** on **30,000 credit card accounts** (UCI *Default of Credit Card Clients* dataset).

Designed to reflect banking risk management standards (**Basel II/III IRB & QRRE**, **IFRS 9** Expected Credit Loss concepts, and transparent point-table governance).

---

## Key Results (Holdout Test Set, n = 9,000)

| Model | Test AUC | Test Gini | Test KS (%) | Brier Score | BSS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `PAY_1`-Only WoE Logit (Baseline) | 0.7002 | 0.4005 | 35.99% | 0.1430 | 0.1701 |
| Raw-Feature $L_2$ Logistic Regression (21 vars) | 0.7259 | 0.4517 | 39.57% | 0.1453 | 0.1564 |
| **WoE Behavioral Scorecard (11 vars, MLE)** | **0.7619** | **0.5239** | **39.76%** | **0.1390** | **0.1930** |
| `HistGradientBoosting` (21 vars, Benchmark) | 0.7769 | 0.5538 | 42.18% | 0.1362 | 0.2097 |

- **Strong Risk Separation & Interpretability:** The 11-variable WoE scorecard beats raw-feature Logistic Regression by **+0.036 AUC** and trails black-box Gradient Boosting by only **0.015 AUC**, while preserving a simple additive integer point table (`Basepoints = 551`, `PDO = 20`, `600 pts @ 1:19 odds`).
- **Probability Calibration:** Portfolio mean predicted PD (**21.99%**) closely matches the observed holdout default rate (**22.12%**), audited via decile calibration, Cox calibration slope/intercept, Hosmer–Lemeshow testing, and 1,000-resample bootstrapping.
- **Portfolio Stress Sensitivity & Tail Loss (Vasicek / ASRF):**
  - Under EAD-normalized weighted-bootstrap mix deterioration (fixed NT$ 461.73M EAD, static 85% LGD, fragile-account weight $w = 3.0$), **Expected Loss (`PD × LGD × EAD`)** increases by **+15.72%**.
  - Under a **100,000-path One-Factor Vasicek simulation** using the Basel II QRRE asset correlation ($\rho = 0.04$), simulated **Unexpected Tail Losses (`UL = VaR − EL`)** add **9.9% to 13.9% of EAD** above expected loss.
- **Actionable Risk Tiers:** Candidate score cutoffs (`550` / `520`) isolate a high-risk **Red watchlist tier** representing **13.3% of accounts** with a **63.3% observed default rate**.

---

## Pipeline Overview

![Pipeline Roadmap](outputs/figures_en/fig0_pipeline_roadmap.png)

1. **Data Audit & Leakage Prevention:** Stratified 70/30 split ($21,000$ train / $9,000$ holdout, `random_state = 42`); all bin edges, WoE values, IV thresholds, VIF/p-value pruning, and scaling constants are fitted strictly on the training set (plus leakage-free inside-fold 5-fold CV).
2. **Feature Engineering & WoE/IV Screening:** Engineered `UTIL_RATIO` and `MAX_DLQ`; applied domain-aligned + entropy-based decision-tree binning ($\ge 5\%$ bin share) with Laplace smoothing (`+0.5`), filtering $\text{IV} \ge 0.02$, $\text{VIF} < 5$, $\beta_j > 0$, and $p < 0.05$.
3. **Scorecard Calibration & Excel Export:** Maximum Likelihood Logistic Regression (`statsmodels`) scaled into an auditable point table exported to [`outputs/credit_scorecard.xlsx`](outputs/credit_scorecard.xlsx).
4. **Validation & Stress Testing:** ROC/AUC, Gini, KS, 1,000-resample bootstrap confidence intervals, decile calibration, EAD-normalized mix-shift sensitivity, and 100,000-path One-Factor Vasicek tail-risk simulation.

---

## Visual Highlights

### Information Value (IV) Feature Ranking
![IV Ranking](outputs/figures_en/fig2_iv_ranking.png)

### Validation & Calibration (ROC, KS, Deciles)
![Validation and Calibration](outputs/figures_en/fig5_validation_calibration.png)

### Portfolio Stress Testing & Vasicek Tail-Loss Distribution
![Stress Testing and Vasicek](outputs/figures_en/fig7_stress_testing_vasicek.png)

---

## Repository Structure

```text
├── main.py                                  # Single-source-of-truth execution script
├── Scorecard.py                             # Core binning, WoE/IV, MLE scorecard, validation & Vasicek module
├── requirements.txt                         # Python dependencies
├── data/
│   └── default of credit card clients.xls   # UCI Credit Card Default dataset (N = 30,000)
└── outputs/
    ├── credit_scorecard.xlsx                # Auditable Excel scorecard, econometric table & sample scores
    ├── credit_scorecard_rules.csv           # Additive point lookup table
    ├── benchmark_comparison.csv             # Model comparison metrics
    ├── model_estimation_table.csv           # MLE coefficients, SEs, Wald z, p-values, VIF
    ├── calibration_deciles.csv              # Predicted vs. observed PD by decile
    ├── cutoff_analysis.csv                  # Candidate risk tier thresholds
    ├── stress_sensitivity_weighted_bootstrap.csv
    └── figures_en/                          # Publication-ready PNG charts
```

---

## How to Run

```bash
pip install -r requirements.txt
python main.py
```

---

## Author

**Nguyễn Đức Quang** — Actuarial Science, National Economics University (NEU)  
[GitHub](https://github.com/quangngduc) · [LinkedIn](https://www.linkedin.com/in/nguy%E1%BB%85n-%C4%91%E1%BB%A9c-quang-947965182)
