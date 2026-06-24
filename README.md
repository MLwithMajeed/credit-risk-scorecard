# Credit Risk Scorecard: Home Credit Default Risk

An end-to-end credit scoring pipeline built the way credit risk teams actually build them, not as a generic binary classifier. The goal is to estimate an applicant's probability of default (PD) and turn it into an interpretable, points-based scorecard that a lender could defend to a regulator.

The project runs the full 14-step credit modelling pipeline on the [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk) dataset, joining three source tables (application, credit bureau, and previous applications) into a single applicant-level feature base.

## Why this is credit risk, not just classification

A generic classifier would load one table, throw a model at it, and report accuracy. This project does the things that separate a real credit pipeline from that:

- **Weight of Evidence (WoE) and Information Value (IV)** for binning and feature selection, so every variable lands on the same log-odds scale and missing values get their own risk weight instead of being imputed away.
- **Calibration treated as a first-class metric.** The champion is fit without class rebalancing, because a scorecard's PD has to match the real default rate for pricing and IFRS 9 provisioning. Rebalancing was tested and rejected: it left ranking power unchanged while inflating predicted PDs far above the true base rate.
- **Gini, KS, and PSI** instead of accuracy, which is meaningless at an 8% default rate.
- **A points-based scorecard** scaled with the standard PDO (points to double the odds) convention, so any decision decomposes into "base score plus or minus points per feature."
- **Fairness testing** with the four-fifths rule on a protected attribute.

## The two models

The project trains a champion and a challenger and compares them:

| Model | Method | Role |
|-------|--------|------|
| Champion | WoE binning + Logistic Regression (via `optbinning`'s `Scorecard`) | Interpretable, regulator-ready, calibrated PDs |
| Challenger | LightGBM + SHAP | Performance benchmark with explainability parity |

## The 14 steps

1. Business and regulatory framing
2. Target definition (interrogating the pre-built `TARGET` rather than trusting it blindly)
3. Data assembly across application, bureau, and previous-application tables
4. Train/test split (stratified, with the out-of-time limitation documented honestly)
5. Conservative cleaning (missingness left intact because it is predictive)
6. WoE, IV, and feature selection
7. Imbalance handled the credit way (no synthetic oversampling)
8. Champion vs challenger model fit
9. Reject inference (explained, and scoped out honestly since this dataset has no rejected applicants)
10. Evaluation: Gini, KS, calibration
11. Scorecard scaling into points
12. Cutoff and strategy (approval rate vs bad rate trade-off)
13. Documentation, validation, and fairness
14. Deployment monitoring with PSI

## Two honest limitations

Both are stated in the notebook rather than hidden, because a credit model document is expected to call out its own weaknesses:

- **No true out-of-time split.** The `application_train` table has no absolute application date, only days relative to each applicant's own application, so there is no shared calendar to order people on. The split is stratified random, and PSI in step 14 uses the held-out test set as a proxy incoming population. On a dataset with real origination dates, you would split on time.
- **No reject inference.** The file contains only funded loans with observed outcomes, so there is no rejected-applicant population to infer behaviour for. In production with a real accept/reject log, this step is mandatory.

## Getting the data

The data is not in this repo (it is large, and Kaggle's competition rules cover redistribution). To run the notebook:

1. Accept the rules on the [Home Credit Default Risk data page](https://www.kaggle.com/c/home-credit-default-risk/data).
2. Download and unzip the files.
3. Put these five CSVs in a `data/` folder at the repo root: `application_train.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `application_test.csv`.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook risk.ipynb
```

Then run the cells top to bottom.

## Results

Run the notebook on the full dataset and record the test-set metrics here:

| Model | Gini | KS | Calibration |
|-------|------|----|-----|
| Champion (scorecard) | 0.501 | 0.378 | well-calibrated |
| Challenger (LightGBM) | 0.525 | 0.392 | runs hot (weighted) |

## Possible extensions

- Add the three behavioural tables (`installments_payments`, `POS_CASH_balance`, `credit_card_balance`).
- Run a genuine out-of-time split on a dataset that has origination dates.
- Apply reject inference using a real accept/reject log.
