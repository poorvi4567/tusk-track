# Conflict Prediction Diagnostic Test Suite

This directory contains standalone diagnostic test scripts designed to audit the XGBoost conflict prediction model (`conflict_predictor.py`) for overfitting, data leakage, and memorization.

---

## Diagnostic Test Files

### 1. `test_train_vs_val.py` — Train vs. Validation Performance Gap
Compares model metrics (ROC-AUC, PR-AUC, F1-Score, Accuracy) on training folds versus out-of-fold validation sets to check if XGBoost trees are over-fitting/memorizing training samples.

```bash
python3 diagnostics/test_train_vs_val.py
```

### 2. `test_group_kfold.py` — Unseen Herd Generalization (`GroupKFold`)
Evaluates model performance when data is grouped by `elephant_id`, ensuring no elephant herd appears in both training and test folds simultaneously.

```bash
python3 diagnostics/test_group_kfold.py
```

### 3. `test_temporal_split.py` — Chronological Time Split Validation
Splits the dataset strictly by date (training on historical years $\le 2022$, testing on future years $\ge 2023$) to measure model performance under real-world forecasting conditions.

```bash
python3 diagnostics/test_temporal_split.py
```

### 4. `test_leak_free_ablation.py` — Target Encoding & Feature Leakage Audit
Evaluates performance when target encodings are calculated strictly inside training folds (in-fold target encoding) and measures the impact of removing target-derived features (`is_high_risk_herd`).

```bash
python3 diagnostics/test_leak_free_ablation.py
```

---

## How to Run the Complete Diagnostic Suite

Run all 4 diagnostic tests sequentially with a single command:

```bash
python3 diagnostics/run_all_diagnostics.py
```
