# 5G Campus Network — Latency Violation Prediction

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://5g-latency-violation-prediction.streamlit.app/)

**Try it:** <https://5g-latency-violation-prediction.streamlit.app/> — replay real moments or build your own what-if scenario and get an instant latency-violation prediction. See [Interactive Dashboard](#interactive-dashboard).

## Abstract

This project implements and compares two approaches to proactive 5G latency violation prediction on a synthetic campus testbed:

1. **Sequential deep learning models** (`LSTM` and `TCN`) that learn temporal degradation patterns from raw 10-minute telemetry windows.
2. **Random Forest baseline** that encodes equivalent historical information via explicit lag and rolling features.

A stacking meta-model combines all three base learners. The comparison directly addresses whether automatic temporal pattern learning outperforms explicit temporal feature engineering for this problem. All models are evaluated on chronologically held-out test periods using ROC-AUC, PR-AUC, F1, and MCC.

---

## Research Question

Does modeling 5G network telemetry as temporal sequences using LSTM and TCN with a 10-minute lookback window improve latency violation prediction over a Random Forest that encodes the same historical context via hand-crafted lag and rolling features?

---

## Dataset

### Source

Synthetic generation — the srsRAN testbed was configured for real data collection, but hardware constraints prevented successful deployment. Statistical distributions are calibrated against:

- UCC/MISL 5G KPI dataset (Raca et al., ACM MMSys 2020)
- 5G3E emulation dataset (Phung et al., 6GNet 2022)

### Structure

- **Rows:** 201,600
- **Sampling interval:** 30 seconds
- **Duration:** 14 days (2026-03-14 to 2026-03-27)
- **Nodes:** 5 heterogeneous campus devices

### Nodes and Characteristics

| Node | Type | Behavioral Characteristic |
|---|---|---|
| WiFi_Router | Router | Central bottleneck; congestion source for all other nodes |
| Phone_A | Phone | Bursty; high variance; idle at night |
| Phone_B | Phone | Similar to Phone_A; lower baseline throughput |
| Camera_5G | Camera | Steady continuous stream; most sensitive to cascade congestion |
| Laptop | Laptop | High throughput on weekday working hours only |

### Temporal Patterns

- **Violation clusters:** 09:00–11:00 and 18:00–21:00 (rush-hour congestion)
- **Router cascade:** Congestion cascades to dependent nodes when router congestion exceeds 0.52
- **Buildup time:** Congestion builds gradually over 5–10 minutes before most violations — the primary signal for LSTM/TCN to learn
- **Violation rate:** 19.28% (imbalanced binary classification)

### Target Variable

```python
latency_violation[t] = 1 if mean(end_to_end_latency[t+1:t+11]) > 50 ms
```

This forward-looking definition ensures that `end_to_end_latency` at time `t` is a legitimate input feature rather than a leakage source.

---

## Methodology

### Pre-processing Pipeline

- All fitting operations (`StandardScaler`, `SelectKBest`) are performed exclusively on training data.
- Validation and test splits are transformed without refitting.
- Train/val/test split is chronological: **70% / 15% / 15%**.
- Random shuffling is not applied at any stage to preserve temporal integrity.

### Feature Engineering

Three categories of temporal features are computed per node with `shift(1)` applied before all rolling operations to prevent lookahead leakage.

#### Rolling Statistics

Mean and standard deviation over:

- **Short windows:** 5-step (2.5 min)
- **Long windows:** 20-step (10 min)

Features: `throughput`, `network_congestion`, `end_to_end_latency`.

Standard deviation captures network jitter — a stability indicator not represented by mean alone.

#### Lag Features

Direct past values at:

- `t - 1`
- `t - 2`
- `t - 5`

Features: `end_to_end_latency`, `network_congestion`, `throughput`.

These provide Random Forest with explicit historical context equivalent to what LSTM learns implicitly through recurrent state.

#### Congestion Trend

```python
network_congestion[t] - network_congestion[t-10]
```

The rate of congestion change over the preceding 5 minutes. This encodes the gradual buildup signal that precedes most violations.

#### Missing Data Handling

- **Method:** `ffill` (forward fill)
- **Rationale:** Semantically correct for telemetry — the last known measurement is the best estimate when new data is unavailable.
- **Not used:** `bfill` would introduce lookahead bias.

### Feature Selection

**Method:** `SelectKBest` with `mutual_info_classif`

- **Selection:** 18 most informative features from the engineered set.
- **Why mutual information?** Captures nonlinear dependencies, appropriate for both sequential and tree-based models.
- **Fitting:** Selector is fitted on training data only; the same transformation is applied to validation and test sets without refitting.
- **Leakage prevention:** Selector decisions are not influenced by held-out target labels.

### Distribution Analysis

Kolmogorov–Smirnov (KS) tests compare train and test feature distributions.

- **Finding:** All 18 selected features show statistically significant distribution shift (p < 0.0001).
- **Implication:** Chronological split creates realistic train-test heterogeneity.
- **Limitation:** Distribution shift partially explains the generalization gap and is reported as an honest limitation.

### Scaling

- `StandardScaler` normalizes all features to zero mean and unit variance.
- Fitted on training data only.
- Light Gaussian noise (`σ = 0.08`) is added to training features as regularization.
- Noise is not applied to validation or test sets.

### Exploratory Data Analysis

- Violations are not randomly distributed.
- Clear clustering at predictable hours of day.
- Strong temporal congestion patterns across nodes.
- **Insight:** A single 30-second snapshot cannot detect whether congestion has been rising for several minutes → supports sequential models.

### Router Cascade Effect

Critical insight: Router congestion spikes are followed by increased camera latency. This inter-node temporal dependency requires:

- Sequence building per node.
- Sequences must not cross node boundaries.

### Correlation vs Leakage

- Pearson correlation captures only linear relationships.
- Mutual information captures nonlinear dependencies and is model-agnostic.
- Being highly predictive is not the same as being leakage.
- **Target definition:** Uses future latency values (`t+1` to `t+10`), so current `end_to_end_latency` and `network_congestion` at time `t` are legitimate real-time inputs.
- **Excluded features:** `timestamp`, `latency_violation`, `node_id`, `node_type`.

### PCA Visualization

PCA is used for visualization only:

- Shows violation and normal classes in partially separable 2D principal component space.
- Not applied as preprocessing before any model:
  - Before LSTM: would destroy temporal structure.
  - Before Random Forest: would lose interpretability for SHAP analysis.

### Sequence Building for Sequential Models

- **Sequence length:** `SEQ_LEN = 20` (10-minute lookback)
- **Per-node basis:** Prevents cross-node contamination.
- **Valid histories only:** Sequential models observe only valid temporal histories for each node.

---

## Models and Architecture

### LSTM (Long Short-Term Memory)

- Input: sequences of shape `(20, 18)` — 20 timesteps × 18 features.
- Architecture:
  - 2-layer LSTM with `hidden_dim=64`
  - BatchNorm1d
  - Dropout(0.25)
  - Linear layer `(64 → 1)`

**Why LSTM?** The gating mechanism selectively retains information across the 10-minute window, making LSTM suited to detecting sustained congestion trends that accumulate over multiple timesteps.

### TCN (Temporal Convolutional Network)

- Input: same sequence shape as LSTM.
- Architecture:
  - 3 TCN blocks with dilations 1, 2, 4
  - Channels=32
  - Causal convolution
  - Residual connections
  - Dropout(0.25)

**Why these dilations?**
- Dilation 1: recent patterns (last 30s)
- Dilation 2: medium-range patterns (last 2 min)
- Dilation 4: longer-range patterns (last 5 min)

**Key advantage:** Fully parallelizable and faster to train than sequential recurrent models.

### Random Forest (Classical Baseline)

- Input: 18 flat features (unscaled; tree-based models are invariant to scaling).
- Hyperparameter tuning via Optuna with Bayesian search.
- Class balancing via `class_weight='balanced'`.

**Role in study:** The baseline receives the same historical context as LSTM/TCN through lag and rolling features, allowing a direct comparison between explicit temporal feature encoding and automatic temporal pattern learning.

### Stacking Ensemble

- Meta-model: `LogisticRegression`
- Input: validation-set probability predictions from all three base models:

  ```text
  [P_LSTM, P_TCN, P_RF] → violation probability
  ```

- Training is performed on validation predictions to prevent the meta-model from learning base-model training biases.

---

## Training Configuration

| Parameter | LSTM | TCN | Random Forest |
|---|---|---|---|
| Optimizer | Adam (lr=5e-4) | Adam (lr=5e-4) | — |
| Loss Function | `BCEWithLogitsLoss(pos_weight)` | `BCEWithLogitsLoss(pos_weight)` | `class_weight='balanced'` |
| Max Epochs | 100 | 100 | — |
| Early Stopping | patience=15 | patience=15 | — |
| LR Scheduler | `ReduceLROnPlateau` | `ReduceLROnPlateau` | — |
| Gradient Clipping | norm=1.0 | norm=1.0 | — |
| Batch Size | 256 | 256 | — |
| Sequence Length | 20 (10 min) | 20 (10 min) | — |
| Hyperparameter Tuning | Literature defaults | Literature defaults | Optuna TPE, 25 trials |

---

## Evaluation Protocol

Models are evaluated on the chronologically held-out test period using:

- `ROC-AUC`
- `PR-AUC`
- `F1`
- `MCC`

Additional rigor includes:

- Bootstrapped 95% confidence intervals
- McNemar paired significance tests
- Expected calibration error (ECE) and reliability diagrams
- Detection error tradeoff (DET) curves

### Threshold Optimization

- Default threshold (`0.50`) assumes equal costs.
- Optimal threshold is selected from validation PR curve.
- The notebook's final run selects an ensemble threshold of `0.819`; the dashboard's own quick-trained ensemble selects `0.572` (threshold is re-derived on validation data for every training run).
- A small F1 improvement over 0.50 implies the models produce confident, bimodal probability distributions.

---

## Results Summary

Test-set results (threshold 0.50) from the notebook run (`5g-prediction-IEEE.ipynb`):

| Model              | Accuracy | Precision | Recall | F1     | ROC-AUC | PR-AUC | MCC    |
| ------------------ | -------- | --------- | ------ | ------ | ------- | ------ | ------ |
| LSTM               | 0.9744   | 0.7347    | 0.7119 | 0.7231 | 0.9604  | 0.7600 | 0.7098 |
| TCN                | 0.9718   | 0.6721    | 0.7818 | 0.7228 | 0.9684  | 0.7852 | 0.7103 |
| Random Forest      | 0.9247   | 0.0839    | 0.0607 | 0.0705 | 0.6693  | 0.0781 | 0.0327 |
| Ensemble           | 0.9742   | 0.7141    | 0.7514 | 0.7323 | 0.9678  | 0.7888 | 0.7190 |

Results of the models bundled with the dashboard (`artifacts/`, trained by `python core.py`, same chronological 15 % test split, 30,145 windows):

| Model                | Accuracy | Precision | Recall | F1     | ROC-AUC | PR-AUC | MCC    |
| -------------------- | -------- | --------- | ------ | ------ | ------- | ------ | ------ |
| LSTM                 | 0.9790   | 0.7622    | 0.8037 | 0.7824 | 0.9837  | 0.8372 | 0.7717 |
| TCN                  | 0.9781   | 0.7225    | 0.8658 | 0.7877 | 0.9865  | 0.8648 | 0.7797 |
| Random Forest        | 0.9749   | 0.7150    | 0.7726 | 0.7427 | 0.9796  | 0.8035 | 0.7301 |
| Ensemble             | 0.9804   | 0.8166    | 0.7514 | 0.7826 | 0.9856  | 0.8599 | 0.7731 |
| Ensemble (tuned thr) | 0.9804   | 0.8304    | 0.7331 | 0.7787 | 0.9856  | 0.8599 | 0.7701 |

> The two tables come from different training runs and are not directly comparable. Notably, the dashboard's Random Forest (300 trees, depth 14, no Optuna) scores far higher than the notebook's tuned one, so the sequence models' advantage over the Random Forest is much smaller in the dashboard run. The qualitative finding below should therefore be read against the notebook's setup.

### Key Findings

- Sequential models outperform classical baseline, demonstrating that automatic temporal pattern learning captures gradual congestion buildup more effectively than explicit engineered features.
- LSTM and TCN are comparable; both benefit from the per-node sequence representation.
- Random Forest remains a useful calibrated baseline with strong precision and interpretability.
- The stacking meta-model leverages complementary strengths from sequential and tree-based learners.

---

## Interactive Dashboard

**Live:** <https://5g-latency-violation-prediction.streamlit.app/>

A Streamlit app that answers one question: *will this device breach 50 ms latency in the next 5 minutes?*

| Tab | What you can do |
|---|---|
| **Predict → Replay a real moment** | Pick a device and a moment from the unseen test period (or jump to a random normal / violation moment). The models see only the previous 10 minutes; the app then reveals what actually happened. |
| **Predict → What-if simulator** | Set latency, device and router congestion, throughput, bandwidth and hour of day, and choose how the last 10 minutes evolved (steady, building up, sudden spike, recovering). The app synthesises the history and predicts. |
| **Explore data** | Violation rate by hour and by device, plus latency over any day with violations highlighted. |
| **Models & method** | Test-set metrics, ROC curves, Random Forest feature importance, stacker weights, and the notebook's reported results. |

Each prediction shows the ensemble risk gauge, a plain-language verdict, and the individual LSTM / TCN / Random Forest probabilities.

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The trained models are included in `artifacts/`. If they are missing, the app trains them on first launch (a few minutes); you can also run `python core.py` to retrain.

### Dashboard files

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI |
| `core.py` | Feature engineering, LSTM / TCN / Random Forest / stacker, training (`python core.py`) and inference |
| `artifacts/` | Trained dashboard models (`lstm.pt`, `tcn.pt`, `sk.joblib`) and `info.json` (metrics, threshold) |
| `requirements.txt` | Dependencies (CPU-only PyTorch) |

### Differences from the notebook

The dashboard reproduces the same 18 consensus features, 20-step (10-minute) per-node sequences, chronological 70 / 15 / 15 split, and LSTM + TCN + Random Forest → logistic-regression stack. To keep first-run training fast it uses a lighter schedule: Adam `lr=2e-3`, batch 512, up to 12 epochs with early stopping (patience 3), a fixed Random Forest (no Optuna), and no training-time noise injection. The notebook remains the reference for the full study.

---

## Limitations

- Synthetic dataset: real-world deployment requires calibration against live operator data.
- Distribution shift: all selected features show significant train/test distribution shift due to chronological split.
- Small scale: only 5 nodes; real campus deployments would involve many more endpoints.
- No drift detection or online retraining mechanism is implemented.

---

## Future Work

- Collect real 5G campus data or calibrate against TRAI QoS metrics.
- Add explicit cross-node features to model router cascade even more directly.
- Replace integer time encodings with sine/cosine representations for hour/day cyclicality.
- Evaluate transformer-based sequence models over the 10-minute window.
- Prepare edge deployment via ONNX export and quantization.
- Add online learning for model adaptation to topology and traffic drift.

---

## Reproducibility

| Artifact | Description |
|---|---|
| `5g_campus_dataset.csv` | Synthetic dataset used for training and evaluation |
| `5g-prediction-IEEE.ipynb` | Full study: EDA, feature selection, training, evaluation |
| `models/lstm_model.pt` | Notebook-trained LSTM weights |
| `models/tcn_model.pt` | Notebook-trained TCN weights |
| `models/rf_model.pkl` | Notebook-trained Random Forest model |
| `models/meta_model.pkl` | Notebook-trained stacking meta-model |
| `models/scaler.pkl` | Fitted feature scaler |
| `models/selector.pkl` | Fitted feature selector |
| `models/realtime_predict.py` | Real-time prediction script for the notebook models |
| `app.py`, `core.py`, `artifacts/` | Streamlit dashboard and its quick-trained models (see [Interactive Dashboard](#interactive-dashboard)) |

### Seeds

All random seeds are fixed for reproducibility:

```python
SEED = 42
```

Applied to: Python, NumPy, PyTorch, and Optuna.
