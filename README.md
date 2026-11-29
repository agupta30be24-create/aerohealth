# AeroHealth

**Explainable Deep Learning for Aircraft Engine Failure Prediction and Remaining Useful Life (RUL) Estimation**

Predicts how many flight cycles a turbofan engine has left before failure from multivariate sensor time series, converts that into a calibrated failure risk, and explains each prediction with SHAP.

**Website:** https://agupta30be24-create.github.io/aerohealth/ (landing page + 3D fleet monitor; uploading your own file needs the local server, see below)

## Dataset
NASA C-MAPSS turbofan engine degradation simulation. This project uses only **FD001**: one flight condition, one fault mode (HPC degradation), 100 training engines run until failure and 100 test engines cut off before failure (their true RUL is in `RUL_FD001.txt`). C-MAPSS also has FD002 to FD004 (more flight conditions, a second fault mode); they are not used here.
Download: https://www.kaggle.com/datasets/palbha/cmapss-jet-engine-simulated-data

The raw `.txt` files are included in `data/raw/`. If you download them yourself, place them there.
Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008 (PDF in `data/raw/`). Sensor names used in the dashboard come from its Table 2.

## Pipeline
Sensor data → preprocessing → 30-cycle sliding windows → model → RUL → **failure risk** → **SHAP explanation** → dashboard.

Models compared: Random Forest, XGBoost, LSTM, GRU, 1D-CNN.
Metrics: RMSE and the NASA asymmetric scoring function (late predictions penalised more than early ones).

## Project structure
```
aerohealth/
├── data/
│   ├── raw/                  # C-MAPSS files
│   └── processed/            # fd001_windows.npz, written by notebook 01
├── notebooks/
│   ├── 01_eda.ipynb          # EDA + FD001 preprocessing -> fd001_windows.npz
│   ├── 02_baselines.ipynb    # Random Forest, XGBoost (5 seeds)
│   ├── 03_deep_models.ipynb  # LSTM, GRU, 1D-CNN (5 seeds)
│   ├── 04_shap.ipynb         # SHAP explanations for XGBoost (FD001)
│   └── 05_failure_risk.ipynb # RUL -> calibrated failure probability -> risk level (FD001)
├── src/
│   ├── aerohealth.py         # shared code: features, XGBoost, calibration, risk levels, reading uploads
│   └── export_frontend.py    # exports the FD001 test fleet to web/data/FD001.json for the 3D website
├── app/dashboard.py          # Streamlit dashboard (benchmark fleet + upload your own data)
├── app/server.py             # 3D website server: serves web/ and analyses uploads (stdlib only)
├── examples/                 # example upload file (5 real NASA FD001 test engines)
├── web/                      # website: landing page (index.html) + 3D monitor (monitor.html, main.js, data/FD001.json)
├── results/                  # metric tables (.csv) and plots (.png)
└── requirements.txt          # pinned versions
```

## Setup
Requires Python 3.13. Package versions are pinned in `requirements.txt` so every machine gets identical results (unpinned XGBoost versions gave different test RMSE: 13.72 vs 14.09).

**With conda (macOS / Linux):**
```
git clone https://github.com/agupta30be24-create/aerohealth.git
cd aerohealth
conda create -n aerohealth python=3.13 -y
conda activate aerohealth
pip install -r requirements.txt
```

**With venv on Windows (e.g. VS Code):**
```
git clone https://github.com/agupta30be24-create/aerohealth.git
cd aerohealth
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
(macOS/Linux venv: `source venv/bin/activate`.)

## How to reproduce
Run the notebooks in order from the `notebooks/` folder: 01 → 05. 01 builds `fd001_windows.npz`, which 02 to 05 and the apps load.

Dashboard (from the repo root):
```
streamlit run app/dashboard.py
```

## Preprocessing
**FD001** (`01_eda`):
- Dropped 6 constant sensors (s1, s5, s10, s16, s18, s19), leaving 15 features
- RUL capped at 125
- Train/validation split by engine (80/20), never by row
- MinMax scaling fitted on training engines only
- Sliding windows of 30 cycles
- Test: one window per engine (its last 30 cycles)

**Uploads in the apps** (`src/aerohealth.py`): `fit_scaler()` fits the same MinMax scaler on the same 80 training engines, and `last_windows()` takes each engine's last 30 cycles. Uploading NASA's `test_FD001.txt` therefore gives exactly the notebook's test windows and predictions.

## Models
- **Random Forest and XGBoost** use 90 summary features per window (last value, mean, std, min, max and slope of each of the 15 sensors), because trees cannot read sequences.
- **LSTM, GRU and 1D-CNN** read the raw 30 x 15 window. They use Adam (lr 1e-3), batch size 256, gradient clipping and early stopping on validation RMSE.
- **Deep models are trained on RUL / 125** and the output is multiplied back. Without this the LSTM got stuck predicting the average (validation RMSE about 41.7) and learned nothing. Do not remove the scaling.
- No hyperparameter tuning has been done.

## Results

### FD001: all models, 5 seeds (42, 1, 2, 3, 4), mean ± std
| Model | Val RMSE | Test RMSE | Test NASA score |
|---|---|---|---|
| **XGBoost** | 12.42 ± 0.06 | **13.89 ± 0.22** | **286 ± 10** |
| Random Forest | 12.82 ± 0.04 | 14.19 ± 0.07 | 325 ± 10 |
| GRU | 11.85 ± 0.26 | 14.81 ± 0.27 | 362 ± 37 |
| 1D-CNN | 11.93 ± 0.08 | 14.85 ± 0.27 | 362 ± 15 |
| LSTM | 12.01 ± 0.17 | 14.98 ± 0.27 | 381 ± 32 |

Per-seed results: `results/tree_runs.csv`, `results/deep_runs.csv`. Test RMSE and NASA score use the true (uncapped) RUL of the 100 test engines. Validation RMSE is on capped labels. Lower is better.

- On the FD001 test set the **tree models beat the deep models for every seed**. The gap (about 1 RMSE) is about 4x the seed-to-seed spread.
- The deep models have the best validation RMSE but the worst test RMSE. Their validation RMSE is the best epoch picked on the validation set, so it is optimistically biased (the tree models are evaluated once). Validation also covers every window of 20 engines, while test is one final window per engine. Compare models on test, not validation.
- Seeds measure training randomness only. With 100 test engines, a different test sample could change the gap, so this is a result **on this test set**, not a general claim that trees are better.

## Failure risk (`05_failure_risk`)
Predicted RUL is converted into **P(true RUL ≤ H)** with a logistic regression fitted on the **validation** engines (the test set is never used for fitting). This corrects the model's bias near failure: about two times in three it predicts **too late** there.

| Level | Rule |
|---|---|
| HIGH | P(fail within H) ≥ 0.5 |
| MEDIUM | P(fail within 2H) ≥ 0.5 |
| LOW | otherwise |

The only chosen numbers are **H = 30** and the cut-off **0.5**. The RUL thresholds are derived (FD001: HIGH if predicted RUL ≤ 31.6).
- **Why H = 30:** validation recall/precision stay about 0.9 for every H from 15 to 60 (`05`, Extra section), so 30 is feasible but the data does not single it out. It is chosen because it leaves 25 FD001 test engines to evaluate on (only 10 at H = 15), and because H is an operational parameter (warning time maintenance needs). It is exposed at the top of the notebook and in the dashboard.
- **Why 0.5:** "more likely than not". `05`, Extra section, shows the trade-off (for example, 0.3 raises recall from 0.93 to 0.96 but nearly doubles false alarms).

**FD001 test result:** 25 test engines truly fail within 30 cycles. 23 of them are rated HIGH and the other 2 MEDIUM, 23 of the 24 HIGH engines really fail within 30 cycles, and **no failing engine is rated LOW**.

## Explainability (`04_shap`)
SHAP TreeExplainer on XGBoost (exact for tree models, so base value + SHAP values = prediction for every engine).
- **FD001:** the top sensors are **s11 (Ps30)** and **s3 (T30)**, both measured at the **high-pressure compressor (HPC) outlet**, and FD001's only fault mode is HPC degradation. Trends over the window matter most (slope = 43% of importance, latest value only 1%).
- SHAP explains what the model uses, not physical causation. Correlated sensors can share importance.

## Dashboard (`app/dashboard.py`)
```
streamlit run app/dashboard.py        # then open http://localhost:8501
```
Two modes (sidebar → **Data → Source**):

**1. NASA FD001 test fleet.** Fleet overview (HIGH/MEDIUM/LOW counts and an engine table sorted by risk), engine detail (risk, probability, plain-English SHAP reasons, waterfall plot, sensor history), and a method/limitations tab. H and the probability cut-off can be changed live. True RUL is hidden unless "evaluation mode" is on, because it is unknown in real operation.

**2. Upload your own engine data.** Upload a sensor file and get the same predictions, risk levels and explanations for your engines, plus a CSV download.
- **Format:** one row per engine per cycle, 26 numeric columns in C-MAPSS order `engine, cycle, op1, op2, op3, s1 … s21`, separated by spaces or commas, header row optional. NASA's `test_FD001.txt` works as-is. Example: `examples/sample_engines_1condition.csv` (5 real FD001 test engines), also selectable in the app.
- **Nothing is fitted on uploaded data.** It is scaled with the training scaler and passed to the trained model.
- **A file is rejected** (with a message saying why) if it does not have 26 numeric columns, has duplicate engine/cycle pairs, has any row at a different flight condition (the FD001 model only knows op1 ≈ 0, op2 ≈ 0, op3 = 100; the other C-MAPSS conditions have op1 ≥ 10 or op3 = 60), or has an engine with fewer than 30 cycles (the model needs a 30-cycle window).

## 3D website (`web/`, Three.js)
```
python app/server.py                   # then open http://localhost:8765  (--port to change)
```
The **landing page** (`index.html`) explains what the project does, the key results, how it works, the risk levels and the data, with buttons into the monitor.

The **fleet monitor** (`monitor.html`) is a 3D view of the same results, styled like an engineering viewer (matte materials, soft shadows, no animation except a slowly turning fan):
- **Fleet chart:** each engine is placed on a polar chart where **distance from the centre = predicted remaining life**. Dashed rings mark the derived HIGH/MEDIUM cut-offs. Colour = risk level. Hover for details, click to select.
- **Engine model:** a turbofan (fan → LPC → HPC → combustor → HPT → LPT) where each part is tinted in proportion to the **sum of the SHAP values of the sensors located there** (red shortens predicted life, blue extends it, steel grey = little effect). "Inspect engine" moves the camera to it, "Exploded view" separates the parts. Click a part for its per-sensor breakdown.
- An on-screen **check** shows that model average + part contributions = the model's prediction (SHAP values add up exactly).
- **Evaluation mode:** shows the true RUL of the test engines and how many failing engines were caught.
- **Upload engine data:** drop a sensor file anywhere on the page. Same format and checks as the dashboard.

`app/server.py` (Python standard library only, localhost only) serves the page **and analyses uploads**. Uploads go through the same `build_payload()` as the NASA test fleet, so uploading NASA's `test_FD001.txt` returns exactly the benchmark results. The test fleet alone also works from any static server (`python -m http.server 8765 -d web`), but uploads need `app/server.py`. `cd src && python export_frontend.py` regenerates `web/data/FD001.json`.

**Online version (GitHub Pages):** `.github/workflows/pages.yml` publishes `web/` whenever it changes on `main` (one-time setup: Settings → Pages → Source: GitHub Actions). GitHub Pages only serves static files, so everything works online except uploads, which need `app/server.py`; the upload panel says so.

All numbers are computed in Python; the frontend only displays them. Sensor-to-part mapping follows the station names in Saxena et al. (2008), Table 2. It is approximate: core speed (Nc, NRc) and bleed enthalpy are drawn on the HPC, although the core shaft also drives the HPT. Part totals grow with the number of sensors assigned, so compare individual sensors before concluding that one part dominates.

Prepared views via URL: `monitor.html?eval=1&engine=68&comp=hpc`, `monitor.html?engine=68&exploded=1`, `monitor.html?upload=1`, `monitor.html?example=sample_engines_1condition.csv`. Three.js 0.187.0 (core, OrbitControls, CSS2DRenderer) is included in `web/vendor/` (MIT licence) so it works offline.

## Notes
- **macOS: do not train XGBoost and PyTorch in the same Python process.** Each bundles its own OpenMP runtime, and the combination segfaults. That is why the tree models (02) and the deep models (03) are in separate notebooks.
- Deep models train on CPU (`03` uses CUDA if available, otherwise CPU).

## Status
- [x] Environment setup (pinned versions)
- [x] EDA and preprocessing (FD001)
- [x] Baselines: Random Forest, XGBoost
- [x] Deep models: LSTM, GRU, 1D-CNN
- [x] Multiple seeds (5 seeds, all models, FD001)
- [x] SHAP explainability
- [x] Failure risk (calibrated)
- [x] Streamlit dashboard
- [x] 3D website (Three.js)
- [x] Upload your own engine data (dashboard and 3D website)

Possible extensions: evaluate on FD002 to FD004 (six flight conditions, fan faults), hyperparameter tuning, a bootstrap over test engines for model comparisons.

## Authors
- agupta30be24-create
- chintansood
