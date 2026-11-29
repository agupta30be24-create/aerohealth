"""Shared AeroHealth code (FD001): window features -> XGBoost RUL -> failure risk, plus reading uploaded files.

Mirrors notebooks 01 (scaling, windows), 02 (features, XGBoost settings) and 05 (calibration, risk levels),
so the website, the dashboard and the notebooks produce the same numbers.
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
WINDOWS = ROOT / "data" / "processed" / "fd001_windows.npz"    # written by notebooks/01_eda.ipynb
RAW_COLS = ["engine", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
W = 30                                                          # window length (cycles)

# Saxena et al. (2008), Table 2, in column order s1..s21
SENSOR_NAMES = {
    "s1": "T2 fan inlet temperature", "s2": "T24 LPC outlet temperature", "s3": "T30 HPC outlet temperature",
    "s4": "T50 LPT outlet temperature", "s5": "P2 fan inlet pressure", "s6": "P15 bypass-duct pressure",
    "s7": "P30 HPC outlet pressure", "s8": "Nf physical fan speed", "s9": "Nc physical core speed",
    "s10": "epr engine pressure ratio", "s11": "Ps30 HPC outlet static pressure", "s12": "phi fuel flow / Ps30",
    "s13": "NRf corrected fan speed", "s14": "NRc corrected core speed", "s15": "BPR bypass ratio",
    "s16": "farB burner fuel-air ratio", "s17": "htBleed bleed enthalpy", "s18": "Nf_dmd demanded fan speed",
    "s19": "PCNfR_dmd demanded corrected fan speed", "s20": "W31 HPT coolant bleed", "s21": "W32 LPT coolant bleed",
}
STATS = ["last", "mean", "std", "min", "max", "slope"]
STAT_TEXT = {"last": "latest value", "mean": "average over last 30 cycles", "std": "variability over last 30 cycles",
             "min": "minimum over last 30 cycles", "max": "maximum over last 30 cycles",
             "slope": "trend over last 30 cycles"}


def load_windows():
    return np.load(WINDOWS)


def load_raw(split="test"):
    return pd.read_csv(DATA_RAW / f"{split}_FD001.txt", sep=r"\s+", header=None, names=RAW_COLS)


# ---------------------------------------------------------------- model (same as notebooks 02 and 05)
def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def nasa_score(y, p):
    """NASA asymmetric score (sum over engines). Late predictions (p > y) are penalised more."""
    e = p - y
    return float(np.sum(np.where(e < 0, np.exp(-e / 13) - 1, np.exp(e / 10) - 1)))


def summarize(X):
    """30x15 window -> 90 summary features (6 statistics x 15 sensors), same as 02_baselines."""
    t = np.arange(X.shape[1])
    slope = ((X - X.mean(1, keepdims=True)) * (t - t.mean())[None, :, None]).sum(1) / ((t - t.mean()) ** 2).sum()
    return np.concatenate([X[:, -1], X.mean(1), X.std(1), X.min(1), X.max(1), slope], axis=1)


def feature_names(sensors):
    return [f"{s}_{st}" for st in STATS for s in sensors]


def describe_feature(name):
    sensor, stat = name.split("_")
    return f"{sensor} ({SENSOR_NAMES[sensor]}), {STAT_TEXT[stat]}"


def train_xgb(F_tr, y_tr, seed=42):
    return XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, subsample=0.8,
                        colsample_bytree=0.8, n_jobs=-1, random_state=seed).fit(F_tr, y_tr)


def fit_calibration(pred_val, y_val, horizon):
    """Logistic map: predicted RUL -> P(true RUL <= horizon). Fit on validation engines only."""
    return LogisticRegression(C=1e6, max_iter=1000).fit(pred_val.reshape(-1, 1), (y_val <= horizon).astype(int))


def prob(cal, pred):
    return cal.predict_proba(np.asarray(pred).reshape(-1, 1))[:, 1]


def derived_cutoff(cal, p_cut):
    """Predicted RUL at which the calibrated probability equals p_cut."""
    a, b = cal.intercept_[0], cal.coef_[0, 0]
    return (np.log(p_cut / (1 - p_cut)) - a) / b


def risk_levels(p_h, p_2h, p_cut):
    return np.where(p_h >= p_cut, "HIGH", np.where(p_2h >= p_cut, "MEDIUM", "LOW"))


# ---------------------------------------------------------------- uploaded engine files
class UploadError(ValueError):
    """Raised with a user-readable message when an uploaded file cannot be used."""


def read_engine_file(data):
    """Uploaded sensor file -> DataFrame, or UploadError with the reason.

    Format: 26 numeric columns in C-MAPSS order (engine, cycle, op1-op3, s1-s21), separated by spaces or commas,
    header row optional. NASA's test_FD001.txt works as-is. The FD001 model knows one flight condition and reads
    30-cycle windows, so files outside that are rejected instead of giving unreliable predictions.
    """
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and not re.match(r"[-+.\d]", lines[0]):
        lines = lines[1:]                                       # header row
    if not lines:
        raise UploadError("The file has no data rows.")
    try:
        df = pd.read_csv(io.StringIO("\n".join(lines)), sep=r"[\s,;]+", engine="python", header=None)
    except pd.errors.ParserError:
        raise UploadError("Rows have different numbers of columns.")
    if df.shape[1] != len(RAW_COLS):
        raise UploadError(f"Expected 26 columns (engine, cycle, op1-op3, s1-s21), found {df.shape[1]}.")
    df.columns = RAW_COLS
    df = df.apply(pd.to_numeric, errors="coerce")
    if df.isna().any().any():
        raise UploadError("Some values are missing or not numbers.")
    df[["engine", "cycle"]] = df[["engine", "cycle"]].astype(int)
    if df.duplicated(["engine", "cycle"]).any():
        raise UploadError("Some (engine, cycle) pairs appear more than once.")

    # FD001 has one flight condition: op1 ~ 0, op2 ~ 0, op3 = 100 (training noise below 0.01).
    # The other C-MAPSS conditions have op1 >= 10 or op3 = 60.
    other = (df.op1.abs() > 1) | (df.op2.abs() > 0.1) | ((df.op3 - 100).abs() > 1)
    if other.any():
        raise UploadError(f"{other.sum()} rows are at a different flight condition. The FD001 model only knows one "
                          "(op1 ≈ 0, op2 ≈ 0, op3 = 100).")
    cycles = df.groupby("engine").size()
    if (cycles < W).any():
        short = ", ".join(map(str, cycles[cycles < W].index[:10]))
        raise UploadError(f"Engine(s) {short} have fewer than {W} cycles. The model needs a {W}-cycle window.")
    return df.sort_values(["engine", "cycle"]).reset_index(drop=True)


def fit_scaler(sensors):
    """MinMax scaler fitted on the training engines only (same 80/20 engine split and seed as 01_eda)."""
    train = load_raw("train")
    tr_eng, _ = train_test_split(train["engine"].unique(), test_size=0.2, random_state=42)
    return MinMaxScaler().fit(train.loc[train.engine.isin(tr_eng), sensors])


def last_windows(df, scaler, sensors):
    """One window per engine: its last 30 cycles, scaled with the training scaler (nothing is fitted here)."""
    engines, X = [], []
    for eng, g in df.groupby("engine"):
        engines.append(eng)
        X.append(scaler.transform(g[sensors])[-W:])
    return np.array(X, dtype=np.float32), np.array(engines)
