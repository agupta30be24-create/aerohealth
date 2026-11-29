"""Build the JSON shown by the 3D website (web/).

build_payload() is used for both the NASA FD001 test fleet (exported once to web/data/FD001.json by running this file)
and uploaded engine files (computed on request by app/server.py), so the two can never disagree.
All numbers come from src/aerohealth.py: XGBoost (seed 42), calibrated failure risk (H, P_CUT below), SHAP.
"""
import json

import numpy as np
import shap

import aerohealth as ah

H, P_CUT = 30, 0.5
OUT = ah.ROOT / "web" / "data" / "FD001.json"

# The 15 FD001 sensors -> engine part, from the station names in Saxena et al. (2008), Table 2.
# Approximation for the picture: core speeds (Nc, NRc) and bleed enthalpy (htBleed) are drawn on the HPC.
COMPONENTS = {
    "fan": {"label": "Fan / bypass", "sensors": ["s8", "s13", "s15", "s6"]},
    "lpc": {"label": "Low-pressure compressor (LPC)", "sensors": ["s2"]},
    "hpc": {"label": "High-pressure compressor (HPC)", "sensors": ["s3", "s7", "s11", "s9", "s14", "s17"]},
    "combustor": {"label": "Combustor", "sensors": ["s12"]},
    "hpt": {"label": "High-pressure turbine (HPT)", "sensors": ["s20"]},
    "lpt": {"label": "Low-pressure turbine (LPT) / exhaust", "sensors": ["s4", "s21"]},
}


class TrainedModel:
    """Everything learned from the FD001 TRAINING engines (nothing here sees test or uploaded data)."""

    def __init__(self):
        d = ah.load_windows()
        self.windows = d
        self.sensors = list(d["features"])
        self.names = ah.feature_names(self.sensors)
        self.model = ah.train_xgb(ah.summarize(d["X_tr"]), d["y_tr"])
        self.explainer = shap.TreeExplainer(self.model)
        pred_val = self.model.predict(ah.summarize(d["X_val"]))
        self.cal_H = ah.fit_calibration(pred_val, d["y_val"], H)
        self.cal_2H = ah.fit_calibration(pred_val, d["y_val"], 2 * H)
        self.scaler = ah.fit_scaler(self.sensors)


def build_payload(tm, X, engine_ids, y_true=None, extra=None):
    """Windows -> predictions, risk, SHAP per engine and per engine part -> JSON-ready dict."""
    F = ah.summarize(X)
    pred = tm.model.predict(F)
    p_h, p_2h = ah.prob(tm.cal_H, pred), ah.prob(tm.cal_2H, pred)
    level = ah.risk_levels(p_h, p_2h, P_CUT)
    sv = tm.explainer.shap_values(F)
    sensor_of = [n.split("_")[0] for n in tm.names]          # "s11_slope" -> "s11"

    engines = []
    for i in range(len(pred)):
        per_sensor = {s: 0.0 for s in tm.sensors}
        for j, s in enumerate(sensor_of):
            per_sensor[s] += float(sv[i, j])
        per_part = {c: sum(per_sensor[s] for s in v["sensors"]) for c, v in COMPONENTS.items()}
        top = np.argsort(-np.abs(sv[i]))[:3]
        engines.append({
            "id": int(engine_ids[i]), "pred_rul": round(float(pred[i]), 1),
            "p_h": round(float(p_h[i]), 4), "p_2h": round(float(p_2h[i]), 4), "level": str(level[i]),
            "true_rul": int(y_true[i]) if y_true is not None else None,
            "drivers": [{"feature": tm.names[j], "text": ah.describe_feature(tm.names[j]),
                         "shap": round(float(sv[i, j]), 2)} for j in top],
            "component_shap": {c: round(v, 2) for c, v in per_part.items()},
            "sensor_shap": {s: round(v, 2) for s, v in per_sensor.items()}})

    out = {
        "H": H, "p_cut": P_CUT,
        "cutoff_high": round(float(ah.derived_cutoff(tm.cal_H, P_CUT)), 1),
        "cutoff_medium": round(float(ah.derived_cutoff(tm.cal_2H, P_CUT)), 1),
        "base_value": round(float(tm.explainer.expected_value), 2),
        "counts": {lv: int((level == lv).sum()) for lv in ["HIGH", "MEDIUM", "LOW"]},
        "components": {c: {"label": v["label"], "sensors": v["sensors"],
                           "sensor_names": {s: ah.SENSOR_NAMES[s] for s in v["sensors"]}} for c, v in COMPONENTS.items()},
        "engines": sorted(engines, key=lambda e: -e["p_h"]),
    }
    if y_true is not None:
        fails, high = y_true <= H, level == "HIGH"
        out["test_rmse"] = round(ah.rmse(y_true, pred), 2)
        out["evaluation"] = {"fail_within_H": int(fails.sum()), "high_caught": int((high & fails).sum()),
                             "high_total": int(high.sum()), "fail_within_H_rated_low": int((fails & (level == "LOW")).sum())}
    out.update(extra or {})
    return out


def benchmark_payload(tm):
    d = tm.windows
    return build_payload(tm, d["X_test"], np.arange(1, len(d["y_test"]) + 1), y_true=d["y_test"])


def upload_payload(tm, df):
    X, ids = ah.last_windows(df, tm.scaler, tm.sensors)
    return build_payload(tm, X, ids, extra={"source": "upload", "n_rows": int(len(df))})


if __name__ == "__main__":
    out = benchmark_payload(TrainedModel())
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"FD001: {len(out['engines'])} engines, counts {out['counts']}, test RMSE {out['test_rmse']}")
