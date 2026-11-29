"""AeroHealth dashboard (FD001).  Run from the repo root:  streamlit run app/dashboard.py

Two modes:
- NASA FD001 test fleet: 100 test engines, true RUL available for evaluation.
- Upload your own engine data: C-MAPSS-format sensor file -> same trained model, risk and SHAP explanations.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import aerohealth as ah  # noqa: E402

st.set_page_config(page_title="AeroHealth", layout="wide")
LEVEL_COLOUR = {"HIGH": "#f8d7da", "MEDIUM": "#fff3cd", "LOW": "#d1e7dd"}
EXAMPLE = ROOT / "examples" / "sample_engines_1condition.csv"
EXAMPLE_NAME = "5 engines from the NASA FD001 test set"


# ---------------------------------------------------------------- trained model (cached)
@st.cache_resource(show_spinner="Training the model on the FD001 training engines (first time only)...")
def trained_bundle():
    """Everything learned from the FD001 TRAINING engines. Nothing here sees test or uploaded data."""
    d = ah.load_windows()
    sensors = list(d["features"])
    model = ah.train_xgb(ah.summarize(d["X_tr"]), d["y_tr"])
    return {"model": model, "explainer": shap.TreeExplainer(model), "scaler": ah.fit_scaler(sensors),
            "sensors": sensors, "names": ah.feature_names(sensors),
            "pred_val": model.predict(ah.summarize(d["X_val"])), "y_val": d["y_val"],
            "X_test": d["X_test"], "y_test": d["y_test"]}


def predict_and_explain(bundle, X, engines, raw, y_true=None):
    """Windows -> predicted RUL + SHAP. Shared by both modes so they cannot drift apart."""
    F = ah.summarize(X)
    sv = bundle["explainer"].shap_values(F)
    base = float(bundle["explainer"].expected_value)
    share = np.abs(sv).mean(0).reshape(len(ah.STATS), len(bundle["sensors"])).sum(0)
    return {"engines": np.asarray(engines), "raw": raw, "y_true": y_true, "pred": bundle["model"].predict(F), "shap": sv,
            "expl": shap.Explanation(values=sv, base_values=np.full(len(sv), base), data=F, feature_names=bundle["names"]),
            "sensor_share": pd.Series(share / share.sum(), index=bundle["sensors"]).sort_values(ascending=False)}


@st.cache_resource(show_spinner=False)
def benchmark_fleet():
    b = trained_bundle()
    return predict_and_explain(b, b["X_test"], np.arange(1, len(b["y_test"]) + 1), ah.load_raw("test"), y_true=b["y_test"])


bundle = trained_bundle()

# ---------------------------------------------------------------- sidebar: data source
st.sidebar.header("Data")
mode = st.sidebar.radio("Source", ["NASA FD001 test fleet", "Upload your own engine data"], index=0)
uploading = mode.startswith("Upload")

if not uploading:
    V = benchmark_fleet()
    source_txt = "NASA C-MAPSS FD001 test fleet"
else:
    up = st.sidebar.file_uploader("Engine sensor file (.txt or .csv)", type=["txt", "csv", "tsv"],
                                  help="26 columns in C-MAPSS order: engine, cycle, op1-op3, s1-s21 (header optional). "
                                       "At least 30 cycles per engine, at FD001's flight condition.")
    example = st.sidebar.selectbox("...or try an example", ["(none)", EXAMPLE_NAME], index=0 if up else 1,
                                   disabled=up is not None)
    if example != "(none)" and up is None:
        st.sidebar.download_button("Download this example", EXAMPLE.read_bytes(), file_name=EXAMPLE.name, mime="text/csv")
    st.title("AeroHealth: analyse your own engines")
    if up is None and example == "(none)":
        st.info("Upload a sensor file in the sidebar, or pick the example.\n\n"
                "**Expected format** (one row per engine per cycle, 26 numeric columns):  \n"
                "`engine, cycle, op1, op2, op3, s1, ..., s21`. NASA's `test_FD001.txt` works as-is. "
                "Each engine needs at least 30 cycles at FD001's flight condition.")
        st.stop()
    try:
        df_up = ah.read_engine_file(up.getvalue() if up is not None else EXAMPLE.read_bytes())
    except ah.UploadError as e:
        st.error(f"This file cannot be used: {e}")
        st.stop()
    X_up, eng_up = ah.last_windows(df_up, bundle["scaler"], bundle["sensors"])
    V = predict_and_explain(bundle, X_up, eng_up, df_up)
    source_txt = f"Uploaded file ({len(eng_up)} engine{'s' if len(eng_up) != 1 else ''}, {len(df_up)} rows)"

n_eng = len(V["pred"])
has_truth = V["y_true"] is not None

# ---------------------------------------------------------------- sidebar: risk settings
st.sidebar.header("Risk settings")
H = st.sidebar.selectbox("Warning horizon H (cycles)", [15, 20, 30, 45, 60], index=2,
                         help="'Will this engine fail within H cycles?' An operational choice: how much warning "
                              "maintenance needs. The Extra section of notebook 05 compares these values.")
P_CUT = st.sidebar.slider("Probability cut-off", 0.10, 0.90, 0.50, 0.05,
                          help="A level triggers when its failure probability reaches this value. 0.5 = more likely "
                               "than not. Lower = fewer missed failures but more false alarms (notebook 05, Extra).")
eval_mode = st.sidebar.checkbox("Evaluation mode (show true RUL)", value=False, disabled=not has_truth,
                                help="True RUL is unknown in real operation. Only available for the NASA test fleet."
                                if has_truth else "Not available for uploaded data: its true RUL is unknown.")

cal_H = ah.fit_calibration(bundle["pred_val"], bundle["y_val"], H)
cal_2H = ah.fit_calibration(bundle["pred_val"], bundle["y_val"], 2 * H)
P_H, P_2H = ah.prob(cal_H, V["pred"]), ah.prob(cal_2H, V["pred"])
level = ah.risk_levels(P_H, P_2H, P_CUT)

st.sidebar.markdown(
    f"**Derived from calibration (not chosen):**  \n"
    f"HIGH if predicted RUL ≤ **{ah.derived_cutoff(cal_H, P_CUT):.1f}**  \n"
    f"MEDIUM if predicted RUL ≤ **{ah.derived_cutoff(cal_2H, P_CUT):.1f}**")
st.sidebar.caption("HIGH: P(fail within H) ≥ cut-off. MEDIUM: P(fail within 2H) ≥ cut-off. "
                   "Calibration fitted on FD001 validation engines only.")

# ---------------------------------------------------------------- header
if not uploading:
    st.title("AeroHealth: engine failure risk")
cap = f"{source_txt}. XGBoost trained on the FD001 training engines ({len(bundle['names'])} window features)."
if has_truth:
    cap += f" Test RMSE {ah.rmse(V['y_true'], V['pred']):.2f} cycles."
st.caption(cap + " Explanations: SHAP (TreeExplainer).")

fleet, detail, method = st.tabs(["Fleet overview", "Engine detail", "Method and limits"])

# ---------------------------------------------------------------- fleet overview
with fleet:
    c1, c2, c3 = st.columns(3)
    c1.metric("HIGH: act now", int((level == "HIGH").sum()), help=f"P(fail within {H}) ≥ {P_CUT}")
    c2.metric("MEDIUM: plan maintenance", int((level == "MEDIUM").sum()), help=f"P(fail within {2*H}) ≥ {P_CUT}")
    c3.metric("LOW", int((level == "LOW").sum()))

    top_driver = [bundle["names"][j] for j in np.abs(V["shap"]).argmax(1)]
    table = pd.DataFrame({"engine": V["engines"], "risk": level, f"P(fail ≤ {H})": P_H, f"P(fail ≤ {2*H})": P_2H,
                          "predicted RUL": V["pred"], "main driver": top_driver})
    if eval_mode:
        table["true RUL"] = V["y_true"].astype(int)
    table = table.sort_values(f"P(fail ≤ {H})", ascending=False)
    st.dataframe(table.style.map(lambda v: f"background-color: {LEVEL_COLOUR[v]}; color: #111; font-weight: 600", subset=["risk"])
                 .format({f"P(fail ≤ {H})": "{:.2f}", f"P(fail ≤ {2*H})": "{:.2f}", "predicted RUL": "{:.1f}"}),
                 hide_index=True, width="stretch", height=min(420, 38 + 35 * n_eng))
    if uploading:
        out = table.copy()
        out.insert(2, "H", H)
        st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(),
                           file_name="aerohealth_predictions.csv", mime="text/csv")

    if eval_mode:
        true = V["y_true"] <= H
        hi = level == "HIGH"
        st.markdown(
            f"**Evaluation (test, nothing fitted on it):** HIGH caught **{(hi & true).sum()} of {true.sum()}** engines "
            f"that truly fail within {H} cycles. **{(hi & true).sum()} of {hi.sum()}** HIGH flags were correct. "
            f"Engines failing within {H} but rated LOW: **{int((true & (level == 'LOW')).sum())}**.")

# ---------------------------------------------------------------- engine detail
with detail:
    i = st.selectbox("Engine", np.arange(n_eng), index=int(np.argmax(P_H)),
                     format_func=lambda k: f"Engine {V['engines'][k]} ({level[k]})")
    eng = V["engines"][i]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Risk level", level[i])
    c2.metric("Predicted RUL", f"{V['pred'][i]:.1f} cycles")
    c3.metric(f"P(fail within {H})", f"{P_H[i]:.2f}")
    if has_truth:
        c4.metric("True RUL", f"{int(V['y_true'][i])} cycles" if eval_mode else "hidden",
                  help="Turn on evaluation mode in the sidebar to compare.")
    else:
        c4.metric("Cycles recorded", int((V["raw"].engine == eng).sum()))

    sv_i = V["shap"][i]
    top = np.argsort(-np.abs(sv_i))[:3]
    st.subheader("Why this prediction")
    st.markdown(f"Average prediction of the model is **{float(V['expl'].base_values[i]):.1f}** cycles. "
                "The biggest reasons this engine differs from that average:")
    for j in top:
        direction = "**shortens**" if sv_i[j] < 0 else "**extends**"
        st.markdown(f"- {ah.describe_feature(bundle['names'][j])}: {direction} predicted life by **{abs(sv_i[j]):.1f}** cycles")

    left, right = st.columns(2)
    with left:
        shap.plots.waterfall(V["expl"][i], max_display=10, show=False)
        fig = plt.gcf()
        fig.set_size_inches(7, 5.5)
        st.pyplot(fig, clear_figure=True)
        st.caption("Bars add up from the model's average (bottom) to this engine's predicted RUL (top).")
    with right:
        sensors = list(dict.fromkeys(bundle["names"][j].split("_")[0] for j in top))
        fig, axes = plt.subplots(len(sensors), 1, figsize=(7, 1.9 * len(sensors) + 0.6), sharex=True, squeeze=False)
        hist = V["raw"][V["raw"].engine == eng]
        for ax, s in zip(axes[:, 0], sensors):
            ax.plot(hist["cycle"], hist[s], lw=1)
            ax.axvspan(hist["cycle"].iloc[-30], hist["cycle"].iloc[-1], color="orange", alpha=0.15)
            ax.set_ylabel(s)
            ax.set_title(ah.SENSOR_NAMES[s], fontsize=9)
        axes[-1, 0].set_xlabel("cycle")
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)
        st.caption("Raw readings of the top drivers' sensors over this engine's recorded life. "
                   "Shaded = the last 30 cycles the model actually sees.")

# ---------------------------------------------------------------- method
with method:
    top2 = V["sensor_share"].index[:2]
    top_txt = ", ".join(f"**{s}** ({ah.SENSOR_NAMES[s]}, {V['sensor_share'][s]:.0%} of total |SHAP|)" for s in top2)
    st.markdown(f"""
**Pipeline:** sensor data → MinMax scaling → 30-cycle windows → {len(bundle['names'])} summary features
→ XGBoost RUL → calibrated failure probability → risk level → SHAP explanation.

**Preprocessing** (fitted on training engines only, same as notebook 01). FD001 has one flight condition, so sensors are
MinMax-scaled once. The 6 constant sensors are dropped ({len(bundle['sensors'])} kept). RUL capped at 125.
Train/validation split by engine (80/20).

**Uploaded data** is never used to fit anything: it is scaled with the training scaler and passed to the trained model.
A file is rejected if it does not have 26 numeric columns, if any row is at a different flight condition
(the FD001 model only knows op1 ≈ 0, op2 ≈ 0, op3 = 100), or if an engine has fewer than 30 cycles.

**Failure risk.** Predicted RUL is converted to `P(true RUL ≤ H)` by a logistic regression fitted on the **validation**
engines. The RUL cut-offs in the sidebar are **derived**, not chosen. The only chosen numbers are H = {H} and the
probability cut-off = {P_CUT}. Notebook 05 shows the alternatives for both.

**Do the explanations match the physics?** FD001's fault mode is **HPC degradation**.
Most important sensors for these engines: {top_txt}. HPC = high-pressure compressor (T30, Ps30, P30 are measured at its
outlet).

**Limitations**
- Predictions are only as good as the match between your engines and the training fleet (simulated C-MAPSS turbofans).
- Calibration is fitted on windows from a small number of validation engines.
- One model (XGBoost) and seed in this dashboard. Notebooks 02 and 03 compare five models over five seeds on FD001.
- SHAP explains what the **model** uses, not physical causation. Correlated sensors can share credit.
""")
