"""Monitoring dashboard for the anomaly detection service.

Run: streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anomaly_service import registry, store  # noqa: E402
from anomaly_service.config import FEATURES, MAX_ANOMALY_RATE, WINDOW  # noqa: E402
from anomaly_service.monitoring import drift_report  # noqa: E402

st.set_page_config(page_title="Factory Anomaly Monitor", layout="wide")
st.title("Production line anomaly monitor")

window = st.sidebar.slider("Predictions shown", 100, 5000, 2000, step=100)
refresh = st.sidebar.checkbox("Auto-refresh every 5 s", value=True)

df = store.recent(window)
if df.empty:
    st.info("No predictions yet. Start the simulator: `python simulator/stream.py`")
    st.stop()

df["received_at"] = pd.to_datetime(df["received_at"])
last = df.tail(WINDOW)
live_version = registry.latest_version()

# --- headline numbers -------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Items scored", f"{len(df):,}")
rate = last["is_anomaly"].mean()
c2.metric(f"Anomaly rate (last {len(last)})", f"{rate:.1%}",
          delta="above limit" if rate > MAX_ANOMALY_RATE else "normal",
          delta_color="inverse" if rate > MAX_ANOMALY_RATE else "off")
c3.metric("p95 latency", f"{last['latency_ms'].quantile(.95):.2f} ms")
c4.metric("Live model", f"v{live_version}")
c5.metric("Machines", df["machine_id"].nunique())

# --- anomaly score over time -----------------------------------------------
st.subheader("Anomaly score per item")
st.caption("Scores above 0.5 are flagged as anomalies.")
plot = df.reset_index().assign(status=lambda d: d["is_anomaly"].map({1: "flagged", 0: "normal"}))
st.altair_chart(
    alt.Chart(plot).mark_circle(size=28, opacity=0.8).encode(
        x=alt.X("index", title="item"), y=alt.Y("anomaly_score", title="anomaly score"),
        color=alt.Color("status", scale=alt.Scale(domain=["normal", "flagged"],
                                                  range=["#60a5fa", "#dc2626"])),
        tooltip=["item_id", "temperature", "humidity", "sound", "anomaly_score", "model_version"],
    ).properties(height=260)
    + alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(strokeDash=[6, 4], color="#64748b").encode(y="y"),
    use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Rolling anomaly rate")
    roll = df["is_anomaly"].rolling(50, min_periods=10).mean().rename("rate").reset_index()
    st.altair_chart(
        alt.Chart(roll).mark_line().encode(x=alt.X("index", title="item"),
                                           y=alt.Y("rate", title="share flagged (50 items)",
                                                   axis=alt.Axis(format="%")))
        .properties(height=330)
        + alt.Chart(pd.DataFrame({"y": [MAX_ANOMALY_RATE]})).mark_rule(
            strokeDash=[6, 4], color="#dc2626").encode(y="y"),
        use_container_width=True)
    st.caption(f"Dashed line: alert limit ({MAX_ANOMALY_RATE:.0%})")
with right:
    st.subheader("Sensor readings (rolling mean, 20 items)")
    for f, unit in zip(FEATURES, ["°C", "%", "dB"]):
        series = df[f].rolling(20, min_periods=1).mean().rename(f).reset_index()
        st.altair_chart(alt.Chart(series).mark_line().encode(
            x=alt.X("index", title=None),
            y=alt.Y(f, title=f"{f} ({unit})", scale=alt.Scale(zero=False))).properties(height=110),
            use_container_width=True)

# --- drift -------------------------------------------------------------------
st.subheader("Data drift: live inputs vs training data")
_, meta, reference = registry.load(int(last["model_version"].iloc[-1]))
drift = pd.DataFrame(drift_report(last, reference)).T
drift["p_value"] = drift["p_value"].map(lambda p: f"{p:.2e}")
st.dataframe(drift, use_container_width=True)

# --- alerts and model history ------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Recent alerts")
    alerts = store.alerts(20)
    st.dataframe(alerts[["raised_at", "rule", "message"]] if not alerts.empty else alerts,
                 use_container_width=True, hide_index=True)
with right:
    st.subheader("Model versions")
    rows = []
    for v in registry.versions():
        _, m, _ = registry.load(v)
        rows.append({"version": v, "trained_at": m["trained_at"], "source": m["params"]["source"],
                     "n_train": m["params"]["n_train"], "f1": m["metrics"].get("f1", "n/a (unlabelled)")})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

if refresh:
    import time
    time.sleep(5)
    st.rerun()
