from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from sandcastai.engine import SandCastEngine

st.set_page_config(page_title="SandCastAI", page_icon="S", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    .metric-card {border:1px solid rgba(128,128,128,.25); border-radius:14px; padding:14px;}
    .muted {opacity:.72; font-size:.9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training synthetic foundry models...")
def engine() -> SandCastEngine:
    return SandCastEngine()


E = engine()
metrics = E.models.metrics

st.title("SandCastAI")
st.caption(
    "Industrial AI and process optimisation demonstrator for a foundry sand KTP. "
    "All data is synthetic; it does not represent Vanguard Foundry's real processes."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Synthetic batches", f"{len(E.history):,}")
c2.metric("Strength MAE", f"{metrics['strength_mae_mpa']} MPa")
c3.metric("Defect AUC", metrics["defect_auc"])
c4.metric("Held-out batches", metrics["test_batches"])

tabs = st.tabs(
    [
        "1 · Batch release",
        "2 · Blend optimisation",
        "3 · Sensor and lab data",
        "4 · Learning from history",
        "5 · KTP roadmap",
    ]
)

with tabs[0]:
    st.subheader("Predict whether reclaimed sand should be released, adjusted or diverted")
    scored = E.live_batch_scores()
    st.dataframe(
        scored[
            [
                "batch_id",
                "production_order",
                "core_type",
                "machine",
                "reclaim_pct",
                "moisture",
                "fines_pct",
                "adv",
                "pred_strength_1h",
                "pred_defect_risk",
                "status",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    fig = px.scatter(
        scored,
        x="reclaim_pct",
        y="pred_defect_risk",
        color="status",
        size="fines_pct",
        hover_data=["batch_id", "core_type", "machine", "pred_strength_1h"],
        title="Live batch risk: high reclaim is acceptable only inside the right lab window",
    )
    st.plotly_chart(fig, width="stretch")

with tabs[1]:
    st.subheader("Choose reclaimed/new sand ratio and resin level for a core family")
    batch_id = st.selectbox("Batch to optimise", E.batches["batch_id"])
    idx = int(E.batches.index[E.batches["batch_id"] == batch_id][0])
    options = E.blend_options(idx)
    feasible = options[options["feasible"]]
    best = feasible.iloc[0] if not feasible.empty else options.iloc[0]
    a, b, c, d = st.columns(4)
    a.metric("Recommended reclaim", f"{int(best['reclaim_pct'])}%")
    b.metric("Recommended resin", f"{best['resin_pct']:.2f}%")
    c.metric("Predicted risk", f"{best['pred_defect_risk']:.1%}")
    d.metric("Carbon index", f"{best['carbon_kg']:.1f} kg")
    chart_data = options.assign(choice=options.index == best.name)
    fig = px.scatter(
        chart_data,
        x="reclaim_pct",
        y="batch_cost_index",
        color="feasible",
        symbol="choice",
        size="pred_strength_1h",
        hover_data=["resin_pct", "pred_defect_risk", "carbon_kg"],
        title="Feasible low-cost blend search",
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(options.head(12), width="stretch", hide_index=True)

with tabs[2]:
    st.subheader("Automated sand passport and certification checks")
    cert = E.certification_summary()
    st.dataframe(
        cert[
            [
                "batch_id",
                "moisture_ok",
                "fines_ok",
                "adv_ok",
                "loi_ok",
                "permeability_ok",
                "pred_defect_risk",
                "certified",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
    lab_cols = ["moisture", "fines_pct", "adv", "loi", "permeability", "strength_1h", "gas_index"]
    st.plotly_chart(
        px.imshow(cert[lab_cols].corr(numeric_only=True), text_auto=".2f", title="Lab signal correlations"),
        width="stretch",
    )

with tabs[3]:
    st.subheader("What the model learned from synthetic history")
    st.write(
        "The generator hides the same kind of practical plant effects the KTP would look for: "
        "fines and ADV narrow the safe high-reclaim window, complex cores need stronger control, "
        "and one machine drifts when fines rise."
    )
    drivers = E.models.drivers()
    st.dataframe(drivers, width="stretch", hide_index=True)
    st.plotly_chart(px.bar(drivers, x="importance", y="feature", orientation="h"), width="stretch")
    hist = E.history.copy()
    hist["risk_band"] = pd.cut(hist["defect_probability"], [0, 0.15, 0.35, 1], labels=["low", "medium", "high"])
    st.plotly_chart(
        px.box(hist, x="risk_band", y="reclaim_pct", color="core_type", title="Reclaim level by defect-risk band"),
        width="stretch",
    )

with tabs[4]:
    st.subheader("How this maps to the KTP")
    st.markdown(
        """
        | Person-spec theme | Demonstrated here |
        |---|---|
        | Sensors, instrumentation and data acquisition | Synthetic sensor/lab stream with batch passports and certification flags |
        | Machine learning on industrial data | Strength regression, defect classification and anomaly detection |
        | Design of experiments and process control | Blend search across reclaim ratio and resin addition |
        | Dashboards and web applications | Streamlit dashboard for release, optimisation, lab checks and learning |
        | Cloud/local AI deployment | Small Python package ready for local deployment, CI and later API integration |
        | Circular economy and carbon reporting | Carbon and virgin-sand avoidance indices for each option |
        """
    )
    st.info(
        "A real KTP would replace the synthetic data with Vanguard's sand laboratory results, "
        "PLC/SCADA feeds, core shop rejection data, production schedules and supplier test reports."
    )
