
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from engine_3d import create_turbofan

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Jet Engine Failure Predictor",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
MODELS = BASE / "models"
REPORTS = BASE / "reports"

SENSORS = [f"sensor_{i}" for i in range(1, 22)]

# ==========================================
# 3. DASHBOARD DESIGN
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #05080d;
    color: #f4f7fb;
}
header[data-testid="stHeader"] {
    background-color: #05080d;
}
[data-testid="stSidebar"] {
    background-color: #101722;
}
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
    max-width: 100%;
}
h1, h2, h3, h4 {
    color: #f4f7fb !important;
}
p, label {
    color: #e4eaf2;
}
div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #121e2c, #0c131d);
    border: 1px solid #26384c;
    padding: 14px;
    border-radius: 10px;
}
div[data-testid="stMetricValue"] {
    color: #77b7ff;
}
hr {
    border-color: #26384c;
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    comparison_path = REPORTS / "model_comparison.csv"

    if not comparison_path.exists():
        raise FileNotFoundError(
            f"Model comparison file not found: {comparison_path}"
        )

    comparison = pd.read_csv(comparison_path)

    if not {"Model", "MAE"}.issubset(comparison.columns):
        raise ValueError(
            "model_comparison.csv must contain Model and MAE columns."
        )

    comparison["MAE"] = pd.to_numeric(
        comparison["MAE"], errors="coerce"
    )

    comparison = comparison.dropna(subset=["MAE"])

    if comparison.empty:
        raise ValueError("No valid MAE scores found.")

    best_name = str(
        comparison.loc[
            comparison["MAE"].idxmin(), "Model"
        ]
    ).strip().upper()

    if best_name not in {"CNN", "LSTM"}:
        raise ValueError(f"Unsupported model: {best_name}")

    model_path = MODELS / f"{best_name.lower()}_rul_model.keras"
    scaler_path = MODELS / "sensor_scaler.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model missing: {model_path}")

    if not scaler_path.exists():
        raise FileNotFoundError(f"Scaler missing: {scaler_path}")

    model = tf.keras.models.load_model(model_path)
    scaler = joblib.load(scaler_path)

    return model, scaler, best_name, comparison


# ==========================================
# 5. LOAD DATASET
# ==========================================

@st.cache_data
def load_dataset():

    dataset_path = DATA / "train_FD001_processed.csv"

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    dataset = pd.read_csv(dataset_path)

    required = ["unit", "cycle", "RUL_target"] + SENSORS

    missing = [
        col for col in required
        if col not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    return dataset


# ==========================================
# 6. INITIALIZE APPLICATION
# ==========================================

try:

    model, scaler, best_model, comparison = load_model()
    df = load_dataset()

except Exception as error:

    st.error(f"Dashboard loading error: {error}")
    st.info(
        "Check your processed dataset, trained model, "
        "scaler and reports folders."
    )

    st.stop()


# ==========================================
# 7. HEADER
# ==========================================

header_left, header_right = st.columns([4, 1])

with header_left:

    st.title("✈ TURBOFAN ENGINE PREDICTIVE MAINTENANCE")

    st.caption(
        "NASA C-MAPSS FD001 | Artificial Intelligence "
        "| Predictive Maintenance"
    )

with header_right:

    st.markdown(
        f"""
        <div style="text-align:right;color:#77b7ff;padding-top:18px;">
            ● SYSTEM ONLINE
            <br>
            <small>AI MODEL: {best_model}</small>
        </div>
        """,
        unsafe_allow_html=True
    )

st.divider()


# ==========================================
# 8. SIDEBAR ENGINE CONTROL
# ==========================================

st.sidebar.title("⚙ ENGINE CONTROL")

engine_ids = sorted(df["unit"].dropna().unique().tolist())

if not engine_ids:
    st.error("No engine IDs found.")
    st.stop()

selected_engine = st.sidebar.selectbox(
    "Select Engine ID",
    engine_ids
)

st.sidebar.divider()

st.sidebar.info("Dataset: NASA C-MAPSS FD001")

st.sidebar.success(
    f"Selected AI Model: {best_model}"
)

st.sidebar.caption(
    "Historical dataset demonstration. "
    "Not connected to a live aircraft."
)


# ==========================================
# 9. ENGINE SENSOR DATA
# ==========================================

engine = df[
    df["unit"] == selected_engine
].copy()

engine = engine.sort_values("cycle")

if engine.empty:
    st.error("No records found for selected engine.")
    st.stop()

sensor_data = engine[SENSORS].tail(30).to_numpy(
    dtype=np.float32
)

if len(sensor_data) != 30:
    st.error(
        "Selected engine has fewer than 30 readings."
    )
    st.stop()


# ==========================================
# 10. RUL PREDICTION
# ==========================================

try:

    scaled_data = scaler.transform(sensor_data)

    X_input = np.expand_dims(
        scaled_data.astype(np.float32),
        axis=0
    )

    prediction = model.predict(
        X_input,
        verbose=0
    )

    predicted_rul = max(
        0.0,
        float(np.asarray(prediction).reshape(-1)[0])
    )

except Exception as error:

    st.error(f"Prediction error: {error}")

    st.info(
        "Check that your scaler and model use "
        "the same 21 sensor features and 30-cycle sequence."
    )

    st.stop()


elapsed_cycles = int(engine["cycle"].max())


# ==========================================
# 11. ENGINE HEALTH CLASSIFICATION
# ==========================================

if predicted_rul <= 20:

    health = "FAULT RISK"
    health_color = "#ff625e"
    risk = "HIGH"

elif predicted_rul <= 50:

    health = "WARNING"
    health_color = "#ffbd59"
    risk = "MEDIUM"

else:

    health = "HEALTHY"
    health_color = "#66a3ff"
    risk = "LOW"


# ==========================================
# 12. ENGINE HEALTH OVERVIEW
# ==========================================

st.markdown("### ENGINE HEALTH OVERVIEW")

c1, c2, c3, c4 = st.columns(4)

c1.metric("ENGINE STATUS", health)

c2.metric(
    "PREDICTED RUL",
    f"{predicted_rul:.1f} cycles"
)

c3.metric(
    "ELAPSED CYCLES",
    elapsed_cycles
)

c4.metric("FAILURE RISK", risk)

st.divider()


# ==========================================
# 13. ANALYTICS LAYOUT
# ==========================================

analytics_left, analytics_right = st.columns(
    [1, 1.7],
    gap="large"
)


# ==========================================
# 14. RUL GAUGE AND DEGRADATION
# ==========================================

with analytics_left:

    st.markdown("### ENGINE REMAINING USEFUL LIFE")

    gauge_max = max(125.0, predicted_rul)

    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=predicted_rul,
            number={
                "suffix": " cycles",
                "font": {
                    "color": "white",
                    "size": 30
                }
            },
            title={
                "text": "Remaining Useful Life"
            },
            gauge={
                "axis": {
                    "range": [0, gauge_max]
                },
                "bar": {
                    "color": health_color
                },
                "bgcolor": "#111923",
                "bordercolor": "#34475c",
                "steps": [
                    {
                        "range": [0, min(20, gauge_max)],
                        "color": "#7f2424"
                    },
                    {
                        "range": [
                            min(20, gauge_max),
                            min(50, gauge_max)
                        ],
                        "color": "#745321"
                    },
                    {
                        "range": [
                            min(50, gauge_max),
                            gauge_max
                        ],
                        "color": "#244b69"
                    }
                ]
            }
        )
    )

    gauge_fig.update_layout(
        height=280,
        paper_bgcolor="#101722",
        font_color="white",
        margin=dict(
            l=15, r=15, t=45, b=10
        )
    )

    st.plotly_chart(
        gauge_fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key="rul_gauge"
    )

    st.markdown("### ENGINE DEGRADATION")

    degradation = engine[
        ["cycle", "RUL_target"]
    ].tail(100)

    degradation_fig = px.line(
        degradation,
        x="cycle",
        y="RUL_target",
        labels={
            "cycle": "Operating Cycle",
            "RUL_target": "Remaining Useful Life"
        }
    )

    degradation_fig.update_traces(
        line_color="#66a3ff",
        line_width=2
    )

    degradation_fig.update_layout(
        height=280,
        paper_bgcolor="#101722",
        plot_bgcolor="#080d14",
        font_color="white",
        margin=dict(
            l=10, r=10, t=20, b=20
        ),
        xaxis=dict(gridcolor="#26384c"),
        yaxis=dict(gridcolor="#26384c")
    )

    st.plotly_chart(
        degradation_fig,
        use_container_width=True,
        config={"displayModeBar": False},
        key="degradation_chart"
    )


# ==========================================
# 15. SENSOR MONITORING
# ==========================================

with analytics_right:

    st.markdown("### SENSOR MONITORING")

    sensor_history = engine.tail(100)

    sensor_columns = st.columns(3)

    for column, sensor in zip(
        sensor_columns,
        ["sensor_2", "sensor_3", "sensor_4"]
    ):

        with column:

            st.markdown(f"**{sensor.upper()} TREND**")

            sensor_fig = go.Figure(
                go.Scatter(
                    x=sensor_history["cycle"],
                    y=sensor_history[sensor],
                    mode="lines",
                    name=sensor,
                    line={
                        "color": "#6699ff",
                        "width": 1.8
                    }
                )
            )

            sensor_fig.update_layout(
                height=260,
                margin=dict(
                    l=8, r=8, t=15, b=25
                ),
                paper_bgcolor="#101722",
                plot_bgcolor="#080d14",
                font_color="white",
                showlegend=False,
                xaxis_title="Cycle",
                yaxis_title="Reading",
                xaxis=dict(gridcolor="#26384c"),
                yaxis=dict(gridcolor="#26384c")
            )

            st.plotly_chart(
                sensor_fig,
                use_container_width=True,
                config={"displayModeBar": False},
                key=f"{sensor}_trend"
            )


# ==========================================
# 16. FULL-WIDTH INTERACTIVE 3D TURBOFAN
# ==========================================

st.divider()

st.markdown("## ✈ INTERACTIVE 3D TURBOFAN ENGINE")

st.caption(
    "Drag to rotate • Scroll to zoom • "
    "Hover over engine components for labels."
)

try:

    engine_3d_fig = create_turbofan()

    st.plotly_chart(
        engine_3d_fig,
        use_container_width=True,
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "displaylogo": False,
            "responsive": True
        },
        key="full_width_turbofan"
    )

except Exception as error:

    st.error(
        f"Could not render 3D turbofan: {error}"
    )


# ==========================================
# 17. ENGINE CONDITION
# ==========================================

condition_col, guide_col = st.columns([1, 2])

with condition_col:

    st.markdown("### ENGINE CONDITION")

    st.markdown(
        f"""
        <div style="
            background:#111923;
            border:1px solid #34475c;
            border-radius:10px;
            padding:16px;
        ">
            <h3 style="color:{health_color};">
                ● {health}
            </h3>
            <p>Engine ID: {selected_engine}</p>
            <p>AI Model: {best_model}</p>
            <p>Predicted RUL: {predicted_rul:.1f} cycles</p>
        </div>
        """,
        unsafe_allow_html=True
    )

with guide_col:

    st.markdown("### TURBOFAN COMPONENT GUIDE")

    g1, g2, g3, g4 = st.columns(4)

    g1.info("🔵 **Fan**\n\nAir intake")

    g2.info("🔷 **Compressor**\n\nAir compression")

    g3.warning("🟠 **Combustor**\n\nFuel combustion")

    g4.info("🟡 **Turbine**\n\nEnergy extraction")

st.progress(
    min(max(predicted_rul / 125.0, 0.0), 1.0),
    text="RUL relative to 125-cycle reference"
)


# ==========================================
# 18. SENSOR STATUS OVERVIEW
# ==========================================

st.divider()

st.markdown("### SENSOR STATUS OVERVIEW")

sensor_summary = pd.DataFrame({

    "Sensor": SENSORS,

    "Current Reading": [
        round(float(engine[s].iloc[-1]), 3)
        for s in SENSORS
    ],

    "Average Reading": [
        round(float(engine[s].mean()), 3)
        for s in SENSORS
    ],

    "Minimum Reading": [
        round(float(engine[s].min()), 3)
        for s in SENSORS
    ],

    "Maximum Reading": [
        round(float(engine[s].max()), 3)
        for s in SENSORS
    ]

})

st.dataframe(
    sensor_summary,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 19. CNN VS LSTM MODEL COMPARISON
# ==========================================

st.divider()

st.markdown("### CNN VS LSTM MODEL PERFORMANCE")

st.dataframe(
    comparison,
    use_container_width=True,
    hide_index=True
)

metric_columns = [
    c for c in ["MAE", "RMSE"]
    if c in comparison.columns
]

if metric_columns:

    chart_data = comparison.melt(
        id_vars=["Model"],
        value_vars=metric_columns,
        var_name="Metric",
        value_name="Error"
    )

    comparison_fig = px.bar(
        chart_data,
        x="Model",
        y="Error",
        color="Metric",
        barmode="group",
        color_discrete_sequence=[
            "#66a3ff",
            "#ff9d57"
        ]
    )

    comparison_fig.update_layout(
        height=320,
        paper_bgcolor="#101722",
        plot_bgcolor="#080d14",
        font_color="white",
        yaxis_title="Prediction Error",
        xaxis_title="Deep Learning Model",
        xaxis=dict(gridcolor="#333333"),
        yaxis=dict(gridcolor="#333333")
    )

    st.plotly_chart(
        comparison_fig,
        use_container_width=True,
        key="model_comparison_chart"
    )


# ==========================================
# 20. DOWNLOAD ENGINE REPORT
# ==========================================

st.divider()

st.markdown("### 📥 DOWNLOAD ENGINE REPORT")

report = pd.DataFrame([{

    "Engine ID": int(selected_engine),

    "Dataset": "NASA C-MAPSS FD001",

    "Operating Cycles": elapsed_cycles,

    "Predicted RUL": round(predicted_rul, 2),

    "Engine Health": health,

    "Failure Risk": risk,

    "Selected AI Model": best_model

}])

st.dataframe(
    report,
    use_container_width=True,
    hide_index=True
)

st.download_button(
    label="⬇ DOWNLOAD ENGINE PREDICTION REPORT",
    data=report.to_csv(index=False).encode("utf-8"),
    file_name=f"engine_{selected_engine}_report.csv",
    mime="text/csv",
    use_container_width=True
)


# ==========================================
# 21. FOOTER
# ==========================================

st.divider()

st.markdown("""
<div style="text-align:center;color:#8997a8;padding:15px;">
JET ENGINE FAILURE PREDICTOR<br>
NASA C-MAPSS | CNN + LSTM | STREAMLIT<br>
Academic Predictive Maintenance Project<br>
<small>
Historical dataset demonstration.
Not a certified aircraft safety system.
</small>
</div>
""", unsafe_allow_html=True)
