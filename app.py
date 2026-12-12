"""
Streamlit Dashboard — AI Predictive Maintenance System
=======================================================
Premium dark-themed dashboard for machine health monitoring.
Run: streamlit run app.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from src.data_loader import load_master_index, load_signal
from src.preprocessing import preprocess_signal
from src.feature_extraction import extract_features, compute_fft

# ─── Page Config ─────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ──────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; }
.main { background-color: #0E1117; }
.stApp { background: linear-gradient(135deg, #0E1117 0%, #1a1a2e 50%, #0E1117 100%); }

.metric-card {
    background: linear-gradient(135deg, #1E1E2E 0%, #2a2a3e 100%);
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 16px;
    padding: 24px;
    text-align: center;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
}
.metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 8px 30px rgba(108, 99, 255, 0.25);
}
.metric-value {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #00E676);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 8px 0;
}
.metric-label {
    font-size: 0.9rem;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-weight: 500;
}
.metric-icon { font-size: 2rem; margin-bottom: 4px; }

.status-healthy { color: #00E676; }
.status-warning { color: #FFD600; }
.status-critical { color: #FF1744; }

.section-header {
    font-size: 1.4rem;
    font-weight: 600;
    color: #fff;
    margin: 24px 0 16px 0;
    padding-bottom: 8px;
    border-bottom: 2px solid rgba(108, 99, 255, 0.3);
}
.alert-box {
    border-radius: 12px;
    padding: 16px 20px;
    margin: 8px 0;
    font-size: 0.95rem;
}
.alert-healthy { background: rgba(0, 230, 118, 0.1); border-left: 4px solid #00E676; }
.alert-warning { background: rgba(255, 214, 0, 0.1); border-left: 4px solid #FFD600; }
.alert-critical { background: rgba(255, 23, 68, 0.1); border-left: 4px solid #FF1744; }

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1E2E 0%, #16213e 100%);
    border-right: 1px solid rgba(108, 99, 255, 0.15);
}
.sidebar-title {
    font-size: 1.3rem;
    font-weight: 700;
    text-align: center;
    padding: 16px 0;
    background: linear-gradient(135deg, #6C63FF, #00E676);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
</style>
""", unsafe_allow_html=True)

# ─── Plotly Theme ────────────────────────────────────────────────
PLOTLY_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(30,30,46,0.8)",
    font=dict(family="Inter", color="#ddd"),
    margin=dict(l=50, r=30, t=50, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
COLORS = ["#6C63FF", "#00E676", "#FF6B6B", "#FFD600", "#00BCD4", "#FF9800"]

# ─── Data Loading (cached) ──────────────────────────────────────
@st.cache_data(ttl=3600)
def load_data():
    master_df = load_master_index()
    features_path = os.path.join(config.DATA_DIR, "features.csv")
    features_df = pd.read_csv(features_path) if os.path.exists(features_path) else None
    summary_path = os.path.join(config.DATA_DIR, "training_summary.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    importance_path = os.path.join(config.DATA_DIR, "feature_importance.csv")
    importance_df = pd.read_csv(importance_path) if os.path.exists(importance_path) else None
    return master_df, features_df, summary, importance_df

@st.cache_resource
def load_ml_models():
    try:
        from src.fault_detection import load_models
        return load_models()
    except Exception:
        return None, None, None

@st.cache_resource
def load_lstm():
    try:
        from src.rul_prediction import load_lstm_model
        return load_lstm_model()
    except Exception:
        return None

# ─── Sidebar ─────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-title">⚙️ AI Predictive Maintenance</div>', unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("📂 Navigation", ["🏠 Overview", "📊 Vibration Analysis", "🔍 Fault Detection", "🎯 RUL Prediction"], label_visibility="collapsed")
    st.markdown("---")

    try:
        master_df, features_df, summary, importance_df = load_data()
        data_loaded = True
    except Exception as e:
        st.error(f"⚠️ Data not found. Run `python train.py` first.\n\n{e}")
        data_loaded = False
        master_df = features_df = summary = importance_df = None

    if data_loaded:
        bearings = sorted(master_df["bearing_id"].unique())
        selected_bearing = st.selectbox("🔧 Select Bearing", bearings, format_func=lambda x: f"Bearing {x}")
        st.markdown("---")
        st.markdown("##### 📋 Dataset Info")
        st.caption(f"Bearings: **{len(bearings)}**")
        st.caption(f"Snapshots: **{len(master_df):,}**")
        if features_df is not None:
            st.caption(f"Features: **{len(config.ALL_FEATURES)}**")
        if summary:
            st.caption(f"Train time: **{summary.get('training_time_seconds', '?')}s**")

if not data_loaded:
    st.title("⚙️ AI Predictive Maintenance System")
    st.warning("No training data found. Please run the training pipeline first:")
    st.code("pip install -r requirements.txt\npython train.py", language="bash")
    st.stop()

# ─── Helper Functions ────────────────────────────────────────────
def metric_card(icon, value, label, col):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>""", unsafe_allow_html=True)

def health_gauge(value, title="System Health"):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title=dict(text=title, font=dict(size=16, color="#ddd")),
        number=dict(suffix="%", font=dict(size=36)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor="#555"),
            bar=dict(color="#6C63FF"),
            bgcolor="#1E1E2E",
            bordercolor="#333",
            steps=[
                dict(range=[0, 30], color="rgba(255,23,68,0.2)"),
                dict(range=[30, 60], color="rgba(255,214,0,0.15)"),
                dict(range=[60, 100], color="rgba(0,230,118,0.15)"),
            ],
            threshold=dict(line=dict(color="#FF1744", width=3), thickness=0.8, value=30),
        ),
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=300)
    return fig

def maintenance_alert(rul):
    if rul > config.RUL_HEALTHY_THRESHOLD:
        return "alert-healthy", "🟢", "HEALTHY", "No maintenance required. Machine operating normally."
    elif rul > config.RUL_WARNING_THRESHOLD:
        return "alert-warning", "🟡", "WARNING", "Schedule maintenance within 2 weeks. Early signs of wear detected."
    else:
        return "alert-critical", "🔴", "CRITICAL", "Immediate maintenance required! Machine approaching end of useful life."

# ═══════════════════════════════════════════════════════════════
# PAGE 1: OVERVIEW
# ═══════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("## 🏠 System Overview Dashboard")
    bearing_data = master_df[master_df["bearing_id"] == selected_bearing]
    latest = bearing_data.iloc[-1]

    # Metric cards
    n_healthy = len(master_df[master_df["condition"] == 0]["bearing_id"].unique())
    n_warning = len(master_df[master_df["condition"] == 1]["bearing_id"].unique())
    n_critical = len(master_df[master_df["condition"] == 2]["bearing_id"].unique())

    c1, c2, c3, c4 = st.columns(4)
    metric_card("🔩", str(len(bearings)), "Total Bearings", c1)
    metric_card("✅", str(n_healthy), "Healthy", c2)
    metric_card("⚠️", str(n_warning), "Warning", c3)
    metric_card("🚨", str(n_critical), "Critical", c4)

    st.markdown("")
    col1, col2 = st.columns([1, 1])

    with col1:
        avg_rul = bearing_data["rul_percent"].iloc[-1]
        st.plotly_chart(health_gauge(avg_rul, f"Bearing {selected_bearing} Health"), use_container_width=True)

    with col2:
        # RUL trend
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=bearing_data["timestamp"], y=bearing_data["rul_percent"],
            mode="lines", name="RUL %",
            line=dict(color="#6C63FF", width=2),
            fill="tozeroy", fillcolor="rgba(108,99,255,0.1)",
        ))
        fig.update_layout(**PLOTLY_LAYOUT, title=f"Bearing {selected_bearing} — RUL Trend", xaxis_title="Snapshot", yaxis_title="RUL (%)", height=300)
        st.plotly_chart(fig, use_container_width=True)

    # Maintenance alerts for all bearings
    st.markdown('<div class="section-header">🔔 Maintenance Alerts</div>', unsafe_allow_html=True)
    for bid in bearings:
        bd = master_df[master_df["bearing_id"] == bid]
        rul = bd["rul_percent"].iloc[-1]
        cls, icon, status, msg = maintenance_alert(rul)
        ft = bd["fault_type"].iloc[-1]
        st.markdown(f'<div class="alert-box {cls}">{icon} <b>Bearing {bid}</b> ({ft}) — <b>{status}</b> (RUL: {rul:.1f}%) — {msg}</div>', unsafe_allow_html=True)

    # Severity heatmap
    st.markdown('<div class="section-header">📊 Severity Timeline</div>', unsafe_allow_html=True)
    pivot = master_df.pivot_table(index="bearing_id", columns="timestamp", values="severity", aggfunc="mean")
    sampled_cols = pivot.columns[::max(1, len(pivot.columns)//100)]
    fig = px.imshow(pivot[sampled_cols], color_continuous_scale=["#00E676", "#FFD600", "#FF1744"],
                    labels=dict(x="Snapshot", y="Bearing", color="Severity"), aspect="auto")
    fig.update_layout(**PLOTLY_LAYOUT, title="Bearing Degradation Heatmap", height=250)
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 2: VIBRATION ANALYSIS
# ═══════════════════════════════════════════════════════════════
elif page == "📊 Vibration Analysis":
    st.markdown("## 📊 Vibration Signal Analysis")
    bearing_data = master_df[master_df["bearing_id"] == selected_bearing].sort_values("timestamp")

    snap_idx = st.slider("Select Snapshot", int(bearing_data["timestamp"].min()), int(bearing_data["timestamp"].max()), int(bearing_data["timestamp"].max() // 2))
    row = bearing_data[bearing_data["timestamp"] == snap_idx].iloc[0]

    signal = load_signal(row["signal_file"])
    processed = preprocess_signal(signal)

    col1, col2 = st.columns(2)
    with col1:
        t = np.arange(len(signal)) / config.SAMPLING_RATE * 1000
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=signal, mode="lines", name="Raw", line=dict(color="#6C63FF", width=1)))
        fig.update_layout(**PLOTLY_LAYOUT, title="Raw Vibration Signal", xaxis_title="Time (ms)", yaxis_title="Amplitude", height=350)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=processed, mode="lines", name="Processed", line=dict(color="#00E676", width=1)))
        fig.update_layout(**PLOTLY_LAYOUT, title="Preprocessed Signal", xaxis_title="Time (ms)", yaxis_title="Amplitude", height=350)
        st.plotly_chart(fig, use_container_width=True)

    # FFT
    freqs, mags = compute_fft(processed)
    mask = freqs < config.SAMPLING_RATE / 4
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs[mask], y=mags[mask], mode="lines", name="Spectrum", line=dict(color="#FFD600", width=1), fill="tozeroy", fillcolor="rgba(255,214,0,0.1)"))
    fig.update_layout(**PLOTLY_LAYOUT, title="FFT Frequency Spectrum", xaxis_title="Frequency (Hz)", yaxis_title="Magnitude", height=350)
    st.plotly_chart(fig, use_container_width=True)

    # Feature values
    st.markdown('<div class="section-header">📋 Extracted Features</div>', unsafe_allow_html=True)
    feats = extract_features(processed)
    feat_df = pd.DataFrame([{"Feature": k.replace("_", " ").title(), "Value": f"{v:.6f}"} for k, v in feats.items()])
    c1, c2 = st.columns(2)
    half = len(feat_df) // 2
    c1.dataframe(feat_df.iloc[:half], use_container_width=True, hide_index=True)
    c2.dataframe(feat_df.iloc[half:], use_container_width=True, hide_index=True)

    # Spectrogram
    if features_df is not None:
        st.markdown('<div class="section-header">📈 Feature Trends Over Time</div>', unsafe_allow_html=True)
        bd_feats = features_df[features_df["bearing_id"] == selected_bearing].sort_values("timestamp")
        feat_choice = st.selectbox("Select Feature", config.ALL_FEATURES, index=0)
        fig = go.Figure()
        colors_map = {0: "#00E676", 1: "#FFD600", 2: "#FF1744"}
        for cond in [0, 1, 2]:
            subset = bd_feats[bd_feats["condition"] == cond]
            fig.add_trace(go.Scatter(x=subset["timestamp"], y=subset[feat_choice], mode="markers", name=config.CONDITION_LABELS[cond],
                                     marker=dict(color=colors_map[cond], size=4, opacity=0.7)))
        fig.update_layout(**PLOTLY_LAYOUT, title=f"{feat_choice.upper()} — Bearing {selected_bearing}", xaxis_title="Snapshot", yaxis_title=feat_choice.upper(), height=350)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 3: FAULT DETECTION
# ═══════════════════════════════════════════════════════════════
elif page == "🔍 Fault Detection":
    st.markdown("## 🔍 Fault Detection Results")

    if not summary:
        st.warning("No training results found. Run `python train.py` first.")
        st.stop()

    # Model comparison cards
    c1, c2 = st.columns(2)
    metric_card("🌲", f"{summary.get('rf_accuracy', 0)*100:.1f}%", "Random Forest Accuracy", c1)
    metric_card("⚡", f"{summary.get('svm_accuracy', 0)*100:.1f}%", "SVM Accuracy", c2)
    st.markdown("")

    c1, c2 = st.columns(2)
    metric_card("📊", f"{summary.get('rf_f1', 0)*100:.1f}%", "RF F1 Score", c1)
    metric_card("📊", f"{summary.get('svm_f1', 0)*100:.1f}%", "SVM F1 Score", c2)
    st.markdown("")

    # Confusion matrices from saved plots
    plots_dir = os.path.join(config.DATA_DIR, "plots")
    col1, col2 = st.columns(2)
    rf_cm_path = os.path.join(plots_dir, "rf_confusion_matrix.png")
    svm_cm_path = os.path.join(plots_dir, "svm_confusion_matrix.png")
    if os.path.exists(rf_cm_path):
        col1.image(rf_cm_path, caption="Random Forest Confusion Matrix", use_container_width=True)
    if os.path.exists(svm_cm_path):
        col2.image(svm_cm_path, caption="SVM Confusion Matrix", use_container_width=True)

    # Feature importance
    if importance_df is not None:
        st.markdown('<div class="section-header">🏆 Feature Importance (Random Forest)</div>', unsafe_allow_html=True)
        top_imp = importance_df.head(14).iloc[::-1]
        fig = go.Figure(go.Bar(
            x=top_imp["importance"], y=top_imp["feature"], orientation="h",
            marker=dict(color=top_imp["importance"], colorscale=[[0, "#6C63FF"], [1, "#00E676"]], line=dict(width=0)),
        ))
        fig.update_layout(**PLOTLY_LAYOUT, title="Top Features by Importance", xaxis_title="Importance", height=450)
        st.plotly_chart(fig, use_container_width=True)

    # Per-bearing classification
    if features_df is not None:
        st.markdown('<div class="section-header">🔧 Per-Bearing Condition Distribution</div>', unsafe_allow_html=True)
        cond_counts = features_df.groupby(["bearing_id", "condition"]).size().unstack(fill_value=0)
        cond_counts.columns = [config.CONDITION_LABELS[c] for c in cond_counts.columns]
        fig = go.Figure()
        for i, col_name in enumerate(cond_counts.columns):
            fig.add_trace(go.Bar(x=[f"Bearing {b}" for b in cond_counts.index], y=cond_counts[col_name], name=col_name,
                                 marker_color=list(config.CONDITION_COLORS.values())[i]))
        fig.update_layout(**PLOTLY_LAYOUT, barmode="stack", title="Condition Distribution", height=400)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════════
# PAGE 4: RUL PREDICTION
# ═══════════════════════════════════════════════════════════════
elif page == "🎯 RUL Prediction":
    st.markdown("## 🎯 Remaining Useful Life Prediction")

    if not summary:
        st.warning("No training results found. Run `python train.py` first.")
        st.stop()

    # LSTM metrics
    c1, c2, c3 = st.columns(3)
    metric_card("📉", f"{summary.get('lstm_rmse', 0):.2f}", "LSTM RMSE", c1)
    metric_card("📏", f"{summary.get('lstm_mae', 0):.2f}", "LSTM MAE", c2)
    metric_card("⏱️", f"{summary.get('training_time_seconds', 0):.0f}s", "Training Time", c3)
    st.markdown("")

    # RUL prediction plot
    plots_dir = os.path.join(config.DATA_DIR, "plots")
    rul_path = os.path.join(plots_dir, "rul_prediction.png")
    if os.path.exists(rul_path):
        st.image(rul_path, caption="Actual vs Predicted RUL", use_container_width=True)

    # Training history
    hist_path = os.path.join(plots_dir, "lstm_training_history.png")
    if os.path.exists(hist_path):
        st.image(hist_path, caption="LSTM Training History", use_container_width=True)

    # Per-bearing RUL progress bars
    st.markdown('<div class="section-header">🔧 Per-Bearing RUL Status</div>', unsafe_allow_html=True)
    for bid in sorted(master_df["bearing_id"].unique()):
        bd = master_df[master_df["bearing_id"] == bid]
        rul = bd["rul_percent"].iloc[-1]
        ft = bd["fault_type"].iloc[-1]
        cls, icon, status, msg = maintenance_alert(rul)

        col1, col2, col3 = st.columns([2, 4, 2])
        col1.markdown(f"**{icon} Bearing {bid}** ({ft})")
        col2.progress(max(0, min(100, int(rul))), text=f"RUL: {rul:.1f}%")
        col3.markdown(f"**{status}**")

    # Degradation plots
    st.markdown('<div class="section-header">📈 Degradation Curves</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, bid in enumerate(sorted(master_df["bearing_id"].unique())):
        deg_path = os.path.join(plots_dir, f"degradation_bearing_{bid}.png")
        if os.path.exists(deg_path):
            cols[i % 2].image(deg_path, caption=f"Bearing {bid} Degradation", use_container_width=True)

    # Maintenance recommendations
    st.markdown('<div class="section-header">🛠️ Maintenance Recommendations</div>', unsafe_allow_html=True)
    for bid in sorted(master_df["bearing_id"].unique()):
        bd = master_df[master_df["bearing_id"] == bid]
        rul = bd["rul_percent"].iloc[-1]
        cls, icon, status, msg = maintenance_alert(rul)
        st.markdown(f'<div class="alert-box {cls}">{icon} <b>Bearing {bid}</b> — <b>{status}</b> — {msg}</div>', unsafe_allow_html=True)
