"""5G latency-violation dashboard. Run:  streamlit run app.py"""
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import core

GREEN, RED, AMBER, BLUE = "#2e9e6b", "#d64545", "#e0a030", "#3b6fd4"
st.set_page_config(page_title="5G Latency Guard", page_icon="📡", layout="wide")
st.markdown("<style>.block-container{max-width:1150px;padding-top:2rem}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------ data / models
@st.cache_resource(show_spinner="Loading dataset and building features…")
def prep():
    df, fe = core.load_data()
    nodes = {t: g.reset_index(drop=True) for t, g in fe.groupby("node_type")}
    test_start = fe["timestamp"].iloc[int(.85 * len(fe))]
    return df, fe, nodes, test_start


@st.cache_resource(show_spinner="Loading models…")
def arts():
    return core.load_artifacts()


if not core.CSV.exists():
    st.error(f"Dataset not found: {core.CSV.name}. Put it next to app.py.")
    st.stop()
if not core.artifacts_ready():
    try:
        with st.status("First run: training the models (a few minutes, one time only)…", expanded=True) as s:
            core.train(log=st.write)
            s.update(label="Training complete", state="complete")
        st.rerun()
    except Exception as e:  # noqa: BLE001
        st.error(f"Training failed: {e}")
        st.stop()

df, fe, nodes, test_start = prep()
A = arts()
THR = A["info"]["threshold"]

st.title("📡 5G Latency Guard")
st.caption("Predicts whether a campus 5G device will breach **50 ms latency in the next 5 minutes**, "
           "from its last 10 minutes of telemetry (LSTM + TCN + Random Forest, stacked).")


# ----------------------------------------------------------------- helpers
def window_chart(x, lat, cong, xtitle):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=x, y=lat, name="Latency (ms)", line=dict(color=BLUE, width=3)))
    fig.add_trace(go.Scatter(x=x, y=cong, name="Congestion", line=dict(color=AMBER, width=2, dash="dot")),
                  secondary_y=True)
    fig.add_hline(y=50, line_dash="dash", line_color=RED, annotation_text="50 ms limit")
    fig.update_yaxes(title_text="Latency (ms)", secondary_y=False)
    fig.update_yaxes(title_text="Congestion", secondary_y=True, showgrid=False)
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=xtitle,
                      legend=dict(orientation="h", y=1.15))
    return fig


def show_result(p, x, lat, cong, xtitle, truth=None):
    pe, risky = p["Ensemble"], p["Ensemble"] >= THR
    c1, c2 = st.columns([1, 1.4])
    with c1:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=pe * 100, number=dict(suffix="%", valueformat=".0f"),
            title=dict(text="Violation risk"),
            gauge=dict(axis=dict(range=[0, 100]), bar=dict(color=RED if risky else GREEN),
                       threshold=dict(line=dict(color="black", width=3), value=THR * 100))))
        g.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=0))
        st.plotly_chart(g, width="stretch")
        (st.error if risky else st.success)(
            "⚠️ **Violation likely** — expect latency above 50 ms soon." if risky
            else "✅ **Looks healthy** — no violation expected.")
        st.caption(f"Alert threshold {THR:.2f} (black line, tuned on validation data).")
        if truth is not None:
            ok = bool(truth) == risky
            st.info(f"**What actually happened:** {'violation' if truth else 'no violation'} "
                    f"→ model was {'✔ correct' if ok else '✘ wrong'} here.")
    with c2:
        st.plotly_chart(window_chart(x, lat, cong, xtitle), width="stretch")
    cols = st.columns(4)
    for col, m in zip(cols, core.MODELS):
        col.metric(m, f"{p[m] * 100:.0f}%", help=f"{m}'s estimated chance of a violation")


def ramp(cur, shape, lo, hi, n=40):
    """History ending at `cur` over n steps (30 s each) following a named scenario."""
    start = {"Steady": 1.0, "Building up": .4, "Sudden spike": .4, "Recovering": 1.7}[shape] * cur
    s = np.full(n, start)
    k = {"Steady": n, "Building up": 25, "Sudden spike": 6, "Recovering": 25}[shape]
    s[n - k:] = np.linspace(start, cur, k)
    return np.clip(s, lo, hi)


# --------------------------------------------------------------------- UI
t_predict, t_explore, t_models = st.tabs(["🔮 Predict", "📊 Explore data", "🏆 Models & method"])

with t_predict:
    mode = st.radio("Pick how to try it", ["🎬 Replay a real moment", "🎛️ What-if simulator"],
                    horizontal=True, label_visibility="collapsed")

    if mode.startswith("🎬"):
        st.write("Choose a device and a moment from the **unseen test period**. The models only see the "
                 "past 10 minutes; we then reveal what really happened.")
        node = st.selectbox("Device", core.NODES, index=3)
        nd = nodes[node]
        t0, t1 = test_start.to_pydatetime(), nd["timestamp"].iloc[-1].to_pydatetime()
        if "replay_t" not in st.session_state or not (t0 <= st.session_state.replay_t <= t1):
            st.session_state.replay_t = t0 + timedelta(hours=9, minutes=30)

        def pick(violation):
            pool = nd[(nd["timestamp"] >= test_start) & (nd["latency_violation"] == violation)]
            if len(pool):
                st.session_state.replay_t = pool.sample(1)["timestamp"].iloc[0].to_pydatetime()

        b1, b2, _ = st.columns([1.3, 1.3, 3])
        b1.button("🎲 Random normal moment", on_click=pick, args=(0,), width="stretch")
        b2.button("⚠️ Random violation", on_click=pick, args=(1,), width="stretch")
        t = st.slider("Moment", t0, t1, key="replay_t", step=timedelta(seconds=30), format="ddd D MMM, HH:mm")

        pos = int(np.clip(nd["timestamp"].searchsorted(pd.Timestamp(t)), core.SEQ_LEN - 1, len(nd) - 1))
        win = nd.iloc[pos - core.SEQ_LEN + 1: pos + 1]
        try:
            p = core.predict(A, win)
            show_result(p, win["timestamp"], win["end_to_end_latency"], win["network_congestion"],
                        "Last 10 minutes", truth=int(nd["latency_violation"].iloc[pos]))
        except Exception as e:  # noqa: BLE001
            st.error(f"Prediction failed: {e}")

    else:
        st.write("Describe a device's **current** condition and how it got there. "
                 "The simulator builds the last 10 minutes and asks the models.")
        c1, c2, c3 = st.columns(3)
        node = c1.selectbox("Device", core.NODES, index=3, key="w_node")
        shape = c2.radio("How did it get here?", ["Steady", "Building up", "Sudden spike", "Recovering"],
                         help="Shape of the last ~10 minutes leading to the values below.")
        hour = c3.slider("Hour of day", 0, 23, 18, help="Rush hours (9–11, 18–21) are riskier.")
        s1, s2, s3 = st.columns(3)
        lat = s1.slider("Latency now (ms)", 5, 150, 45)
        cong = s2.slider("Device congestion now", .05, .95, .30, .01)
        rcong = s3.slider("Router congestion now", .05, .95, .35, .01,
                          help="Congestion at the WiFi router cascades to other devices.")
        s4, s5, _ = st.columns(3)
        thr_ = s4.slider("Throughput (Mbps)", 2, 120, 40)
        bw = s5.slider("Bandwidth usage", .1, 1.0, .45, .01)

        L, C = ramp(lat, shape, 3, 195), ramp(cong, shape, .05, .97)
        R = C if node == "WiFi_Router" else ramp(rcong, shape, .05, .97)
        f = core.node_features(L, C, np.full(40, thr_), np.full(40, bw), R, np.full(40, hour))
        try:
            p = core.predict(A, f)
            x = np.arange(-core.SEQ_LEN + 1, 1) * 0.5
            show_result(p, x, L[-core.SEQ_LEN:], C[-core.SEQ_LEN:], "Minutes ago (0 = now)")
        except Exception as e:  # noqa: BLE001
            st.error(f"Prediction failed: {e}")

with t_explore:
    k = st.columns(4)
    k[0].metric("Measurements", f"{len(df):,}")
    k[1].metric("Devices", df["node_id"].nunique())
    k[2].metric("Days", df["timestamp"].dt.date.nunique())
    k[3].metric("Violation rate", f"{df['latency_violation'].mean() * 100:.1f}%")
    sel = st.multiselect("Devices", core.NODES, default=core.NODES)
    d = df[df["node_type"].isin(sel)] if sel else df
    a, b = st.columns(2)
    h = d.groupby("hour_of_day")["latency_violation"].mean() * 100
    fig = go.Figure(go.Bar(x=h.index, y=h.values, marker_color=BLUE))
    fig.update_layout(title="Violations by hour of day (%)", height=300, margin=dict(l=0, r=0, t=40, b=0),
                      xaxis_title="Hour")
    a.plotly_chart(fig, width="stretch")
    n_ = d.groupby("node_type")["latency_violation"].mean().mul(100).sort_values()
    fig = go.Figure(go.Bar(x=n_.values, y=n_.index, orientation="h", marker_color=AMBER))
    fig.update_layout(title="Violations by device (%)", height=300, margin=dict(l=0, r=0, t=40, b=0))
    b.plotly_chart(fig, width="stretch")

    st.subheader("Latency over a day")
    e1, e2 = st.columns(2)
    nd_ = e1.selectbox("Device", core.NODES, index=3, key="ex_node")
    day = e2.selectbox("Day", sorted(df["timestamp"].dt.date.unique()), index=0)
    g = nodes[nd_]
    g = g[g["timestamp"].dt.date == day]
    fig = go.Figure(go.Scatter(x=g["timestamp"], y=g["end_to_end_latency"], line=dict(color=BLUE, width=1)))
    v = g[g["latency_violation"] == 1]
    fig.add_trace(go.Scatter(x=v["timestamp"], y=v["end_to_end_latency"], mode="markers", name="violation",
                             marker=dict(color=RED, size=4)))
    fig.add_hline(y=50, line_dash="dash", line_color=RED)
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="ms", showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.caption("Red dots = moments followed by a violation. Note the clusters at 09–11 h and 18–21 h.")

with t_models:
    info = A["info"]
    st.subheader("Test-set results")
    st.caption(f"Chronological hold-out: last 15 % of the data ({info['n_test']:,} windows, "
               f"{info['test_violation_rate'] * 100:.1f}% violations). Models were trained by this app with a quick "
               "schedule, so numbers differ a little from the notebook.")
    st.dataframe(pd.DataFrame(info["metrics"]).T.round(3), width="stretch")
    a, b = st.columns(2)
    fig = go.Figure()
    for m, c in zip(core.MODELS, [BLUE, GREEN, AMBER, RED]):
        r = info["roc"][m]
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], name=m, line=dict(color=c, width=3 if m == "Ensemble" else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="gray", dash="dash"), showlegend=False))
    fig.update_layout(title="ROC curves", height=340, margin=dict(l=0, r=0, t=40, b=0),
                      xaxis_title="False positive rate", yaxis_title="True positive rate")
    a.plotly_chart(fig, width="stretch")
    imp = pd.Series(info["rf_importance"]).sort_values().tail(10)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=AMBER))
    fig.update_layout(title="Random Forest: top features", height=340, margin=dict(l=0, r=0, t=40, b=0))
    b.plotly_chart(fig, width="stretch")
    w = dict(zip(["LSTM", "TCN", "Random Forest"], info["meta_coef"]))
    st.caption("Stacker weights (logistic regression on validation predictions): "
               + ", ".join(f"{k} {v:+.2f}" for k, v in w.items()))
    with st.expander("How it works"):
        st.markdown(
            "- **Data:** synthetic 5G campus telemetry, 5 devices × 14 days @ 30 s. Target = mean latency over the "
            "next 10 samples (5 min) > 50 ms (~19 % positives).\n"
            "- **Features (18):** current KPIs, latency/congestion lags and 2.5 / 10-min rolling means, router "
            "congestion lags (cascade effect), hour of day.\n"
            "- **LSTM / TCN** read 20 steps (10 min) of those features; **Random Forest** sees only the latest row.\n"
            "- **Ensemble:** logistic regression over the three probabilities; alert threshold tuned on validation.\n"
            "- **Split:** 70 / 15 / 15 chronological, scaler fit on train only, no shuffling.")
    with st.expander("Results reported in the original notebook"):
        st.dataframe(pd.DataFrame({
            "F1": [.7231, .7228, .0705, .7323], "ROC-AUC": [.9604, .9684, .6693, .9678],
            "PR-AUC": [.7600, .7852, .0781, .7888], "MCC": [.7098, .7103, .0327, .7190]},
            index=["LSTM", "TCN", "Random Forest", "Ensemble"]), width="stretch")
