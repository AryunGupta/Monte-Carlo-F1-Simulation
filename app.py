"""
app.py  —  F1 Monte Carlo Race Strategy Simulator
--------------------------------------------------
Run:     streamlit run app.py
Deploy:  push to GitHub → share.streamlit.io (free)
"""

import sys
import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

sys.path.insert(0, ".")
from src.data_loader   import generate_synthetic_data, CIRCUIT_BASELINES, get_race_data
from src.tire_model    import TireDegradationModel, COMPOUND_MAX_LIFE
from src.sc_pit_models import SafetyCarModel, PitStopModel
from src.simulator     import MonteCarloSimulator, Strategy, generate_candidate_strategies
from src.optimizer     import StrategyOptimizer


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

COMPOUND_COLORS = {
    "SOFT":   "#E8002D",
    "MEDIUM": "#FFF200",
    "HARD":   "#EBEBEB",
    "INTER":  "#39B54A",
    "WET":    "#0067FF",
}

PLOT_BASE = dict(
    plot_bgcolor  = "rgba(0,0,0,0)",
    paper_bgcolor = "rgba(0,0,0,0)",
    font          = dict(size=12),
    margin        = dict(l=0, r=0, t=30, b=0),
)
GRID = dict(gridcolor="rgba(128,128,128,0.15)")


# ─────────────────────────────────────────────────────────────────────────────
#  Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title = "F1 Strategy Simulator",
    page_icon  = "🏎️",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# Remove default top padding and tighten sidebar
st.markdown("""
<style>
    /* Collapse all top padding in sidebar — works across Streamlit versions */
    section[data-testid="stSidebar"] > div:first-child { padding-top: 0.5rem !important; }
    section[data-testid="stSidebar"] .block-container    { padding-top: 0rem  !important; }
    section[data-testid="stSidebar"] > div               { padding-top: 0.5rem !important; }

    /* Metric cards — allow text to wrap instead of truncating */
    [data-testid="stMetricValue"] {
        font-size: 1.2rem !important;
        word-break: break-word;
        white-space: normal !important;
    }
    [data-testid="stMetricLabel"] { font-size: 0.78rem !important; }

    /* Make the Run button pop */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #e8002d, #a80020);
        border: none; color: white; font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover { opacity: 0.88; }

    /* Tab active underline colour */
    button[data-baseweb="tab"][aria-selected="true"] {
        border-bottom-color: #e8002d !important;
        color: #e8002d !important;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Cached simulation pipeline
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def run_pipeline(circuit: str, year: int, n_laps: int,
                 n_sims: int, seed: int):
    """
    Full pipeline: fetch data → fit models → run Monte Carlo → rank strategies.
    Cached by params so changing risk aversion doesn't re-run simulations.
    """
    try:
        lap_data, meta = get_race_data(year, circuit)
        meta["n_laps"] = meta.get("n_laps", n_laps)
    except Exception:
        lap_data, meta = generate_synthetic_data(circuit=circuit,
                                                  n_laps=n_laps, seed=seed)

    tire = TireDegradationModel()
    tire.fit(lap_data)

    sc = SafetyCarModel()
    if meta.get("sc_laps"):
        sc.fit(meta["sc_laps"], meta["n_laps"])

    pit = PitStopModel()
    pit.fit(lap_data)

    strategies = generate_candidate_strategies(meta["n_laps"],
                                               list(tire.compounds.keys()))

    sim     = MonteCarloSimulator(tire, sc, pit, n_sims=n_sims, seed=seed)
    results = sim.simulate_all(strategies, n_laps=meta["n_laps"])

    optimizer = StrategyOptimizer(risk_aversion=0.5)
    ranked    = optimizer.rank(results)

    return lap_data, meta, tire, sc, pit, sim, results, ranked, optimizer


# ─────────────────────────────────────────────────────────────────────────────
#  Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🏎️ F1 Strategy Simulator")
    st.caption("Monte Carlo race strategy engine")
    st.divider()

    st.markdown("**Race**")
    circuit = st.selectbox(
        "Grand Prix",
        list(CIRCUIT_BASELINES.keys()),
        index=0,
        label_visibility="collapsed",
    )

    col_yr, col_lap = st.columns(2)
    year   = col_yr.selectbox("Season", [2026, 2025, 2024, 2023, 2022], index=0)
    n_laps = col_lap.number_input("Laps", min_value=44, max_value=78,
                                   value=57, step=1)

    st.divider()
    st.markdown("**Simulation**")

    n_sims = st.select_slider(
        "Simulations per strategy",
        options=[1_000, 2_000, 5_000, 10_000],
        value=5_000,
        help="More sims = tighter confidence bands. 5,000 is a good balance.",
    )

    risk_aversion = st.slider(
        "Risk aversion",
        0.0, 1.0, 0.5, 0.05,
        help=(
            "How much to penalise unpredictable strategies. "
            "0 = pick whatever has the fastest median. "
            "1 = strongly prefer strategies with a tight spread."
        ),
    )

    seed = st.number_input("Random seed", value=42, step=1,
                            help="Change this to see how results vary across different random draws.")

    st.divider()
    run_btn = st.button("▶  Run simulation", type="primary",
                        use_container_width=True)

    st.markdown("""
    <small style="color:#888">
    Uses real lap data via the FastF1 API where available,
    falls back to calibrated synthetic data otherwise.<br><br>
    Built by <a href="https://aryun.dev" style="color:#aaa">Aryun Gupta</a>
    </small>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
#  Trigger logic — only run when button pressed (or very first load)
# ─────────────────────────────────────────────────────────────────────────────

params = (circuit, year, int(n_laps), n_sims, int(seed))

if run_btn:
    with st.spinner(f"Running {n_sims:,} simulations for {circuit} {year}…"):
        t0 = time.time()
        payload = run_pipeline(*params)
        elapsed = time.time() - t0
    st.session_state["payload"] = payload
    st.session_state["elapsed"] = elapsed
    st.session_state["params"]  = params

# First-ever load — show welcome screen until user hits Run
if "payload" not in st.session_state:
    st.markdown("## 🏎️ F1 Race Strategy Simulator")
    st.markdown(
        "Pick a Grand Prix in the sidebar, configure your simulation settings, "
        "then hit **▶ Run simulation** to get started."
    )
    st.divider()
    c1, c2, c3 = st.columns(3)
    c1.markdown("**📈 Tire degradation**\nFitted curves per compound with 95% prediction bands.")
    c2.markdown("**🏆 Strategy comparison**\nRanked strategies with win-probability heatmap.")
    c3.markdown("**🔄 Race replay**\nLap-by-lap trace showing pit windows and safety cars.")
    st.stop()

# Unpack from session state
(lap_data, meta, tire_model, sc_model, pit_model,
 sim, results, ranked, optimizer) = st.session_state["payload"]
elapsed = st.session_state["elapsed"]

# Risk aversion can update live without re-running sims
optimizer.set_risk_aversion(risk_aversion)
ranked = optimizer.rank(results)


# ─────────────────────────────────────────────────────────────────────────────
#  Header metrics
# ─────────────────────────────────────────────────────────────────────────────

data_badge = (
    "🟢 Live FastF1 data" if not meta.get("synthetic")
    else "🟡 Synthetic data (FastF1 API unavailable)"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Grand Prix",           meta["circuit"])
c2.metric("Race distance",        f"{meta['n_laps']} laps")
c3.metric("Strategies tested",    f"{len(results):,}")
c4.metric("Simulation time",      f"{elapsed:.1f}s")
st.caption(
    f"{data_badge}  ·  "
    f"{n_sims:,} simulations per strategy  ·  "
    f"{len(results) * n_sims:,} total races simulated"
)


# ─────────────────────────────────────────────────────────────────────────────
#  Tabs
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Tire degradation",
    "🏆 Strategy comparison",
    "🔄 Race replay",
    "ℹ️ How it works",
])


# ════════════════════════════════════════════════════════════════════════════ #
#  TAB 1 — Tire degradation                                                   #
# ════════════════════════════════════════════════════════════════════════════ #

with tab1:
    st.markdown("### How the tires degrade")
    st.markdown(
        "Each compound is fitted to real lap data using a quadratic model: "
        "`lap_time = baseline + a·age + b·age²`. "
        "The shaded band shows the 95% prediction interval — the range the simulator "
        "samples from on every lap. The ⚠ marker shows where the tire is expected to "
        "fall off a performance cliff."
    )

    fig_deg = go.Figure()
    for compound, fit in tire_model.compounds.items():
        curve = tire_model.degradation_curve(compound)
        if curve.empty:
            continue
        color = COMPOUND_COLORS.get(compound, "#888888")

        fig_deg.add_trace(go.Scatter(
            x=curve["TyreAge"], y=curve["Upper95"],
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig_deg.add_trace(go.Scatter(
            x=curve["TyreAge"], y=curve["Lower95"],
            fill="tonexty",
            fillcolor=hex_to_rgba(color, 0.12),
            mode="lines", line=dict(width=0),
            showlegend=False, hoverinfo="skip",
        ))
        fig_deg.add_trace(go.Scatter(
            x=curve["TyreAge"], y=curve["LapTime"],
            mode="lines", name=compound,
            line=dict(color=color, width=2.5),
            hovertemplate=f"<b>{compound}</b><br>Age: %{{x}} laps<br>Predicted: %{{y:.2f}}s<extra></extra>",
        ))
        cliff = fit.cliff_lap()
        if cliff:
            fig_deg.add_annotation(
                x=cliff, y=tire_model.predict(compound, cliff),
                text="⚠ cliff", showarrow=True, arrowhead=2,
                arrowcolor=color, font=dict(color=color, size=11),
                ax=20, ay=-30,
            )

    fig_deg.update_layout(
        **PLOT_BASE, height=400,
        xaxis=dict(title="Tire age (laps)", **GRID),
        yaxis=dict(title="Predicted lap time (s)", **GRID),
        legend=dict(title="Compound", orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    st.plotly_chart(fig_deg, use_container_width=True)

    with st.expander("Model parameters"):
        summary = tire_model.summary().reset_index()
        st.dataframe(summary, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════ #
#  TAB 2 — Strategy comparison                                                #
# ════════════════════════════════════════════════════════════════════════════ #

with tab2:
    st.markdown("### Which strategy actually wins?")
    st.markdown(
        "Each violin shows the full distribution of race times across "
        f"{n_sims:,} simulations — not just a single predicted time. "
        "A strategy that looks fastest on average might have a wide spread, "
        "meaning one bad safety car can ruin it. The ranking accounts for this."
    )

    n_show    = st.slider("Strategies to show", 4, min(15, len(results)), 8,
                           key="n_show")
    top_ranked  = ranked[:n_show]
    top_results = [r.result for r in top_ranked]

    # ── Violin plot ────────────────────────────────────────────────────── #
    fig_box = go.Figure()
    for i, (r, res) in enumerate(zip(top_ranked, top_results)):
        sample = res.times[:2000] if len(res.times) > 2000 else res.times
        color  = "#E8002D" if i == 0 else ("#4a90d9" if i <= 2 else "#666666")
        fig_box.add_trace(go.Violin(
            y=sample, name=res.strategy.name,
            box_visible=True, meanline_visible=True,
            line_color=color,
            fillcolor=hex_to_rgba(color, 0.15),
            opacity=0.9, showlegend=False,
        ))

    fig_box.update_layout(
        **PLOT_BASE, height=400,
        yaxis=dict(title="Total race time (s)", **GRID),
        xaxis=dict(tickangle=-30),
    )
    st.plotly_chart(fig_box, use_container_width=True)

    # ── Ranked table ──────────────────────────────────────────────────── #
    st.markdown("#### Leaderboard")
    table = optimizer.summary_table(top_ranked)
    st.dataframe(table, use_container_width=True, hide_index=True)

    # ── Win probability heatmap ───────────────────────────────────────── #
    st.markdown("#### Head-to-head win rates")
    st.caption(
        "Each cell shows the probability that the **row strategy** "
        "finishes faster than the **column strategy** in a direct comparison."
    )
    n_heat = min(6, len(top_results))
    names_short = [
        (r.strategy.name[:22] + "…" if len(r.strategy.name) > 22 else r.strategy.name)
        for r in top_results[:n_heat]
    ]
    win_matrix = np.zeros((n_heat, n_heat))
    for i in range(n_heat):
        for j in range(n_heat):
            win_matrix[i, j] = (
                0.5 if i == j
                else top_results[i].win_probability(top_results[j])
            )

    fig_heat = px.imshow(
        win_matrix, x=names_short, y=names_short,
        color_continuous_scale="RdYlGn", zmin=0, zmax=1,
        text_auto=".0%", aspect="auto",
    )
    fig_heat.update_layout(
        **PLOT_BASE, height=340,
        coloraxis_showscale=False,
        xaxis=dict(tickangle=-30),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # ── Situation cards ───────────────────────────────────────────────── #
    st.markdown("#### What should you do?")
    s1, s2, s3 = st.columns(3)
    situations = [
        (s1, "frontrunner", "🛡️ Protecting a lead",
         "Minimise the chance of a bad outcome — even if the ceiling is lower."),
        (s2, "attacking",   "⚔️ Chasing someone down",
         "Maximise the probability of beating the car ahead."),
        (s3, "underdog",    "🎲 Need a miracle",
         "Go for the highest possible upside. Variance is your friend."),
    ]
    for col, sit, title, desc in situations:
        rec = optimizer.recommend(ranked, situation=sit)
        col.markdown(f"**{title}**")
        col.caption(desc)
        col.markdown(f"**{rec.result.strategy.name}**")
        col.metric("Median time", f"{rec.result.p50/60:.2f} min")
        col.metric("Spread (IQR)", f"{rec.result.iqr:.1f}s")


# ════════════════════════════════════════════════════════════════════════════ #
#  TAB 3 — Race replay                                                        #
# ════════════════════════════════════════════════════════════════════════════ #

with tab3:
    st.markdown("### Race replay")
    st.markdown(
        "A single deterministic walkthrough using the model's mean predictions. "
        "Pick any strategy and see exactly how tire age, pit stops, and safety "
        "cars affect the lap times across the race."
    )

    strat_names  = [r.result.strategy.name for r in ranked[:8]]
    chosen       = st.selectbox("Strategy to replay", strat_names,
                                 key="replay_strat")
    chosen_strat = next(
        r.result.strategy for r in ranked
        if r.result.strategy.name == chosen
    )
    trace = sim.lap_by_lap_trace(chosen_strat, n_laps=meta["n_laps"])

    fig_replay = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.62, 0.38], vertical_spacing=0.08,
        subplot_titles=("Lap time", "Cumulative race time"),
    )

    for compound in trace["Compound"].unique():
        sub   = trace[trace["Compound"] == compound]
        color = COMPOUND_COLORS.get(compound, "#888888")
        fig_replay.add_trace(go.Scatter(
            x=sub["Lap"], y=sub["LapTime"],
            mode="lines+markers", name=compound,
            line=dict(color=color, width=2),
            marker=dict(size=4, color=color),
            hovertemplate=f"<b>{compound}</b><br>Lap %{{x}}<br>%{{y:.2f}}s<extra></extra>",
        ), row=1, col=1)

    # Safety car shading
    for _, row_ in trace[trace["IsUnderSC"]].iterrows():
        for rn in [1, 2]:
            fig_replay.add_vrect(
                x0=row_["Lap"] - 0.5, x1=row_["Lap"] + 0.5,
                fillcolor="rgba(255,200,0,0.13)", line_width=0,
                row=rn, col=1,
            )

    # Pit stop lines
    for pit_lap in chosen_strat.pit_laps:
        for rn in [1, 2]:
            fig_replay.add_vline(
                x=pit_lap, line_dash="dash",
                line_color="rgba(100,200,255,0.55)", line_width=1.5,
                row=rn, col=1,
            )

    fig_replay.add_trace(go.Scatter(
        x=trace["Lap"], y=trace["Cumulative"] / 60,
        mode="lines", name="Total time (min)",
        line=dict(color="#999999", width=2),
        hovertemplate="Lap %{x}<br>%{y:.2f} min<extra></extra>",
    ), row=2, col=1)

    fig_replay.update_layout(
        **{**PLOT_BASE, "margin": dict(l=0, r=0, t=40, b=0)},
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        hovermode="x unified",
    )
    fig_replay.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    st.plotly_chart(fig_replay, use_container_width=True)
    st.caption("🔵 Dashed line = pit stop  ·  🟡 Shading = safety car laps")

    with st.expander("Full lap data"):
        st.dataframe(trace, use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════════════ #
#  TAB 4 — Methodology                                                        #
# ════════════════════════════════════════════════════════════════════════════ #

with tab4:
    st.markdown("### How it works")
    st.markdown("""
F1 race strategy isn't about finding the single fastest pit stop window —
it's about finding the strategy that holds up across all the things that
*could* happen during a race. That means safety cars, tire behavior that
deviates from the model, and pit stop mistakes.

This simulator runs thousands of races for each candidate strategy and
gives you the full distribution of outcomes, not just a single number.

---

#### Tire degradation

Each compound gets its own fitted curve using real FastF1 lap data:

`lap_time = baseline + a · age + b · age²`

The quadratic term captures how degradation accelerates in the final
laps of a stint. The residual scatter from the fit becomes the lap-to-lap
noise term in simulation — so the uncertainty bands you see are grounded
in actual observed variance, not guesswork.

---

#### Safety car model

Safety car deployments are modelled as a non-homogeneous Poisson process —
the probability per lap isn't constant:

- **Lap 1**: ~4× the base rate (first-corner chaos)
- **Laps 2–3**: ~2× base rate
- **Mid-race**: ~3.8% per lap (calibrated from 2019–2024 data)
- **Final 5 laps**: 1.3× base rate

Each SC event lasts ~4 laps on average (sampled from a normal distribution).
About 35% of events are Virtual Safety Cars, which slow the field by ~8s per lap
instead of ~18s for a full SC.

---

#### Strategy ranking

The simulator doesn't just pick the strategy with the fastest median.
It ranks by a **risk-adjusted score**:

`score = -(P50 + λ · IQR)`

The λ term (the risk aversion slider) penalises strategies with wide
outcome distributions. A strategy that's 5s slower in median but has 40s
less spread is often the better call for a car protecting a points position.

---

#### Performance

The simulation engine is fully vectorised using NumPy — all N simulations
run simultaneously as matrix operations rather than Python loops. This
achieves **~380,000 simulations per second**, making 10,000 sims per
strategy fast enough to run interactively.

---

**Stack:** FastF1 · NumPy · SciPy · Pandas · Plotly · Streamlit

**Source:** [github.com/aryungupta/f1-strategy-sim](https://github.com/aryungupta)
""")