# 🏎️ F1 Monte Carlo Race Strategy Simulator

**[Live demo →](https://aryun-f1-strategy.streamlit.app)**  |  **[Portfolio →](https://aryun.dev)**

A probabilistic race strategy engine that mirrors what F1 teams use on the pit wall.
Instead of picking strategies on expected lap time alone, it runs **10,000 Monte Carlo
simulations** per candidate and outputs a full distribution — letting you compare
strategies by risk-adjusted outcome, not just median pace.

---

## What it does

| Component | What it models |
|---|---|
| **Tire degradation** | Quadratic polynomial fit per compound (SOFT/MEDIUM/HARD) from FastF1 lap data. Residual σ used as stochastic noise term. |
| **Safety car** | Non-homogeneous Poisson process. Rate varies by lap (4× on lap 1, calibrated from 2019–2024). VSC/SC distinction. |
| **Pit stop time** | Normal distribution (~22.5s ± 1.2s). Estimated from real PitIn/PitOut deltas. |
| **Monte Carlo engine** | 10,000 races per strategy. Vectorised NumPy draws. ~600ms for 100 candidate strategies. |
| **Strategy optimizer** | Risk-adjusted score = -(P50 + λ·IQR). λ is user-tunable. Identifies optimal, conservative, and aggressive strategies. |

---

## Key design decisions

**Why Monte Carlo instead of a deterministic model?**  
Race strategy is irreducibly stochastic. Safety car timing, tire deg variance, and pit
execution errors can swing a race outcome by 20+ seconds. A single predicted time is
misleading — you need the distribution.

**Why quadratic tire degradation?**  
Linear models underfit late-stint behaviour. Tree models overfit sparse stint data.
Quadratic polynomials match published F1 strategy literature and fit cleanly to
the data available per compound.

**Why risk-adjusted ranking?**  
P50 alone is naive. A frontrunner protecting a championship lead should prefer a
5s-slower strategy with 40s less spread over the "fastest" strategy with high
variance. The IQR penalty captures this.

---

## Architecture

```
f1_strategy_sim/
├── app.py                  # Streamlit dashboard
├── src/
│   ├── data_loader.py      # FastF1 ingestion + synthetic fallback
│   ├── tire_model.py       # Quadratic deg fit + uncertainty
│   ├── sc_pit_models.py    # SC (Poisson) + pit stop (normal) models
│   ├── simulator.py        # Monte Carlo engine + strategy generator
│   └── optimizer.py        # Risk-adjusted ranking + recommendations
└── requirements.txt
```

---

## Running locally

```bash
git clone https://github.com/aryungupta/f1-strategy-sim
cd f1-strategy-sim
pip install -r requirements.txt
streamlit run app.py
```

FastF1 will download and cache race data on first run (~30s per session).
Subsequent runs use the local cache instantly.

---

## Deploying to Streamlit Community Cloud (free)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io) → New app
3. Select your repo, branch `main`, file `app.py`
4. Deploy — you get a public URL in ~2 minutes

---

## Data sources

- **FastF1** — lap times, tire compounds, pit times, race control messages (2018–present)
- **Jolpica / Ergast API** — session metadata
- Synthetic data generator included as fallback when API is unavailable

---

## Tech stack

`Python` · `FastF1` · `NumPy` · `SciPy` · `Pandas` · `Plotly` · `Streamlit`

---

*Built by [Aryun Gupta](https://aryun.dev) · [LinkedIn](https://linkedin.com/in/aryun-gupta)*
