"""
optimizer.py
------------
Takes a dict of SimResult objects and ranks strategies.

Ranking is NOT purely by P50 (fastest median) — that's naive.
Real F1 strategy uses a risk-adjusted score that balances:
  - P50 (expected outcome)
  - IQR (strategy variance / robustness)
  - P90 (tail risk — how bad can it get?)

We also identify the "underdog" strategy: the one with the highest
P10 (best possible outcome), which makes sense when you're trying
to beat a faster car.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass

from src.simulator import SimResult, Strategy


# --------------------------------------------------------------------------- #
#  Scoring                                                                     #
# --------------------------------------------------------------------------- #

def risk_adjusted_score(result: SimResult,
                         risk_aversion: float = 0.5) -> float:
    """
    Combined score for ranking strategies.

    score = -(P50 + risk_aversion * IQR)

    Lower time is better, so we negate for maximization.
    risk_aversion=0: pure median (aggressive, ignores variance)
    risk_aversion=1: fully risk-averse (penalizes spread heavily)
    risk_aversion=0.5: balanced (what most F1 teams target)

    The IQR penalty captures that a strategy with P50=5300s but
    IQR=150s is much riskier than P50=5310s + IQR=60s —
    the second is likely better for a frontrunner protecting a gap.
    """
    return -(result.p50 + risk_aversion * result.iqr)


# --------------------------------------------------------------------------- #
#  Main optimizer                                                              #
# --------------------------------------------------------------------------- #

@dataclass
class RankedStrategy:
    rank:           int
    result:         SimResult
    score:          float
    vs_best_p50:    float   # seconds behind best P50 strategy
    win_prob_vs_best: float  # probability of beating the #1 strategy
    label:          str     # e.g. "Optimal", "Conservative", "Aggressive"


class StrategyOptimizer:
    """
    Ranks simulated strategies and identifies the recommended option
    for different race situations.
    """

    def __init__(self, risk_aversion: float = 0.5):
        self.risk_aversion = risk_aversion

    def rank(self, results: dict[str, SimResult]) -> list[RankedStrategy]:
        """
        Rank all strategies by risk-adjusted score.
        Returns sorted list, best first.
        """
        scored = [
            (name, res, risk_adjusted_score(res, self.risk_aversion))
            for name, res in results.items()
        ]
        scored.sort(key=lambda x: -x[2])   # higher score = better

        best_p50 = scored[0][1].p50

        ranked = []
        for i, (name, res, score) in enumerate(scored):
            win_prob = res.win_probability(scored[0][1]) if i > 0 else 1.0
            ranked.append(RankedStrategy(
                rank=i + 1,
                result=res,
                score=score,
                vs_best_p50=round(res.p50 - best_p50, 2),
                win_prob_vs_best=round(win_prob, 3),
                label=self._label(i, res, scored[0][1]),
            ))

        return ranked

    def summary_table(self, ranked: list[RankedStrategy]) -> pd.DataFrame:
        """Leaderboard DataFrame suitable for display."""
        rows = []
        for r in ranked:
            rows.append({
                "Rank":       r.rank,
                "Strategy":   r.result.strategy.name,
                "Stops":      r.result.strategy.n_stops,
                "P10 (best)": _fmt(r.result.p10),
                "P50 (med)":  _fmt(r.result.p50),
                "P90 (worst)":_fmt(r.result.p90),
                "IQR":        f"{r.result.iqr:.1f}s",
                "vs Best":    f"+{r.vs_best_p50:.1f}s" if r.vs_best_p50 > 0 else "—",
                "Win%":       f"{r.win_prob_vs_best:.0%}" if r.rank > 1 else "—",
                "Label":      r.label,
            })
        return pd.DataFrame(rows)

    def recommend(self, ranked: list[RankedStrategy],
                  situation: str = "frontrunner") -> RankedStrategy:
        """
        Pick the recommended strategy for different race situations.

        situation options:
          "frontrunner" — protect position, minimize IQR (default)
          "attacking"   — maximize win probability, accept more variance
          "underdog"    — maximize best-case (P10), gamble for the win
        """
        if situation == "frontrunner":
            # Among top-3 by risk-adjusted score, pick lowest IQR
            candidates = ranked[:min(3, len(ranked))]
            return min(candidates, key=lambda r: r.result.iqr)

        elif situation == "attacking":
            # Highest win probability vs current leader
            return max(ranked, key=lambda r: r.win_prob_vs_best)

        elif situation == "underdog":
            # Best P10 (highest upside)
            return max(ranked, key=lambda r: -r.result.p10)

        return ranked[0]

    # ------------------------------------------------------------------ #

    def _label(self, i: int, res: SimResult,
               best: SimResult) -> str:
        """Assign a human-readable label to each ranked strategy."""
        if i == 0:
            return "✅ Optimal"
        if res.iqr < best.iqr * 0.85:
            return "🛡️ Conservative"
        if res.p10 < best.p10:   # better best-case
            return "⚡ Aggressive"
        if res.strategy.n_stops < best.strategy.n_stops:
            return "🔁 Undercut risk"
        if res.p50 - best.p50 <= 5:
            return "🔄 Alternative"
        return "❌ Suboptimal"

    # Expose risk aversion setter for Streamlit slider
    def set_risk_aversion(self, v: float):
        self.risk_aversion = float(np.clip(v, 0.0, 1.0))


def _fmt(seconds: float) -> str:
    """Convert seconds to mm:ss.ms for display."""
    m = int(seconds // 60)
    s = seconds % 60
    return f"{m}:{s:06.3f}"


# --------------------------------------------------------------------------- #
#  Smoke test                                                                  #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader    import generate_synthetic_data
    from src.tire_model     import TireDegradationModel
    from src.sc_pit_models  import SafetyCarModel, PitStopModel
    from src.simulator      import MonteCarloSimulator, Strategy, generate_candidate_strategies

    print("Building pipeline...")
    df, meta = generate_synthetic_data(circuit="Bahrain", n_laps=57, seed=42)
    tire = TireDegradationModel(); tire.fit(df)
    sc   = SafetyCarModel()
    pit  = PitStopModel()
    sim  = MonteCarloSimulator(tire, sc, pit, n_sims=3_000, seed=42)

    # Generate and evaluate candidates
    strats = generate_candidate_strategies(57)
    print(f"Evaluating {len(strats)} candidate strategies...")
    results = sim.simulate_all(strats, n_laps=57)

    optimizer = StrategyOptimizer(risk_aversion=0.5)
    ranked    = optimizer.rank(results)

    print("\nTop 8 strategies:")
    print(optimizer.summary_table(ranked).head(8).to_string(index=False))

    print("\nRecommendations:")
    for sit in ["frontrunner", "attacking", "underdog"]:
        rec = optimizer.recommend(ranked, situation=sit)
        print(f"  {sit:12s} → Rank {rec.rank}: {rec.result.strategy.name}")

    print("\n✓ optimizer OK")
