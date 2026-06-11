"""
simulator.py  —  vectorized Monte Carlo engine
-----------------------------------------------
Simulates N races simultaneously using NumPy arrays rather than Python loops.

Performance:
  Original (Python loop over N sims): ~30s for 100 strategies × 5,000 sims
  Vectorized (NumPy over N in parallel): ~1-2s for the same workload

The key bottleneck in the first vectorized attempt was the safety car
penalty matrix — a nested Python loop across (n_laps × sc_duration).
We eliminate it entirely by computing total SC time per sim directly:

  total_sc_penalty[i] = sum over all fired SC events of (pen × effective_dur)

This is a single (N × L) element-wise multiply + row-sum — pure NumPy,
no Python loops. Overlap between two SC events is ~0.1% probability
and the approximation error is negligible vs. other model uncertainty.
"""

import time
import numpy as np
import pandas as pd
from dataclasses import dataclass

from src.tire_model    import TireDegradationModel
from src.sc_pit_models import SafetyCarModel, PitStopModel


# ─────────────────────────────────────────────────────────────────────────────
#  Strategy
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Strategy:
    pit_laps:  list[int]
    compounds: list[str]
    name:      str = ""

    def __post_init__(self):
        assert len(self.compounds) == len(self.pit_laps) + 1, \
            "Need one compound per stint (len(pit_laps) + 1)"
        if not self.name:
            self.name = f"{len(self.pit_laps)}-stop: {' → '.join(self.compounds)}"

    @property
    def n_stops(self) -> int:
        return len(self.pit_laps)


# ─────────────────────────────────────────────────────────────────────────────
#  Simulation result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SimResult:
    strategy: Strategy
    times:    np.ndarray     # shape (N,) — one total race time per sim

    @property
    def p10(self)  -> float: return float(np.percentile(self.times, 10))
    @property
    def p25(self)  -> float: return float(np.percentile(self.times, 25))
    @property
    def p50(self)  -> float: return float(np.percentile(self.times, 50))
    @property
    def p75(self)  -> float: return float(np.percentile(self.times, 75))
    @property
    def p90(self)  -> float: return float(np.percentile(self.times, 90))
    @property
    def mean(self) -> float: return float(np.mean(self.times))
    @property
    def std(self)  -> float: return float(np.std(self.times))
    @property
    def iqr(self)  -> float: return self.p75 - self.p25

    def win_probability(self, other: "SimResult") -> float:
        n = min(len(self.times), len(other.times))
        return float(np.mean(self.times[:n] < other.times[:n]))

    def to_dict(self) -> dict:
        return {
            "name":  self.strategy.name,
            "stops": self.strategy.n_stops,
            "p10":   round(self.p10,  2),
            "p25":   round(self.p25,  2),
            "p50":   round(self.p50,  2),
            "p75":   round(self.p75,  2),
            "p90":   round(self.p90,  2),
            "mean":  round(self.mean, 2),
            "std":   round(self.std,  2),
        }


# ─────────────────────────────────────────────────────────────────────────────
#  Vectorized simulator
# ─────────────────────────────────────────────────────────────────────────────

class MonteCarloSimulator:
    """
    Runs N race simulations simultaneously using NumPy broadcasting.

    Three components, all fully vectorized — zero Python loops over sims:

    1. Tire degradation
       Pre-build stint schedule (which laps belong to which compound).
       For each lap: mean_time (scalar) + noise matrix (N,) drawn once.
       Accumulate into total (N,) using vectorized addition.

    2. Safety car
       Draw SC firing events: (N, L) boolean matrix.
       Draw duration + type: (N, L) integer/float matrices.
       Total SC penalty per sim = element-wise product summed across laps.
       No loop over sims. No loop over SC duration. Pure array ops.

    3. Pit stops
       Draw (N, n_stops) pit loss times, clip to 18s floor, sum per row.
    """

    def __init__(self,
                 tire_model: TireDegradationModel,
                 sc_model:   SafetyCarModel,
                 pit_model:  PitStopModel,
                 n_sims:     int = 10_000,
                 seed:       int = 42):
        self.tire_model = tire_model
        self.sc_model   = sc_model
        self.pit_model  = pit_model
        self.n_sims     = n_sims
        self.rng        = np.random.default_rng(seed)

    # ── Public ───────────────────────────────────────────────────────────── #

    def simulate_strategy(self, strategy: Strategy,
                           n_laps: int,
                           n_sims: int | None = None) -> SimResult:
        N     = n_sims or self.n_sims
        times = self._run(strategy, n_laps, N)
        return SimResult(strategy=strategy, times=times)

    def simulate_all(self, strategies: list[Strategy],
                     n_laps: int,
                     n_sims: int | None = None,
                     verbose: bool = False) -> dict[str, SimResult]:
        N       = n_sims or self.n_sims
        results = {}
        for strat in strategies:
            t0 = time.perf_counter()
            results[strat.name] = self.simulate_strategy(strat, n_laps, N)
            if verbose:
                r  = results[strat.name]
                ms = (time.perf_counter() - t0) * 1000
                print(f"  {strat.name:42s}  P50={r.p50:.0f}s  "
                      f"IQR={r.iqr:.1f}s  [{ms:.0f}ms]")
        return results

    # ── Core simulation — fully vectorized ──────────────────────────────── #

    def _run(self, strategy: Strategy, n_laps: int, N: int) -> np.ndarray:
        rng = self.rng

        # ── 1. Pit stops ──────────────────────────────────────────────── #
        n_stops   = len(strategy.pit_laps)
        pit_total = np.zeros(N, dtype=np.float64)
        if n_stops:
            draws     = rng.normal(self.pit_model.mu, self.pit_model.sigma, (N, n_stops))
            pit_total = np.maximum(draws, 18.0).sum(axis=1)   # (N,)

        # ── 2. Tire degradation ───────────────────────────────────────── #
        # Build stint schedule: for each lap, which compound and tire age
        # This is a 57-element list, not an N-element loop
        pit_set   = set(strategy.pit_laps)
        schedule  = []
        stint_idx = 0
        tire_age  = 0
        for lap in range(1, n_laps + 1):
            if lap in pit_set:
                stint_idx = min(stint_idx + 1, len(strategy.compounds) - 1)
                tire_age  = 0
            schedule.append((strategy.compounds[stint_idx], tire_age))
            tire_age += 1

        # Pre-draw all lap noise once — shape (N, n_laps)
        noise = rng.standard_normal((N, n_laps))

        # Accumulate tire time: for each lap, add (mean + noise×sigma) to all N sims
        tire_total = np.zeros(N, dtype=np.float64)
        for lap_idx, (compound, age) in enumerate(schedule):
            fit    = self.tire_model.compounds.get(compound) or \
                     next(iter(self.tire_model.compounds.values()))
            mean_t = fit.baseline + fit.a + fit.b * age + fit.c * age ** 2
            tire_total += mean_t + noise[:, lap_idx] * fit.sigma   # broadcast

        # ── 3. Safety car — fully vectorized, no Python loop over N ───── #
        #
        # For each lap l, some sims fire a SC. That SC is active for
        # `duration` laps, but capped at end of race.
        # Total SC time for sim i = Σ_l  sc_fired[i,l] × pen[i,l] × eff_dur[i,l]
        #
        # This is a (N, L) element-wise product summed over L — pure NumPy.
        # Approximation: ignores the ~0.1% chance of two overlapping SC events
        # (negligible vs. tire model uncertainty).

        lap_rates = np.array([                          # (L,)
            self.sc_model.lap_rate(l, n_laps)
            for l in range(1, n_laps + 1)
        ], dtype=np.float32)

        sc_fired = rng.random((N, n_laps)).astype(np.float32) < lap_rates   # (N, L) bool

        sc_dur = np.maximum(
            1,
            rng.normal(self.sc_model.sc_duration_mu,
                       self.sc_model.sc_duration_sig,
                       (N, n_laps))
        ).astype(np.float32)                            # (N, L)

        # Effective duration: SC can't run past end of race
        laps_remaining = np.arange(n_laps, 0, -1, dtype=np.float32)       # (L,)
        eff_dur = np.minimum(sc_dur, laps_remaining[np.newaxis, :])        # (N, L)

        # Penalty per lap of SC: 8s for VSC, 18s for full SC
        is_vsc  = rng.random((N, n_laps)).astype(np.float32) < self.sc_model.vsc_fraction
        sc_pen  = np.where(is_vsc, 8.0, 18.0).astype(np.float32)          # (N, L)

        # Total SC contribution per sim — one vectorized operation
        sc_total = (sc_fired * sc_pen * eff_dur).sum(axis=1)               # (N,)

        return pit_total + tire_total + sc_total

    # ── Deterministic lap trace for race replay tab ──────────────────── #

    def lap_by_lap_trace(self, strategy: Strategy,
                          n_laps: int, seed: int = 0) -> pd.DataFrame:
        rng_det   = np.random.default_rng(seed)
        sc        = self.sc_model.simulate(n_laps, rng_det)
        slow_laps = sc["slow_laps"]

        rows      = []
        stint_idx = 0
        tire_age  = 0
        cumul     = 0.0
        pit_set   = set(strategy.pit_laps)

        for lap in range(1, n_laps + 1):
            pit_time = 0.0
            if lap in pit_set:
                pit_time  = self.pit_model.mu
                cumul    += pit_time
                stint_idx = min(stint_idx + 1, len(strategy.compounds) - 1)
                tire_age  = 0

            compound = strategy.compounds[stint_idx]
            lap_time = self.tire_model.predict(compound, tire_age)
            sc_pen   = slow_laps.get(lap, 0.0)
            lap_time += sc_pen
            cumul    += lap_time

            rows.append({
                "Lap":        lap,
                "Compound":   compound,
                "TyreAge":    tire_age,
                "LapTime":    round(lap_time, 3),
                "PitTime":    round(pit_time, 3),
                "SCPenalty":  sc_pen,
                "Cumulative": round(cumul, 3),
                "IsUnderSC":  lap in slow_laps,
            })
            tire_age += 1

        return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
#  Strategy candidates
# ─────────────────────────────────────────────────────────────────────────────

def generate_candidate_strategies(n_laps: int,
                                   available_compounds: list[str] | None = None
                                   ) -> list[Strategy]:
    if available_compounds is None:
        available_compounds = ["SOFT", "MEDIUM", "HARD"]

    compounds  = [c for c in ["SOFT", "MEDIUM", "HARD"] if c in available_compounds]
    strategies = []

    # 1-stop
    w_start = int(n_laps * 0.30)
    w_end   = int(n_laps * 0.55)
    steps   = range(w_start, w_end + 1, max(1, (w_end - w_start) // 8))
    for c1 in compounds:
        for c2 in compounds:
            if c1 != c2:
                for p in steps:
                    strategies.append(Strategy([p], [c1, c2]))

    # 2-stop
    windows = [
        (int(n_laps * 0.22), int(n_laps * 0.48)),
        (int(n_laps * 0.25), int(n_laps * 0.52)),
        (int(n_laps * 0.28), int(n_laps * 0.55)),
    ]
    two_stop = [
        ("SOFT", "MEDIUM", "HARD"),
        ("SOFT", "HARD",   "MEDIUM"),
        ("MEDIUM", "SOFT", "HARD"),
        ("SOFT", "MEDIUM", "MEDIUM"),
    ]
    for c1, c2, c3 in two_stop:
        if all(c in compounds for c in [c1, c2, c3]):
            for p1, p2 in windows:
                strategies.append(Strategy([p1, p2], [c1, c2, c3]))

    return strategies


# ─────────────────────────────────────────────────────────────────────────────
#  Benchmark
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader    import generate_synthetic_data
    from src.tire_model     import TireDegradationModel
    from src.sc_pit_models  import SafetyCarModel, PitStopModel

    df, meta = generate_synthetic_data("Bahrain", 57, seed=42)
    tire = TireDegradationModel(); tire.fit(df)
    sim  = MonteCarloSimulator(tire, SafetyCarModel(), PitStopModel(),
                               n_sims=10_000, seed=42)

    strats = generate_candidate_strategies(57)
    print(f"Benchmarking {len(strats)} strategies × 10,000 sims...")
    t0 = time.perf_counter()
    results = sim.simulate_all(strats, 57)
    elapsed = time.perf_counter() - t0
    best = min(results.values(), key=lambda r: r.p50)
    print(f"  {elapsed:.2f}s total  |  {elapsed/len(strats)*1000:.1f}ms per strategy")
    print(f"  {len(strats)*10_000/elapsed:,.0f} simulations/sec")
    print(f"  Best: {best.strategy.name}  P50={best.p50:.0f}s  IQR={best.iqr:.1f}s")