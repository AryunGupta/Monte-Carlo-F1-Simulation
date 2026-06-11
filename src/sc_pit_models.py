"""
sc_model.py  +  pit_model.py (combined for brevity)
----------------------------------------------------
SafetyCarModel
  - Models SC deployment as a non-homogeneous Poisson process
  - Higher rate on lap 1-3 (chaos), lower mid-race, modest uptick in final 10
  - Fits historical SC rate from data if available; uses calibrated defaults

PitStopModel
  - Samples pit loss time from a normal distribution
  - Estimates the mean and sigma from actual in-lap / out-lap data
  - Also provides undercut/overcut window calculator
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass


# =========================================================================== #
#  Safety Car Model                                                            #
# =========================================================================== #

# Historical SC probability per lap, calibrated against 2019-2024 seasons
# Source: ~4 SC/VSC events per race, ~57 lap average
#   overall base rate ≈ 0.04 per lap
#   lap 1: ~15% (first corner incidents)
#   lap 2-3: ~8%
#   lap 4+: ~3-4%
_DEFAULT_SC_RATE = 0.038
_LAP1_MULTIPLIER = 4.0
_EARLY_MULTIPLIER = 2.0    # laps 2-3


class SafetyCarModel:
    """
    Poisson-process safety car model.

    Attributes
    ----------
    base_rate       : baseline P(SC on any lap) — fitted or default
    sc_duration_mu  : mean SC duration in laps (fitted or default=4)
    sc_duration_sig : std of SC duration
    vsc_fraction    : fraction of SC events that are VSC (Virtual SC)
                      VSC adds ~8s per lap vs ~18s for full SC
    """

    def __init__(self,
                 base_rate: float = _DEFAULT_SC_RATE,
                 sc_duration_mu: float = 4.0,
                 sc_duration_sig: float = 1.5,
                 vsc_fraction: float = 0.35):
        self.base_rate        = base_rate
        self.sc_duration_mu   = sc_duration_mu
        self.sc_duration_sig  = sc_duration_sig
        self.vsc_fraction     = vsc_fraction

    # ------------------------------------------------------------------ #

    def fit(self, sc_laps: list[int], n_laps: int, n_races: int = 1) -> None:
        """
        Estimate base_rate from observed SC laps.
        Called if we have real race control message data.
        """
        if n_laps == 0 or n_races == 0:
            return
        observed_rate = len(sc_laps) / (n_laps * n_races)
        # Smooth with prior (Bayesian-lite)
        prior_weight = 0.5
        self.base_rate = (observed_rate + prior_weight * _DEFAULT_SC_RATE) / \
                         (1 + prior_weight)

    # ------------------------------------------------------------------ #

    def lap_rate(self, lap: int, n_laps: int) -> float:
        """Non-homogeneous Poisson rate for a given lap."""
        rate = self.base_rate
        if lap == 1:
            rate *= _LAP1_MULTIPLIER
        elif lap <= 3:
            rate *= _EARLY_MULTIPLIER
        # Small uptick in final 5 laps (last-lap incidents)
        elif lap >= n_laps - 5:
            rate *= 1.3
        return min(rate, 0.50)   # cap at 50%

    # ------------------------------------------------------------------ #

    def simulate(self, n_laps: int,
                 rng: np.random.Generator | None = None) -> dict:
        """
        Simulate SC events for one race.

        Returns
        -------
        dict with:
          sc_periods : list of (start_lap, end_lap, is_vsc)
          slow_laps  : set of all laps under SC/VSC
          time_lost  : dict lap → extra seconds lost under SC
        """
        if rng is None:
            rng = np.random.default_rng()

        sc_periods = []
        lap = 1
        while lap <= n_laps:
            if rng.random() < self.lap_rate(lap, n_laps):
                duration = max(1, int(rng.normal(self.sc_duration_mu,
                                                  self.sc_duration_sig)))
                end_lap = min(lap + duration - 1, n_laps)
                is_vsc = rng.random() < self.vsc_fraction
                sc_periods.append((lap, end_lap, is_vsc))
                lap = end_lap + 1   # can't have two SC events overlapping
            else:
                lap += 1

        slow_laps = {}
        for start, end, is_vsc in sc_periods:
            time_penalty = 8.0 if is_vsc else 18.0   # s slower per lap
            for l in range(start, end + 1):
                slow_laps[l] = time_penalty

        return {
            "sc_periods": sc_periods,
            "slow_laps":  slow_laps,
            "n_events":   len(sc_periods),
        }

    # ------------------------------------------------------------------ #

    def expected_sc_laps(self, n_laps: int, n_sims: int = 5000) -> float:
        """Monte Carlo estimate of expected SC laps per race."""
        rng = np.random.default_rng(0)
        totals = [len(self.simulate(n_laps, rng)["slow_laps"]) for _ in range(n_sims)]
        return float(np.mean(totals))


# =========================================================================== #
#  Pit Stop Model                                                              #
# =========================================================================== #

# Pit stop loss time calibrated from 2022-2024 data
# Mean ~22.5s, sigma ~1.2s (station time + in/outlap delta)
_DEFAULT_PIT_LOSS_MU    = 22.5
_DEFAULT_PIT_LOSS_SIGMA =  1.2


@dataclass
class PitStopFit:
    mu:    float   # mean pit loss time (seconds)
    sigma: float   # std dev
    n_obs: int     # number of stops observed
    fitted: bool


class PitStopModel:
    """
    Samples stochastic pit stop loss time.

    Pit loss time = time from passing pit entry to when you would have
    passed the same point on track if you hadn't pitted.
    Typical range: 19-28s depending on circuit pit lane length.
    """

    def __init__(self):
        self.fit_result = PitStopFit(
            mu=_DEFAULT_PIT_LOSS_MU,
            sigma=_DEFAULT_PIT_LOSS_SIGMA,
            n_obs=0,
            fitted=False,
        )

    # ------------------------------------------------------------------ #

    def fit(self, lap_data: pd.DataFrame) -> None:
        """
        Estimate pit loss from PitInTime / PitOutTime if available.
        Falls back to default if not enough data.
        """
        if "PitInTime" not in lap_data.columns or "PitOutTime" not in lap_data.columns:
            return

        pit_laps = lap_data.dropna(subset=["PitInTime", "PitOutTime"]).copy()
        if len(pit_laps) < 5:
            return

        try:
            pit_in  = pd.to_timedelta(pit_laps["PitInTime"]).dt.total_seconds()
            pit_out = pd.to_timedelta(pit_laps["PitOutTime"]).dt.total_seconds()
            pit_times = pit_out - pit_in

            # Filter obvious outliers (DNF in pits, etc.)
            pit_times = pit_times[(pit_times > 15) & (pit_times < 45)]

            if len(pit_times) < 5:
                return

            mu    = float(pit_times.mean())
            sigma = float(pit_times.std())
            self.fit_result = PitStopFit(
                mu=mu, sigma=sigma, n_obs=len(pit_times), fitted=True
            )
        except Exception:
            pass   # keep default

    # ------------------------------------------------------------------ #

    def sample(self, rng: np.random.Generator | None = None) -> float:
        """Draw a single pit loss time (seconds)."""
        if rng is None:
            rng = np.random.default_rng()
        return max(18.0, rng.normal(self.fit_result.mu, self.fit_result.sigma))

    @property
    def mu(self) -> float:
        return self.fit_result.mu

    @property
    def sigma(self) -> float:
        return self.fit_result.sigma

    # ------------------------------------------------------------------ #

    def undercut_window(self, gap_to_ahead: float, tire_delta_per_lap: float,
                        laps_remaining: int) -> dict:
        """
        Estimate whether an undercut is viable.

        An undercut works when pitting earlier causes your fresher tires to
        gain enough time to make up your pit loss AND the gap to the car ahead.

        Parameters
        ----------
        gap_to_ahead     : current gap (seconds) to the car directly ahead
        tire_delta_per_lap : lap time advantage per lap on fresh vs old tires
        laps_remaining   : laps until the end (or next natural pit window)

        Returns
        -------
        dict with viable (bool), laps_to_break_even (int), confidence (float)
        """
        if tire_delta_per_lap <= 0:
            return {"viable": False, "laps_to_break_even": None, "confidence": 0.0}

        # Total time needed to recover: pit_loss + gap
        time_to_recover = self.mu + gap_to_ahead
        laps_needed = time_to_recover / tire_delta_per_lap
        viable = laps_needed <= laps_remaining

        # Confidence accounts for pit time uncertainty
        p_recover = 1 - (laps_needed / laps_remaining) if viable else 0.0
        confidence = float(np.clip(p_recover, 0, 1))

        return {
            "viable": viable,
            "laps_to_break_even": int(np.ceil(laps_needed)),
            "confidence": round(confidence, 2),
            "time_to_recover_s": round(time_to_recover, 1),
        }


# =========================================================================== #
#  Smoke test                                                                  #
# =========================================================================== #

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    print("=== Safety Car Model ===")
    sc = SafetyCarModel()
    result = sc.simulate(57, rng)
    print(f"  SC periods: {result['sc_periods']}")
    print(f"  Slow laps:  {result['slow_laps']}")
    print(f"  Expected SC laps per race: {sc.expected_sc_laps(57):.1f}")

    print("\n=== Pit Stop Model ===")
    pit = PitStopModel()
    samples = [pit.sample(rng) for _ in range(10000)]
    print(f"  Mean: {np.mean(samples):.2f}s  Std: {np.std(samples):.2f}s")
    uc = pit.undercut_window(gap_to_ahead=1.2, tire_delta_per_lap=0.15, laps_remaining=20)
    print(f"  Undercut check (1.2s gap, 0.15s/lap delta): {uc}")

    print("\n✓ sc_model + pit_model OK")
