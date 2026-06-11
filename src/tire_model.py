"""
tire_model.py
-------------
Fits a per-compound tire degradation curve from real (or synthetic) lap data.
Produces:
  - Predicted lap time given (compound, tire_age)
  - Stochastic samples for Monte Carlo (adds fitted residual noise)
  - Cliff detection: warns when a tire is near its performance cliff

Model choice: quadratic polynomial
  lap_time = a + b*age + c*age²

Why quadratic?  Linear models underfit late-stint degradation.
Tree models overfit sparse individual stints.  Quadratic hits the sweet spot
and matches what published F1 strategy papers use.

We also store residual std so the simulator can draw lap-to-lap noise
from the correct distribution rather than a hardcoded constant.
"""

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import t as t_dist
from dataclasses import dataclass, field

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
#  Compound config                                                             #
# --------------------------------------------------------------------------- #

# Expected maximum tire life (laps) — used to warn on cliff
COMPOUND_MAX_LIFE = {
    "SOFT":   25,
    "MEDIUM": 40,
    "HARD":   55,
    "INTER":  30,
    "WET":    40,
}

# Fallback degradation params if not enough data to fit
# (a, b, c) where a=baseline offset, b=linear deg, c=quadratic deg
FALLBACK_PARAMS = {
    "SOFT":   (0.0, 0.065, 0.0018),
    "MEDIUM": (0.0, 0.038, 0.0008),
    "HARD":   (0.0, 0.018, 0.0003),
    "INTER":  (0.0, 0.045, 0.0012),
    "WET":    (0.0, 0.030, 0.0008),
}

FALLBACK_SIGMA = {
    "SOFT": 0.28, "MEDIUM": 0.22, "HARD": 0.18,
    "INTER": 0.35, "WET": 0.40,
}


# --------------------------------------------------------------------------- #
#  Data class for fit results                                                  #
# --------------------------------------------------------------------------- #

@dataclass
class CompoundFit:
    compound:    str
    a:           float          # intercept (relative to baseline)
    b:           float          # linear coefficient (s/lap)
    c:           float          # quadratic coefficient (s/lap²)
    sigma:       float          # residual std dev (s)
    baseline:    float          # median clean lap time at tire_age=0
    n_laps:      int            # number of laps used to fit
    fitted:      bool = True    # False = fallback params used
    cov:         np.ndarray = field(default_factory=lambda: np.eye(3))

    def predict(self, tire_age: float) -> float:
        """Mean predicted lap time (seconds, relative offset from baseline)."""
        return self.a + self.b * tire_age + self.c * tire_age ** 2

    def sample(self, tire_age: float, rng: np.random.Generator | None = None) -> float:
        """
        Draw a stochastic lap time from the fitted distribution.
        Used in Monte Carlo simulation.
        """
        if rng is None:
            rng = np.random.default_rng()
        mean = self.baseline + self.predict(tire_age)
        noise = rng.normal(0, self.sigma)
        return mean + noise

    def delta_to(self, other: "CompoundFit", tire_age_self: float,
                 tire_age_other: float) -> float:
        """
        Expected lap-time difference: self vs other at given tire ages.
        Positive = self is slower.
        """
        return (self.baseline + self.predict(tire_age_self)) - \
               (other.baseline + other.predict(tire_age_other))

    def cliff_lap(self, threshold_s: float = 1.5) -> int | None:
        """
        Estimate the lap at which degradation accelerates past threshold_s
        seconds above the lap-5 baseline.  Returns None if never reached
        within max tire life.
        """
        base = self.predict(5)
        max_life = COMPOUND_MAX_LIFE.get(self.compound, 40)
        for lap in range(5, max_life + 1):
            if self.predict(lap) - base >= threshold_s:
                return lap
        return None


# --------------------------------------------------------------------------- #
#  Main model class                                                            #
# --------------------------------------------------------------------------- #

class TireDegradationModel:
    """
    Fits quadratic tire degradation curves per compound.

    Usage:
        model = TireDegradationModel()
        model.fit(lap_data_df)
        lap_time = model.sample("SOFT", tire_age=12, rng=rng)
        delta    = model.compounds["SOFT"].delta_to(model.compounds["HARD"], 12, 0)
    """

    def __init__(self):
        self.compounds: dict[str, CompoundFit] = {}
        self._fitted = False

    # ------------------------------------------------------------------ #

    def fit(self, lap_data: pd.DataFrame, min_laps: int = 10) -> None:
        """
        Fit degradation curves from a lap data DataFrame.

        Expects columns: LapTimeSec, Compound, TyreLife
        Filters:  tire_age >= 1  (outlap is always fast/slow, not representative)
                  tire_age <= max compound life
        """
        for compound in lap_data["Compound"].unique():
            mask = (
                (lap_data["Compound"] == compound) &
                (lap_data["TyreLife"] >= 1) &
                (lap_data["TyreLife"] <= COMPOUND_MAX_LIFE.get(compound, 55))
            )
            sub = lap_data[mask].copy()

            if len(sub) < min_laps:
                self.compounds[compound] = self._fallback(compound, lap_data)
                continue

            x = sub["TyreLife"].values.astype(float)
            y = sub["LapTimeSec"].values.astype(float)

            # Baseline: median time at very fresh tire (age 1-3)
            fresh = sub[sub["TyreLife"] <= 3]["LapTimeSec"]
            baseline = float(fresh.median()) if len(fresh) >= 2 else float(y.min())

            # Fit relative to baseline so curve_fit starts near zero
            y_rel = y - baseline

            try:
                def _quad(age, a, b, c):
                    return a + b * age + c * age ** 2

                p0 = [0.0, FALLBACK_PARAMS.get(compound, (0,0.04,0.001))[1],
                           FALLBACK_PARAMS.get(compound, (0,0,0.001))[2]]

                popt, pcov = curve_fit(
                    _quad, x, y_rel,
                    p0=p0,
                    bounds=([-2, -0.05, -0.001], [5, 0.5, 0.05]),
                    maxfev=5000,
                )
                a, b, c = popt

                # Residual std
                y_pred = _quad(x, a, b, c)
                residuals = y_rel - y_pred
                sigma = float(np.std(residuals))
                sigma = max(sigma, 0.12)   # floor: never too confident

                self.compounds[compound] = CompoundFit(
                    compound=compound, a=a, b=b, c=c,
                    sigma=sigma, baseline=baseline,
                    n_laps=len(sub), fitted=True, cov=pcov,
                )

            except Exception as e:
                print(f"  [tire_model] Fit failed for {compound}: {e} — using fallback")
                self.compounds[compound] = self._fallback(compound, lap_data)

        self._fitted = True

    # ------------------------------------------------------------------ #

    def sample(self, compound: str, tire_age: float,
               rng: np.random.Generator | None = None) -> float:
        """Draw a stochastic lap time for Monte Carlo."""
        if compound not in self.compounds:
            # Unknown compound — use MEDIUM as safe default
            compound = "MEDIUM"
        return self.compounds[compound].sample(tire_age, rng)

    def predict(self, compound: str, tire_age: float) -> float:
        """Deterministic mean prediction."""
        if compound not in self.compounds:
            compound = "MEDIUM"
        fit = self.compounds[compound]
        return fit.baseline + fit.predict(tire_age)

    def degradation_curve(self, compound: str,
                           max_laps: int | None = None) -> pd.DataFrame:
        """
        Return a DataFrame of (tire_age, predicted_lap_time, lower_95, upper_95)
        for plotting the fitted curve with uncertainty band.
        """
        if compound not in self.compounds:
            return pd.DataFrame()
        fit = self.compounds[compound]
        max_laps = max_laps or COMPOUND_MAX_LIFE.get(compound, 40)

        ages = np.arange(0, max_laps + 1, dtype=float)
        means = fit.baseline + fit.a + fit.b * ages + fit.c * ages ** 2

        # 95% prediction interval
        z = 1.96
        lower = means - z * fit.sigma
        upper = means + z * fit.sigma

        return pd.DataFrame({
            "TyreAge":   ages,
            "LapTime":   means,
            "Lower95":   lower,
            "Upper95":   upper,
            "Compound":  compound,
        })

    def summary(self) -> pd.DataFrame:
        """Compact summary of all fitted compounds."""
        rows = []
        for c, fit in self.compounds.items():
            rows.append({
                "Compound":   c,
                "Baseline(s)": round(fit.baseline, 3),
                "Linear(s/lap)":  round(fit.b, 4),
                "Quadratic":  round(fit.c, 6),
                "Sigma(s)":   round(fit.sigma, 3),
                "N_laps":     fit.n_laps,
                "Fitted":     fit.fitted,
                "Cliff_lap":  fit.cliff_lap(),
            })
        return pd.DataFrame(rows).set_index("Compound")

    # ------------------------------------------------------------------ #
    #  Internals                                                           #
    # ------------------------------------------------------------------ #

    def _fallback(self, compound: str, lap_data: pd.DataFrame) -> CompoundFit:
        """Use hardcoded fallback params when data is insufficient."""
        a, b, c = FALLBACK_PARAMS.get(compound, (0.0, 0.04, 0.001))
        sigma = FALLBACK_SIGMA.get(compound, 0.25)

        # Estimate baseline from whatever data we have
        sub = lap_data[lap_data["Compound"] == compound]["LapTimeSec"]
        baseline = float(sub.median()) if len(sub) >= 3 else 88.0

        return CompoundFit(
            compound=compound, a=a, b=b, c=c,
            sigma=sigma, baseline=baseline,
            n_laps=len(sub), fitted=False,
        )


# --------------------------------------------------------------------------- #
#  Smoke test                                                                  #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from src.data_loader import generate_synthetic_data

    print("Generating synthetic data...")
    df, meta = generate_synthetic_data(circuit="Bahrain", n_laps=57, seed=42)

    print("Fitting tire model...")
    model = TireDegradationModel()
    model.fit(df)

    print("\nFit summary:")
    print(model.summary().to_string())

    rng = np.random.default_rng(0)
    for compound in ["SOFT", "MEDIUM", "HARD"]:
        t5  = model.predict(compound, 5)
        t20 = model.predict(compound, 20)
        print(f"\n  {compound}:  age=5 → {t5:.2f}s  |  age=20 → {t20:.2f}s  "
              f"|  Δ = {t20-t5:.2f}s  |  cliff={model.compounds[compound].cliff_lap()}")

    print("\n✓ tire_model OK")
