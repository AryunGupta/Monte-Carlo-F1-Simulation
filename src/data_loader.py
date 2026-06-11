"""
data_loader.py
--------------
Pulls real F1 session data via FastF1 / Jolpica API.
Falls back to synthetic data that mirrors real structure when the API
is unreachable (demo mode, CI, or first cold load before cache warms).

Key outputs used by the rest of the pipeline:
  - lap_data   : DataFrame [Driver, LapNumber, LapTime(s), Compound, TyreLife, IsAccurate]
  - race_meta  : dict  {n_laps, circuit, year, round, sc_laps, pit_loss_estimate}
"""

import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------- #
#  FastF1 helpers                                                              #
# --------------------------------------------------------------------------- #

def _enable_cache(cache_dir: str = "./cache") -> None:
    try:
        import fastf1
        fastf1.Cache.enable_cache(cache_dir)
    except Exception:
        pass


def load_session(year: int, race: str | int, session_type: str = "R",
                 cache_dir: str = "./cache"):
    """
    Load a FastF1 session object.
    Returns (session, True) on success, (None, False) on failure.
    """
    try:
        import fastf1
        _enable_cache(cache_dir)
        session = fastf1.get_session(year, race, session_type)
        session.load(telemetry=False, weather=False, messages=True)
        return session, True
    except Exception as e:
        print(f"[data_loader] FastF1 unavailable: {e}  →  using synthetic data")
        return None, False


def extract_lap_data(session) -> pd.DataFrame:
    """
    Pull clean lap times + tire info from a loaded FastF1 session.
    Drops in-laps, out-laps, and laps flagged inaccurate.
    Converts LapTime to float seconds.
    """
    laps = session.laps.copy()

    # Keep only accurate laps (FastF1 flag)
    laps = laps[laps["IsAccurate"] == True].copy()

    # Drop laps without compound info
    laps = laps.dropna(subset=["Compound", "TyreLife", "LapTime"])

    # Convert timedelta → seconds
    laps["LapTimeSec"] = laps["LapTime"].dt.total_seconds()

    # Sanity bounds: drop obvious outliers (SC laps, red flags)
    q1 = laps["LapTimeSec"].quantile(0.05)
    q3 = laps["LapTimeSec"].quantile(0.95)
    iqr = q3 - q1
    laps = laps[(laps["LapTimeSec"] >= q1 - 1.5 * iqr) &
                (laps["LapTimeSec"] <= q3 + 1.5 * iqr)]

    cols = ["Driver", "LapNumber", "LapTimeSec", "Compound",
            "TyreLife", "Stint", "PitInTime", "PitOutTime"]
    cols = [c for c in cols if c in laps.columns]
    return laps[cols].reset_index(drop=True)


def extract_race_meta(session) -> dict:
    """Pull circuit name, total laps, safety car laps from session."""
    n_laps = int(session.laps["LapNumber"].max())
    circuit = session.event["EventName"]
    year = session.event["EventDate"].year

    # Safety car laps from race control messages
    sc_laps = []
    try:
        msgs = session.race_control_messages
        sc_msgs = msgs[msgs["Message"].str.contains("SAFETY CAR", na=False)]
        sc_laps = sc_msgs["Lap"].dropna().astype(int).tolist()
    except Exception:
        pass

    return {
        "n_laps": n_laps,
        "circuit": circuit,
        "year": year,
        "sc_laps": sc_laps,
        "pit_loss_estimate": 22.0,   # seconds — refined by pit_model later
    }


# --------------------------------------------------------------------------- #
#  Synthetic data generator (demo / fallback)                                 #
# --------------------------------------------------------------------------- #

# Realistic baseline lap times per circuit tier (seconds)
CIRCUIT_BASELINES = {
    "Bahrain":         91.0,
    "Saudi Arabia":    89.5,
    "Australia":       80.5,
    "Japan":           91.5,
    "China":           94.0,
    "Miami":           89.0,
    "Emilia Romagna":  78.5,
    "Monaco":          74.5,
    "Canada":          74.0,
    "Spain":           79.5,
    "Austria":         66.5,
    "Britain":         88.0,
    "Hungary":         79.0,
    "Belgium":         105.0,
    "Netherlands":     73.5,
    "Italy":           82.0,
    "Azerbaijan":      103.0,
    "Singapore":       100.0,
    "United States":   96.0,
    "Mexico":          79.0,
    "Brazil":          71.0,
    "Las Vegas":       96.0,
    "Qatar":           83.5,
    "Abu Dhabi":       85.5,
}

# Degradation coefficients (seconds lost per lap of tire age)
# Format: (linear_coef, quadratic_coef, noise_sigma)
DEG_PARAMS = {
    "SOFT":   (0.065, 0.0018, 0.28),
    "MEDIUM": (0.038, 0.0008, 0.22),
    "HARD":   (0.018, 0.0003, 0.18),
    "INTER":  (0.045, 0.0012, 0.35),
    "WET":    (0.030, 0.0008, 0.40),
}


def generate_synthetic_data(circuit: str = "Bahrain",
                             n_laps: int = 57,
                             n_drivers: int = 10,
                             year: int = 2024,
                             seed: int = 42) -> tuple[pd.DataFrame, dict]:
    """
    Generate synthetic lap data that mirrors real FastF1 structure.
    Used when API is unavailable.  Distributions are calibrated against
    real 2023-24 season data so the tire model fits produce sensible curves.
    """
    rng = np.random.default_rng(seed)
    baseline = CIRCUIT_BASELINES.get(circuit, 88.0)

    rows = []
    drivers = [f"D{i:02d}" for i in range(1, n_drivers + 1)]

    for driver in drivers:
        # Each driver has a small personal delta (±0.4s)
        driver_delta = rng.normal(0, 0.4)

        # Build a 1-2 stop strategy for this driver
        strategy = _random_strategy(n_laps, rng)
        tire_age = 0
        stint_idx = 0

        for lap in range(1, n_laps + 1):
            compound = strategy["stints"][stint_idx]["compound"]
            deg_lin, deg_quad, sigma = DEG_PARAMS[compound]

            lap_time = (baseline
                        + driver_delta
                        + deg_lin * tire_age
                        + deg_quad * tire_age ** 2
                        + rng.normal(0, sigma))

            is_pit_lap = lap in strategy["pit_laps"]

            rows.append({
                "Driver":      driver,
                "LapNumber":   lap,
                "LapTimeSec":  round(lap_time, 3),
                "Compound":    compound,
                "TyreLife":    tire_age,
                "Stint":       stint_idx + 1,
                "IsPitLap":    is_pit_lap,
                "IsAccurate":  True,
            })

            tire_age += 1
            if is_pit_lap and stint_idx < len(strategy["stints"]) - 1:
                stint_idx += 1
                tire_age = 0

    lap_data = pd.DataFrame(rows)

    meta = {
        "n_laps":            n_laps,
        "circuit":           circuit,
        "year":              year,
        "sc_laps":           _random_sc_laps(n_laps, rng),
        "pit_loss_estimate": rng.normal(22.0, 0.5),
        "synthetic":         True,
    }

    return lap_data, meta


def _random_strategy(n_laps: int, rng: np.random.Generator) -> dict:
    """Generate a plausible 1- or 2-stop strategy."""
    compounds = ["SOFT", "MEDIUM", "HARD"]
    n_stops = rng.choice([1, 2], p=[0.45, 0.55])

    if n_stops == 1:
        pit1 = int(rng.integers(n_laps // 3, 2 * n_laps // 3))
        c1 = rng.choice(["SOFT", "MEDIUM"])
        c2 = rng.choice(["MEDIUM", "HARD"])
        return {
            "pit_laps": [pit1],
            "stints":   [{"compound": c1}, {"compound": c2}],
        }
    else:
        pit1 = int(rng.integers(n_laps // 4, n_laps // 3))
        pit2 = int(rng.integers(n_laps // 2, 2 * n_laps // 3))
        c1 = "SOFT"
        c2 = rng.choice(["MEDIUM", "HARD"])
        c3 = "HARD" if c2 == "MEDIUM" else "MEDIUM"
        return {
            "pit_laps": [pit1, pit2],
            "stints":   [{"compound": c1}, {"compound": c2}, {"compound": c3}],
        }


def _random_sc_laps(n_laps: int, rng: np.random.Generator) -> list[int]:
    """Sample safety car deployment laps (Poisson-ish, ~1 SC per race)."""
    sc_laps = []
    for lap in range(1, n_laps + 1):
        rate = 0.06 if lap <= 3 else 0.025   # higher on opening laps
        if rng.random() < rate:
            sc_laps.append(lap)
    return sc_laps


# --------------------------------------------------------------------------- #
#  Unified entry point                                                         #
# --------------------------------------------------------------------------- #

def get_race_data(year: int, race: str | int,
                  cache_dir: str = "./cache") -> tuple[pd.DataFrame, dict]:
    """
    Primary entry point.  Tries FastF1 first; falls back to synthetic data.
    Returns (lap_data_df, race_meta_dict).
    """
    session, ok = load_session(year, race, cache_dir=cache_dir)
    if ok:
        lap_data = extract_lap_data(session)
        meta     = extract_race_meta(session)
        meta["synthetic"] = False
        return lap_data, meta

    # Fallback
    circuit = race if isinstance(race, str) else f"Round {race}"
    return generate_synthetic_data(circuit=circuit, year=year)


# --------------------------------------------------------------------------- #
#  Quick smoke test                                                            #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    print("Testing synthetic data generator...")
    df, meta = generate_synthetic_data(circuit="Bahrain", n_laps=57)
    print(f"  Laps: {len(df)}, Drivers: {df['Driver'].nunique()}")
    print(f"  Compounds: {df['Compound'].unique()}")
    print(f"  Meta: {meta}")
    print(f"  Sample:\n{df.head(3).to_string()}")
    print("\n✓ data_loader OK")
