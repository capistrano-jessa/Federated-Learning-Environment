# ============================================================
# preprocess.py — Shared feature engineering for flight price
# Used by main_server (Clean_Dataset.csv) and company servers
# (economy.csv / business.csv)
# ============================================================
import pandas as pd
import numpy as np
import re

# ── Fixed encoding maps (must be identical across all servers) ──
AIRLINE_MAP = {
    "SpiceJet": 0, "AirAsia": 1, "Vistara": 2,
    "GO_FIRST": 3, "GO FIRST": 3, "GoFirst": 3,
    "Indigo": 4, "IndiGo": 4,
    "Air_India": 5, "Air India": 5,
}
CITY_MAP = {
    "Delhi": 0, "Mumbai": 1, "Bangalore": 2,
    "Kolkata": 3, "Hyderabad": 4, "Chennai": 5,
}
TIME_MAP = {
    "Early_Morning": 0, "Morning": 1, "Afternoon": 2,
    "Evening": 3, "Night": 4, "Late_Night": 5,
}
STOPS_MAP = {"zero": 0, "one": 1, "two_or_more": 2}
CLASS_MAP = {"Economy": 0, "Business": 1}

FEATURE_COLS = [
    "airline", "source_city", "departure_time",
    "stops", "arrival_time", "destination_city",
    "class", "duration",
]


def _hour_to_time_bucket(hour: float) -> int:
    """Convert 24h float hour → TIME_MAP int."""
    h = hour % 24
    if h < 4:   return 5  # Late_Night
    if h < 8:   return 0  # Early_Morning
    if h < 12:  return 1  # Morning
    if h < 16:  return 2  # Afternoon
    if h < 20:  return 3  # Evening
    return 4               # Night


def _parse_time(t: str) -> float:
    """'18:55' → 18.917"""
    try:
        parts = str(t).strip().split(":")
        return float(parts[0]) + float(parts[1]) / 60
    except Exception:
        return 12.0


def _parse_duration(d: str) -> float:
    """'02h 10m' → 2.167"""
    try:
        h = re.search(r"(\d+)h", str(d))
        m = re.search(r"(\d+)m", str(d))
        return float(h.group(1) if h else 0) + float(m.group(1) if m else 0) / 60
    except Exception:
        return 2.0


def _parse_stops(s: str) -> int:
    """'non-stop ' | '1-stop\n...' | '2+-stop' → 0,1,2"""
    s = str(s).strip().lower()
    if "non" in s:  return 0
    if "2+" in s or "2 " in s: return 2
    return 1


def _parse_price(p) -> float:
    """'5,953' | 5953 → 5953.0"""
    try:
        return float(str(p).replace(",", "").strip())
    except Exception:
        return float("nan")


# ─────────────────────────────────────────────────────────────
# Clean_Dataset.csv  (main server)
# ─────────────────────────────────────────────────────────────
def preprocess_clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Input columns:
        (index), airline, flight, source_city, departure_time,
        stops, arrival_time, destination_city, class, duration,
        days_left, price
    Output: FEATURE_COLS + ['price']  (all numeric)
    """
    out = pd.DataFrame()
    out["airline"]          = df["airline"].map(AIRLINE_MAP)
    out["source_city"]      = df["source_city"].map(CITY_MAP)
    out["departure_time"]   = df["departure_time"].map(TIME_MAP)
    out["stops"]            = df["stops"].map(STOPS_MAP)
    out["arrival_time"]     = df["arrival_time"].map(TIME_MAP)
    out["destination_city"] = df["destination_city"].map(CITY_MAP)
    out["class"]            = df["class"].map(CLASS_MAP)
    out["duration"]         = pd.to_numeric(df["duration"], errors="coerce")
    out["price"]            = pd.to_numeric(df["price"], errors="coerce")
    before = len(out)
    out = out.dropna()
    dropped = before - len(out)
    if dropped > 0:
        import warnings
        warnings.warn(
            f"preprocess_clean: dropped {dropped}/{before} rows due to unmapped "
            f"values (unknown airline/city/stop/time). Check encoding maps.",
            stacklevel=2
        )
    return out


# ─────────────────────────────────────────────────────────────
# economy.csv / business.csv  (company servers)
# ─────────────────────────────────────────────────────────────
def preprocess_raw(df: pd.DataFrame, flight_class: str = "Economy") -> pd.DataFrame:
    """
    Input columns:
        date, airline, ch_code, num_code, dep_time, from,
        time_taken, stop, arr_time, to, price
    Output: FEATURE_COLS + ['price']  (all numeric)
    """
    out = pd.DataFrame()
    out["airline"]          = df["airline"].map(AIRLINE_MAP)
    out["source_city"]      = df["from"].map(CITY_MAP)
    out["departure_time"]   = df["dep_time"].apply(
        lambda t: _hour_to_time_bucket(_parse_time(t)))
    out["stops"]            = df["stop"].apply(_parse_stops)
    out["arrival_time"]     = df["arr_time"].apply(
        lambda t: _hour_to_time_bucket(_parse_time(t)))
    out["destination_city"] = df["to"].map(CITY_MAP)
    out["class"]            = CLASS_MAP.get(flight_class, 0)
    out["duration"]         = df["time_taken"].apply(_parse_duration)
    out["price"]            = df["price"].apply(_parse_price)
    out = out.dropna()
    return out
