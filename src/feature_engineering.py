"""
Feature Engineering and Selection Module.
Strictly isolates pre-departure features to prevent data leakage.
Encodes high-cardinality airports into Top N + 'OTHER' categories.
"""
import json
import logging
from pathlib import Path
import pandas as pd
import numpy as np

import config

logger = logging.getLogger("FeatureEngineering")

TOP_AIRPORTS_FILE = config.MODELS_DIR / "top_airports.json"

# Explicit Feature Documentation
SELECTED_FEATURES_DOCUMENTATION = {
    "MONTH": "Month of travel (1-12). Captures seasonal weather dynamics and peak holiday travel surges.",
    "DAY": "Day of the month (1-31). Captures beginning/mid/end of month operational travel rhythms.",
    "DAY_OF_WEEK": "Day of the week (1=Monday .. 7=Sunday). Captures business vs weekend travel congestion.",
    "SCHEDULED_DEPARTURE_HOUR": "Scheduled hour of departure (0-23). Captures daily cascading turnaround delays.",
    "SCHEDULED_TIME": "Scheduled flight duration in minutes. Differentiates short-haul vs long-haul schedules.",
    "DISTANCE": "Great-circle distance between origin and destination in miles.",
    "AIRLINE": "Categorical IATA carrier code (e.g., DL, AA, WN, UA). Captures airline fleet turnaround efficiency.",
    "ORIGIN_AIRPORT_TOP": "Top 30 busiest departure hub airports, with low-volume airports bucketed into 'OTHER'.",
    "DESTINATION_AIRPORT_TOP": "Top 30 busiest arrival hub airports, with low-volume airports bucketed into 'OTHER'.",
}

EXCLUDED_LEAKAGE_FEATURES = [
    "ARRIVAL_DELAY",            # Target derivation source
    "DEPARTURE_DELAY",          # Pre-arrival post-schedule outcome
    "DEPARTURE_TIME",           # Actual departure time
    "ARRIVAL_TIME",             # Actual arrival time
    "TAXI_OUT",                 # Post-gate event
    "WHEELS_OFF",               # Post-gate event
    "TAXI_IN",                  # Post-landing event
    "WHEELS_ON",                # Post-landing event
    "ELAPSED_TIME",             # Actual flight duration
    "AIR_TIME",                 # Actual time in air
    "CANCELLED",                # Flight termination flag
    "CANCELLATION_REASON",      # Post-cancellation categorization
    "DIVERTED",                 # Flight re-routing flag
    "AIRLINE_DELAY",            # Post-flight delay breakdown
    "WEATHER_DELAY",            # Post-flight delay breakdown
    "AIR_SYSTEM_DELAY",         # Post-flight delay breakdown
    "LATE_AIRCRAFT_DELAY",      # Post-flight delay breakdown
    "SECURITY_DELAY",           # Post-flight delay breakdown
]


def identify_top_airports(df: pd.DataFrame, top_n: int = config.TOP_AIRPORTS_COUNT) -> list[str]:
    """
    Identifies top N airports across both origin and destination by total flight volume.
    """
    origins = df["ORIGIN_AIRPORT"].value_counts()
    dests = df["DESTINATION_AIRPORT"].value_counts()
    combined = origins.add(dests, fill_value=0)
    top_airports = combined.nlargest(top_n).index.astype(str).tolist()

    # Save to models directory for inference reproducibility
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(TOP_AIRPORTS_FILE, "w", encoding="utf-8") as f:
        json.dump(top_airports, f, indent=2)

    logger.info(f"Identified {len(top_airports)} top airports and saved to {TOP_AIRPORTS_FILE}")
    return top_airports


def get_top_airports() -> list[str]:
    """
    Retrieves the saved top airports list or sensible fallback defaults.
    """
    if TOP_AIRPORTS_FILE.exists():
        try:
            with open(TOP_AIRPORTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Could not load top airports file: {e}")

    # Fallback to major US hubs
    return [
        "ATL", "ORD", "DFW", "DEN", "LAX", "SFO", "PHX", "IAH", "LAS", "MSP",
        "DTW", "BOS", "SLC", "MCO", "CLT", "EWR", "JFK", "LGA", "SEA", "BWI",
        "MDW", "FLL", "SAN", "DCA", "TPA", "PHL", "PDX", "BNA", "STL", "HOU"
    ]


def apply_feature_engineering(df: pd.DataFrame, top_airports: list[str] = None) -> pd.DataFrame:
    """
    Applies feature transformations to the dataset:
    - Derives SCHEDULED_DEPARTURE_HOUR if not present
    - Buckets non-top airports into 'OTHER'
    """
    data = df.copy()

    if "SCHEDULED_DEPARTURE_HOUR" not in data.columns and "SCHEDULED_DEPARTURE" in data.columns:
        data["SCHEDULED_DEPARTURE_HOUR"] = (data["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype(int)

    if "DAY" not in data.columns:
        data["DAY"] = 15  # nominal mid-month fallback

    if top_airports is None:
        top_airports = get_top_airports()

    top_set = set(top_airports)
    data["ORIGIN_AIRPORT_TOP"] = data["ORIGIN_AIRPORT"].apply(lambda x: x if x in top_set else "OTHER")
    data["DESTINATION_AIRPORT_TOP"] = data["DESTINATION_AIRPORT"].apply(lambda x: x if x in top_set else "OTHER")

    return data


def prepare_prediction_input(
    airline: str,
    origin_airport: str,
    destination_airport: str,
    month: int,
    day: int = 15,
    day_of_week: int = 4,
    scheduled_departure_hour: int = 12,
    scheduled_time: float = 120.0,
    distance: float = 600.0,
) -> pd.DataFrame:
    """
    Prepares a single flight schedule input for live model inference.
    """
    top_airports = set(get_top_airports())

    origin_clean = str(origin_airport).strip().upper()
    dest_clean = str(destination_airport).strip().upper()
    airline_clean = str(airline).strip().upper()

    origin_top = origin_clean if origin_clean in top_airports else "OTHER"
    dest_top = dest_clean if dest_clean in top_airports else "OTHER"

    input_dict = {
        "MONTH": [int(month)],
        "DAY": [int(day)],
        "DAY_OF_WEEK": [int(day_of_week)],
        "SCHEDULED_DEPARTURE_HOUR": [int(scheduled_departure_hour)],
        "SCHEDULED_TIME": [float(scheduled_time)],
        "DISTANCE": [float(distance)],
        "AIRLINE": [airline_clean],
        "ORIGIN_AIRPORT_TOP": [origin_top],
        "DESTINATION_AIRPORT_TOP": [dest_top],
    }

    df = pd.DataFrame(input_dict)
    return df
