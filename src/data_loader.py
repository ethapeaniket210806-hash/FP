"""
Data Loading and Validation Module.
Handles loading raw CSV datasets, checking integrity, missing value analysis,
cancellation/diversion filtering, and target variable generation.
"""
import logging
from pathlib import Path
import pandas as pd
import numpy as np

import config

logger = logging.getLogger("DataLoader")


def validate_dataset_files() -> dict:
    """
    Checks that raw dataset files exist and returns status details.
    """
    flights_exist = config.FLIGHTS_FILE.exists()
    airlines_exist = config.AIRLINES_FILE.exists()
    airports_exist = config.AIRPORTS_FILE.exists()
    processed_exist = config.PROCESSED_DATA_FILE.exists()

    status = {
        "flights_file_exists": flights_exist,
        "airlines_file_exists": airlines_exist,
        "airports_file_exists": airports_exist,
        "processed_file_exists": processed_exist,
        "is_ready": bool((flights_exist or processed_exist) and airlines_exist and airports_exist),
        "source": "flights.csv" if flights_exist else ("processed_flights.parquet" if processed_exist else "none"),
        "flights_path": str(config.FLIGHTS_FILE),
        "airlines_path": str(config.AIRLINES_FILE),
        "airports_path": str(config.AIRPORTS_FILE),
    }
    return status


def load_airline_metadata() -> dict[str, str]:
    """
    Loads airlines mapping: IATA_CODE -> AIRLINE full name.
    """
    if not config.AIRLINES_FILE.exists():
        logger.warning(f"Airlines file not found at {config.AIRLINES_FILE}")
        return {}
    df = pd.read_csv(config.AIRLINES_FILE)
    return dict(zip(df["IATA_CODE"].astype(str), df["AIRLINE"].astype(str)))


def load_airport_metadata() -> dict[str, dict]:
    """
    Loads airport metadata mapping: IATA_CODE -> {name, city, state, lat, lon}.
    """
    if not config.AIRPORTS_FILE.exists():
        logger.warning(f"Airports file not found at {config.AIRPORTS_FILE}")
        return {}
    df = pd.read_csv(config.AIRPORTS_FILE)
    airports = {}
    for _, row in df.iterrows():
        code = str(row["IATA_CODE"]).strip()
        airports[code] = {
            "name": str(row.get("AIRPORT", "")),
            "city": str(row.get("CITY", "")),
            "state": str(row.get("STATE", "")),
            "latitude": float(row.get("LATITUDE", 0.0)) if pd.notnull(row.get("LATITUDE")) else None,
            "longitude": float(row.get("LONGITUDE", 0.0)) if pd.notnull(row.get("LONGITUDE")) else None,
        }
    return airports


def build_processed_dataset(sample_size: int = config.SAMPLE_SIZE_LIMIT) -> pd.DataFrame:
    """
    Reads raw flights.csv in chunks, filters out cancelled/diverted flights,
    constructs the binary target DELAY_STATUS (1 if ARRIVAL_DELAY > 15 else 0),
    drops duplicates, formats airport codes, and caches the clean benchmark dataset to Parquet.
    """
    if not config.FLIGHTS_FILE.exists():
        raise FileNotFoundError(f"flights.csv not found at {config.FLIGHTS_FILE}")

    load_cols = [
        "YEAR", "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE",
        "ORIGIN_AIRPORT", "DESTINATION_AIRPORT",
        "SCHEDULED_DEPARTURE", "SCHEDULED_TIME", "DISTANCE",
        "ARRIVAL_DELAY", "CANCELLED", "DIVERTED"
    ]

    logger.info(f"Loading flights dataset from {config.FLIGHTS_FILE} in chunks...")
    chunks = []
    total_scanned = 0

    for chunk in pd.read_csv(
        config.FLIGHTS_FILE,
        usecols=load_cols,
        chunksize=config.CHUNK_SIZE,
        low_memory=False,
    ):
        total_scanned += len(chunk)
        # Filter 1: Drop cancelled and diverted flights
        chunk = chunk[(chunk["CANCELLED"] == 0) & (chunk["DIVERTED"] == 0)]

        # Filter 2: Drop null arrival delays
        chunk = chunk.dropna(subset=["ARRIVAL_DELAY"])

        # Filter 3: Ensure 3-letter uppercase IATA codes
        chunk["ORIGIN_AIRPORT"] = chunk["ORIGIN_AIRPORT"].astype(str)
        chunk["DESTINATION_AIRPORT"] = chunk["DESTINATION_AIRPORT"].astype(str)
        chunk = chunk[
            chunk["ORIGIN_AIRPORT"].str.match(r"^[A-Z]{3}$")
            & chunk["DESTINATION_AIRPORT"].str.match(r"^[A-Z]{3}$")
        ]

        if len(chunk) > 0:
            # Sample across each chunk for balanced seasonal distribution
            n = min(len(chunk), max(1, int(config.CHUNK_SIZE * 0.06)))
            chunks.append(chunk.sample(n=n, random_state=config.RANDOM_STATE))

        if sum(len(c) for c in chunks) >= sample_size:
            break

    df = pd.concat(chunks, ignore_index=True).iloc[:sample_size].copy()

    # Create Binary Target: 1 if ARRIVAL_DELAY > 15 else 0
    df[config.TARGET_COLUMN] = (df["ARRIVAL_DELAY"] > config.DELAY_THRESHOLD_MINUTES).astype(int)

    # Derive Scheduled Departure Hour (0-23)
    df["SCHEDULED_DEPARTURE_HOUR"] = (df["SCHEDULED_DEPARTURE"] // 100).clip(0, 23).astype(int)

    # Convert types
    df["MONTH"] = df["MONTH"].astype(int)
    df["DAY"] = df["DAY"].astype(int)
    df["DAY_OF_WEEK"] = df["DAY_OF_WEEK"].astype(int)
    df["DISTANCE"] = df["DISTANCE"].astype(float)
    df["SCHEDULED_TIME"] = df["SCHEDULED_TIME"].astype(float)
    df["AIRLINE"] = df["AIRLINE"].astype(str)

    # Drop any exact duplicates
    df = df.drop_duplicates(subset=[
        "MONTH", "DAY", "DAY_OF_WEEK", "AIRLINE",
        "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE"
    ]).reset_index(drop=True)

    # Enrich with airline name
    airline_map = load_airline_metadata()
    df["AIRLINE_NAME"] = df["AIRLINE"].map(airline_map).fillna(df["AIRLINE"])

    logger.info(f"Clean benchmark dataset created: {len(df):,} records. Delayed ratio: {df[config.TARGET_COLUMN].mean():.2%}")

    # Save to parquet cache
    config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.PROCESSED_DATA_FILE, index=False)
    logger.info(f"Saved processed dataset to {config.PROCESSED_DATA_FILE}")

    return df


def load_clean_dataset() -> pd.DataFrame:
    """
    Loads clean processed dataset from cache if available, otherwise builds it.
    """
    if config.PROCESSED_DATA_FILE.exists():
        try:
            df = pd.read_parquet(config.PROCESSED_DATA_FILE)
            logger.info(f"Loaded processed dataset from cache ({len(df):,} records).")
            return df
        except Exception as e:
            logger.warning(f"Could not read processed parquet cache ({e}). Rebuilding...")

    # Build from raw flights.csv
    return build_processed_dataset()
