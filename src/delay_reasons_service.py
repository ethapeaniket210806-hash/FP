"""
Historical Flight Delay Reasons Analysis Service.
Analyzes post-flight root-causes from the 5 standard BTS delay categories:
AIRLINE_DELAY, WEATHER_DELAY, AIR_SYSTEM_DELAY, LATE_AIRCRAFT_DELAY, SECURITY_DELAY.
Supports multi-dimensional filtering, 7 Plotly charts, KPIs, and summary tables.
"""
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

import config
from src.data_loader import load_airline_metadata, load_airport_metadata

logger = logging.getLogger("DelayReasonsService")

DELAY_REASON_COLUMNS = [
    "AIRLINE_DELAY",
    "WEATHER_DELAY",
    "AIR_SYSTEM_DELAY",
    "LATE_AIRCRAFT_DELAY",
    "SECURITY_DELAY",
]

DELAY_REASON_LABELS = {
    "AIRLINE_DELAY": "Airline (Carrier) Delay",
    "WEATHER_DELAY": "Weather Delay",
    "AIR_SYSTEM_DELAY": "Air System / NAS Delay",
    "LATE_AIRCRAFT_DELAY": "Late Aircraft Delay",
    "SECURITY_DELAY": "Security Delay",
}

DELAY_REASON_DESCRIPTIONS = {
    "AIRLINE_DELAY": "Carrier turnaround, maintenance, crew scheduling, aircraft servicing, and baggage operations.",
    "WEATHER_DELAY": "Severe meteorological conditions including thunderstorms, blizzards, wind shear, and low visibility.",
    "AIR_SYSTEM_DELAY": "National Aviation System (NAS) routing, FAA air traffic flow management, and airport volume surges.",
    "LATE_AIRCRAFT_DELAY": "Previous flight arrival delay cascading downstream across connecting flight legs of the same airframe.",
    "SECURITY_DELAY": "TSA terminal breaches, baggage re-screening, unauthorized concourse access, and security clearance delays.",
}


class DelayReasonsService:
    def __init__(self):
        self.df = None
        self.data_available = False
        self.row_count = 0
        self.query_cache = {}
        self.max_cache_entries = 200
        self.airline_names_map = {}
        self.airport_names_map = {}
        self._initialize()

    def _initialize(self):
        """Loads metadata maps and builds or loads the historical reasons dataset."""
        try:
            self.airline_names_map = load_airline_metadata()
            self.airport_names_map = load_airport_metadata()
        except Exception as e:
            logger.warning(f"Could not load metadata maps: {e}")

        self._load_or_build_reasons_dataset()

    def _load_or_build_reasons_dataset(self):
        """Tries parquet cache first, falls back to raw flights.csv."""
        # 1. Check Parquet cache
        if config.DELAY_REASONS_CACHE_FILE.exists():
            try:
                self.df = pd.read_parquet(config.DELAY_REASONS_CACHE_FILE)
                if self._validate_columns():
                    self.data_available = True
                    self.row_count = len(self.df)
                    logger.info(f"Loaded delay reasons cache ({self.row_count:,} records).")
                    return
            except Exception as e:
                logger.warning(f"Could not read delay reasons cache ({e}). Rebuilding...")

        # 2. Build from raw flights.csv
        if config.FLIGHTS_FILE.exists():
            logger.info("Extracting delay reason rows from flights.csv in chunks...")
            self._build_from_full_flights()
        else:
            self.data_available = False
            logger.warning("flights.csv not found for delay reasons analysis.")

    def _validate_columns(self) -> bool:
        if self.df is None or len(self.df) == 0:
            return False
        return any(c in self.df.columns for c in DELAY_REASON_COLUMNS)

    def _build_from_full_flights(self):
        """Chunk-processes flights.csv to extract genuine rows with non-zero recorded delay causes."""
        try:
            peek = pd.read_csv(config.FLIGHTS_FILE, nrows=3)
            present_reasons = [c for c in DELAY_REASON_COLUMNS if c in peek.columns]
            if not present_reasons:
                self.data_available = False
                logger.warning("No delay reason columns found in flights.csv.")
                return

            base_cols = [
                "MONTH", "DAY_OF_WEEK", "AIRLINE", "ORIGIN_AIRPORT",
                "DESTINATION_AIRPORT", "CANCELLED", "DIVERTED"
            ]
            load_cols = [c for c in base_cols if c in peek.columns] + present_reasons

            chunks = []
            sample_target = min(config.SAMPLE_SIZE_LIMIT, 100_000)

            for chunk in pd.read_csv(
                config.FLIGHTS_FILE,
                usecols=load_cols,
                chunksize=config.CHUNK_SIZE,
                low_memory=False,
            ):
                if "CANCELLED" in chunk.columns:
                    chunk = chunk[chunk["CANCELLED"] == 0]
                if "DIVERTED" in chunk.columns:
                    chunk = chunk[chunk["DIVERTED"] == 0]

                # Format airport codes
                if "ORIGIN_AIRPORT" in chunk.columns and "DESTINATION_AIRPORT" in chunk.columns:
                    chunk["ORIGIN_AIRPORT"] = chunk["ORIGIN_AIRPORT"].astype(str)
                    chunk["DESTINATION_AIRPORT"] = chunk["DESTINATION_AIRPORT"].astype(str)
                    chunk = chunk[
                        chunk["ORIGIN_AIRPORT"].str.match(r"^[A-Z]{3}$")
                        & chunk["DESTINATION_AIRPORT"].str.match(r"^[A-Z]{3}$")
                    ]

                # Keep only flights where sum of recorded delay causes > 0
                reason_mask = chunk[present_reasons].fillna(0).sum(axis=1) > 0
                chunk = chunk[reason_mask]

                if len(chunk) > 0:
                    n = min(len(chunk), 5000)
                    chunks.append(chunk.sample(n=n, random_state=config.RANDOM_STATE))

                if sum(len(c) for c in chunks) >= sample_target:
                    break

            if not chunks:
                self.data_available = False
                return

            self.df = pd.concat(chunks, ignore_index=True).iloc[:sample_target].copy()

            # Ensure numeric columns
            for col in DELAY_REASON_COLUMNS:
                if col in self.df.columns:
                    self.df[col] = pd.to_numeric(self.df[col], errors="coerce").fillna(0.0)
                else:
                    self.df[col] = 0.0

            self.df["MONTH"] = pd.to_numeric(self.df.get("MONTH", 6), errors="coerce").fillna(6).astype(int)
            self.df["DAY_OF_WEEK"] = pd.to_numeric(self.df.get("DAY_OF_WEEK", 4), errors="coerce").fillna(4).astype(int)
            self.df["AIRLINE"] = self.df["AIRLINE"].astype(str)
            self.df["ORIGIN_AIRPORT"] = self.df["ORIGIN_AIRPORT"].astype(str)
            self.df["DESTINATION_AIRPORT"] = self.df["DESTINATION_AIRPORT"].astype(str)

            self.row_count = len(self.df)
            self.data_available = True

            # Save cache
            config.DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            self.df.to_parquet(config.DELAY_REASONS_CACHE_FILE, index=False)
            logger.info(f"Cached delay reasons dataset to {config.DELAY_REASONS_CACHE_FILE} ({self.row_count:,} rows).")

        except Exception as e:
            logger.error(f"Error extracting delay reasons: {e}")
            self.data_available = False

    def get_filter_options(self) -> dict:
        """Returns clean dropdown options for delay reasons filters."""
        if not self.data_available or self.df is None:
            return {"airlines": [], "months": [], "origin_airports": [], "destination_airports": []}

        unique_airlines = sorted([str(c) for c in self.df["AIRLINE"].dropna().unique().tolist()])
        airlines = [
            {"code": c, "name": f"{self.airline_names_map.get(c, c)} ({c})"}
            for c in unique_airlines
        ]

        month_names = {
            1: "January", 2: "February", 3: "March", 4: "April",
            5: "May", 6: "June", 7: "July", 8: "August",
            9: "September", 10: "October", 11: "November", 12: "December"
        }
        months = [
            {"value": int(m), "label": month_names.get(int(m), f"Month {m}")}
            for m in sorted([int(m) for m in self.df["MONTH"].dropna().unique()])
        ]

        top_origins = [
            str(c) for c in self.df["ORIGIN_AIRPORT"].dropna().value_counts().nlargest(40).index.tolist()
            if len(str(c)) == 3 and str(c).isalpha()
        ]
        origin_list = [
            {"code": c, "name": f"{c} – {self.airport_names_map.get(c, {}).get('name', 'Airport')[:25]}"}
            for c in sorted(top_origins)
        ]

        top_dests = [
            str(c) for c in self.df["DESTINATION_AIRPORT"].dropna().value_counts().nlargest(40).index.tolist()
            if len(str(c)) == 3 and str(c).isalpha()
        ]
        dest_list = [
            {"code": c, "name": f"{c} – {self.airport_names_map.get(c, {}).get('name', 'Airport')[:25]}"}
            for c in sorted(top_dests)
        ]

        return {
            "airlines": airlines,
            "months": months,
            "origin_airports": origin_list,
            "destination_airports": dest_list,
        }

    def _filter_df(self, filters: dict) -> pd.DataFrame:
        if self.df is None:
            return pd.DataFrame()
        df = self.df
        airline = filters.get("airline")
        if airline and airline != "ALL":
            df = df[df["AIRLINE"].astype(str) == str(airline)]
        month = filters.get("month")
        if month and month != "ALL":
            try:
                df = df[df["MONTH"] == int(month)]
            except (ValueError, TypeError):
                pass
        origin = filters.get("origin_airport")
        if origin and origin != "ALL" and "ORIGIN_AIRPORT" in df.columns:
            df = df[df["ORIGIN_AIRPORT"].astype(str) == str(origin)]
        dest = filters.get("destination_airport")
        if dest and dest != "ALL" and "DESTINATION_AIRPORT" in df.columns:
            df = df[df["DESTINATION_AIRPORT"].astype(str) == str(dest)]
        return df

    def get_reasons_data(self, filters: dict) -> dict:
        """
        Computes all 7 delay cause charts, KPIs, and summary tables from real records.
        """
        if not self.data_available:
            return {
                "success": True,
                "data_available": False,
                "message": "Delay reason columns are not present in current dataset files.",
            }

        cache_key = hashlib.md5(json.dumps(filters, sort_keys=True).encode()).hexdigest()
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]

        df = self._filter_df(filters)
        total_rows = len(df)

        if total_rows == 0:
            return {
                "success": True,
                "data_available": True,
                "is_empty": True,
                "message": "No delay records matched the selected filter criteria.",
                "total_rows": 0,
            }

        # 1. Total minutes & affected flights per cause
        cause_totals = {}
        cause_flight_counts = {}
        for col in DELAY_REASON_COLUMNS:
            col_data = df[col].fillna(0)
            cause_totals[col] = round(float(col_data.sum()), 1)
            cause_flight_counts[col] = int((col_data > 0).sum())

        total_delay_minutes = sum(cause_totals.values())
        total_delay_hours = round(total_delay_minutes / 60.0, 1)
        cause_labels = [DELAY_REASON_LABELS[c] for c in DELAY_REASON_COLUMNS]

        # 2. Percentage contribution of each cause
        pct_values = [
            round((cause_totals[c] / total_delay_minutes * 100), 2) if total_delay_minutes > 0 else 0.0
            for c in DELAY_REASON_COLUMNS
        ]

        dominant_idx = int(np.argmax([cause_totals[c] for c in DELAY_REASON_COLUMNS]))
        dominant_cause = cause_labels[dominant_idx]
        dominant_pct = pct_values[dominant_idx]

        # 3. Monthly delay trends across 5 causes
        month_abbr = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
        }
        all_months_in_df = sorted([int(m) for m in df["MONTH"].dropna().unique()])
        monthly_traces = {}
        for col in DELAY_REASON_COLUMNS:
            monthly_grp = (
                df.groupby("MONTH")[col]
                .sum()
                .reindex(all_months_in_df, fill_value=0)
                .reset_index()
                .rename(columns={col: "total_minutes"})
            )
            monthly_traces[DELAY_REASON_LABELS[col]] = {
                "months": [month_abbr.get(int(m), f"M{m}") for m in monthly_grp["MONTH"]],
                "values": [round(float(v), 1) for v in monthly_grp["total_minutes"]],
            }

        # 4. Airline-wise delay comparison
        df_al_tot = df.groupby("AIRLINE")[DELAY_REASON_COLUMNS].sum().sum(axis=1).sort_values(ascending=True)
        sorted_airlines = df_al_tot.index.tolist()
        sorted_al_labels = [
            f"{self.airline_names_map.get(str(x), str(x))} ({x})" for x in sorted_airlines
        ]

        airline_traces = {}
        for col in DELAY_REASON_COLUMNS:
            al_grp = df.groupby("AIRLINE")[col].sum().reindex(sorted_airlines, fill_value=0)
            airline_traces[DELAY_REASON_LABELS[col]] = {
                "airlines": sorted_al_labels,
                "values": [round(float(v), 1) for v in al_grp.values],
            }

        # 5. Delay reasons by origin airport (Top 12 hubs)
        origin_airport_data = None
        if "ORIGIN_AIRPORT" in df.columns:
            top_origins = (
                df.groupby("ORIGIN_AIRPORT")[DELAY_REASON_COLUMNS]
                .sum()
                .sum(axis=1)
                .nlargest(12)
                .sort_values(ascending=True)
            )
            sorted_origins = top_origins.index.tolist()
            origin_labels = [
                f"{c} - {self.airport_names_map.get(c, {}).get('name', 'Airport')[:20]}"
                for c in sorted_origins
            ]
            orig_causes = {}
            for col in DELAY_REASON_COLUMNS:
                col_series = df.groupby("ORIGIN_AIRPORT")[col].sum().reindex(sorted_origins, fill_value=0)
                orig_causes[DELAY_REASON_LABELS[col]] = [round(float(v), 1) for v in col_series.values]

            origin_airport_data = {
                "airports": origin_labels,
                "codes": sorted_origins,
                "causes": orig_causes,
            }

        # 6. Delay reasons by destination airport (Top 12 hubs)
        dest_airport_data = None
        if "DESTINATION_AIRPORT" in df.columns:
            top_dests = (
                df.groupby("DESTINATION_AIRPORT")[DELAY_REASON_COLUMNS]
                .sum()
                .sum(axis=1)
                .nlargest(12)
                .sort_values(ascending=True)
            )
            sorted_dests = top_dests.index.tolist()
            dest_labels = [
                f"{c} - {self.airport_names_map.get(c, {}).get('name', 'Airport')[:20]}"
                for c in sorted_dests
            ]
            dest_causes = {}
            for col in DELAY_REASON_COLUMNS:
                col_series = df.groupby("DESTINATION_AIRPORT")[col].sum().reindex(sorted_dests, fill_value=0)
                dest_causes[DELAY_REASON_LABELS[col]] = [round(float(v), 1) for v in col_series.values]

            dest_airport_data = {
                "airports": dest_labels,
                "codes": sorted_dests,
                "causes": dest_causes,
            }

        # 7. Summary Table
        summary_table = []
        for i, col in enumerate(DELAY_REASON_COLUMNS):
            tot_min = cause_totals[col]
            tot_hr = round(tot_min / 60.0, 1)
            fl_cnt = cause_flight_counts[col]
            pct = pct_values[i]
            avg_min = round(tot_min / max(1, fl_cnt), 1) if fl_cnt > 0 else 0.0

            summary_table.append({
                "code": col,
                "cause": DELAY_REASON_LABELS[col],
                "total_minutes": tot_min,
                "total_hours": tot_hr,
                "affected_flights": fl_cnt,
                "percentage": pct,
                "avg_delay_per_flight": avg_min,
                "primary_driver": DELAY_REASON_DESCRIPTIONS[col],
            })
        summary_table.sort(key=lambda x: x["total_minutes"], reverse=True)

        result = {
            "success": True,
            "data_available": True,
            "is_empty": False,
            "total_rows": total_rows,
            "total_delay_minutes": round(total_delay_minutes, 1),
            "total_delay_hours": total_delay_hours,
            "dominant_cause": dominant_cause,
            "dominant_cause_pct": dominant_pct,
            "cause_labels": cause_labels,
            "cause_totals": [cause_totals[c] for c in DELAY_REASON_COLUMNS],
            "cause_flight_counts": [cause_flight_counts[c] for c in DELAY_REASON_COLUMNS],
            "cause_percentages": pct_values,
            "monthly_traces": monthly_traces,
            "airline_traces": airline_traces,
            "origin_airport_data": origin_airport_data,
            "dest_airport_data": dest_airport_data,
            "summary_table": summary_table,
        }

        if len(self.query_cache) >= self.max_cache_entries:
            self.query_cache.clear()
        self.query_cache[cache_key] = result
        return result


# Singleton instance
delay_reasons_service = DelayReasonsService()
