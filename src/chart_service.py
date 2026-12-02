"""
Interactive Dashboard Chart & Analytics Service.
Provides Power BI-style multi-dimensional filtering, dynamic KPI calculations,
8 Plotly-compatible JSON datasets, and carrier summary tables from real dataset records.
"""
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

import config
from src.data_loader import load_airline_metadata, load_airport_metadata, load_clean_dataset

logger = logging.getLogger("ChartService")


class ChartService:
    def __init__(self):
        self.df = None
        self.airline_names_map = {}
        self.airport_names_map = {}
        self.query_cache = {}
        self.max_cache_entries = 250
        self._initialize()

    def _initialize(self):
        """Loads clean processed flights dataset and metadata into memory."""
        try:
            self.df = load_clean_dataset()
            self.airline_names_map = load_airline_metadata()
            self.airport_names_map = load_airport_metadata()
            logger.info(f"ChartService initialized with {len(self.df):,} clean flight records.")
        except Exception as e:
            logger.error(f"Failed to initialize ChartService: {e}")

    def get_filter_options(self) -> dict:
        """Returns distinct options for dashboard filter dropdowns."""
        if self.df is None or len(self.df) == 0:
            return {
                "airlines": [],
                "months": [],
                "days_of_week": [],
                "origin_airports": [],
                "destination_airports": [],
                "total_dataset_rows": 0,
            }

        unique_airlines = sorted([str(c) for c in self.df["AIRLINE"].dropna().unique().tolist()])
        airlines_list = [
            {"code": c, "name": f"{self.airline_names_map.get(c, c)} ({c})"}
            for c in unique_airlines
        ]

        month_names = {
            1: "January", 2: "February", 3: "March", 4: "April",
            5: "May", 6: "June", 7: "July", 8: "August",
            9: "September", 10: "October", 11: "November", 12: "December"
        }
        unique_months = sorted([int(m) for m in self.df["MONTH"].dropna().unique()])
        months_list = [{"value": m, "label": f"{month_names.get(m, f'Month {m}')}"} for m in unique_months]

        dow_names = {
            1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday",
            5: "Friday", 6: "Saturday", 7: "Sunday"
        }
        unique_dow = sorted([int(d) for d in self.df["DAY_OF_WEEK"].dropna().unique()])
        dow_list = [{"value": d, "label": dow_names.get(d, f"Day {d}")} for d in unique_dow]

        top_origins = [
            str(c) for c in self.df["ORIGIN_AIRPORT"].dropna().value_counts().nlargest(40).index.tolist()
            if len(str(c)) == 3 and str(c).isalpha()
        ]
        origin_list = [
            {"code": c, "name": f"{c} - {self.airport_names_map.get(c, {}).get('name', 'Airport')[:25]}"}
            for c in sorted(top_origins)
        ]

        top_dests = [
            str(c) for c in self.df["DESTINATION_AIRPORT"].dropna().value_counts().nlargest(40).index.tolist()
            if len(str(c)) == 3 and str(c).isalpha()
        ]
        dest_list = [
            {"code": c, "name": f"{c} - {self.airport_names_map.get(c, {}).get('name', 'Airport')[:25]}"}
            for c in sorted(top_dests)
        ]

        return {
            "airlines": airlines_list,
            "months": months_list,
            "days_of_week": dow_list,
            "origin_airports": origin_list,
            "destination_airports": dest_list,
            "total_dataset_rows": len(self.df),
        }

    def _filter_dataframe(self, filters: dict) -> pd.DataFrame:
        """Applies multi-dimensional criteria filters efficiently."""
        if self.df is None:
            return pd.DataFrame()

        filtered = self.df

        airline = filters.get("airline")
        if airline and airline != "ALL":
            filtered = filtered[filtered["AIRLINE"].astype(str) == str(airline)]

        month = filters.get("month")
        if month and month != "ALL":
            try:
                filtered = filtered[filtered["MONTH"] == int(month)]
            except (ValueError, TypeError):
                pass

        dow = filters.get("day_of_week")
        if dow and dow != "ALL":
            try:
                filtered = filtered[filtered["DAY_OF_WEEK"] == int(dow)]
            except (ValueError, TypeError):
                pass

        origin = filters.get("origin_airport")
        if origin and origin != "ALL":
            filtered = filtered[filtered["ORIGIN_AIRPORT"].astype(str) == str(origin)]

        dest = filters.get("destination_airport")
        if dest and dest != "ALL":
            filtered = filtered[filtered["DESTINATION_AIRPORT"].astype(str) == str(dest)]

        delay_status = filters.get("delay_status")
        if delay_status in [0, 1, "0", "1"]:
            filtered = filtered[filtered["DELAY_STATUS"] == int(delay_status)]

        return filtered

    def get_dashboard_data(self, filters: dict) -> dict:
        """
        Computes dynamic KPIs, 8 Plotly chart structures, and carrier summary tables
        from filtered genuine records. Caches queries in-memory for instant response.
        """
        cache_key = hashlib.md5(json.dumps(filters, sort_keys=True).encode()).hexdigest()
        if cache_key in self.query_cache:
            return self.query_cache[cache_key]

        filtered_df = self._filter_dataframe(filters)
        total_rows = len(filtered_df)
        total_base = len(self.df) if self.df is not None else 1

        if total_rows == 0:
            return {
                "success": True,
                "is_empty": True,
                "message": "No flights found matching the selected filter criteria. Please broaden your selection.",
                "kpis": {
                    "total_flights": 0,
                    "delayed_flights": 0,
                    "ontime_flights": 0,
                    "delay_percentage": 0.0,
                    "ontime_percentage": 0.0,
                },
                "charts": {},
                "summary_table": [],
            }

        # 1. KPIs
        delayed_count = int(filtered_df["DELAY_STATUS"].sum())
        ontime_count = total_rows - delayed_count
        delay_pct = round((delayed_count / total_rows) * 100, 2)
        ontime_pct = round(100.0 - delay_pct, 2)

        kpis = {
            "total_flights": total_rows,
            "delayed_flights": delayed_count,
            "ontime_flights": ontime_count,
            "delay_percentage": delay_pct,
            "ontime_percentage": ontime_pct,
            "filter_ratio": round((total_rows / total_base) * 100, 1),
        }

        charts = {}

        # Chart 1: Delay Distribution Donut
        charts["delay_distribution"] = {
            "labels": ["On-Time (≤15 min)", "Delayed (>15 min)"],
            "values": [ontime_count, delayed_count],
            "percentages": [ontime_pct, delay_pct],
            "colors": ["#00FF88", "#FF4444"],
        }

        # Chart 2: Airline-wise Delay Analysis
        al_grp = (
            filtered_df.groupby("AIRLINE")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
        )
        al_grp["delay_rate"] = (al_grp["delayed"] / al_grp["total"]) * 100
        al_grp["name"] = al_grp["AIRLINE"].apply(lambda x: self.airline_names_map.get(str(x), str(x)))
        al_grp = al_grp.sort_values("delay_rate", ascending=True)

        charts["airline_delays"] = {
            "airlines": [f"{n} ({c})" for n, c in zip(al_grp["name"], al_grp["AIRLINE"])],
            "delay_rates": [round(float(r), 2) for r in al_grp["delay_rate"]],
            "flight_counts": [int(c) for c in al_grp["total"]],
        }

        # Chart 3: Monthly Delay Trend
        month_abbr = {
            1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
            7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
        }
        monthly = (
            filtered_df.groupby("MONTH")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
            .sort_values("MONTH")
        )
        monthly["delay_rate"] = (monthly["delayed"] / monthly["total"]) * 100

        charts["monthly_trend"] = {
            "months": [month_abbr.get(int(m), f"M{m}") for m in monthly["MONTH"]],
            "delay_rates": [round(float(r), 2) for r in monthly["delay_rate"]],
            "flight_counts": [int(c) for c in monthly["total"]],
        }

        # Chart 4: Day of Week Delay Analysis
        dow_names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
        dow_grp = (
            filtered_df.groupby("DAY_OF_WEEK")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
            .sort_values("DAY_OF_WEEK")
        )
        dow_grp["delay_rate"] = (dow_grp["delayed"] / dow_grp["total"]) * 100

        charts["day_of_week_delays"] = {
            "days": [dow_names.get(int(d), str(d)) for d in dow_grp["DAY_OF_WEEK"]],
            "delay_rates": [round(float(r), 2) for r in dow_grp["delay_rate"]],
            "flight_counts": [int(c) for c in dow_grp["total"]],
        }

        # Chart 5: Origin Airport Analysis (Top 12 Hubs)
        top_orig = filtered_df["ORIGIN_AIRPORT"].value_counts().nlargest(12).index.tolist()
        orig_df = filtered_df[filtered_df["ORIGIN_AIRPORT"].isin(top_orig)]
        orig_grp = (
            orig_df.groupby("ORIGIN_AIRPORT")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
        )
        orig_grp["delay_rate"] = (orig_grp["delayed"] / orig_grp["total"]) * 100
        orig_grp = orig_grp.sort_values("delay_rate", ascending=False)

        charts["origin_delays"] = {
            "airports": [str(c) for c in orig_grp["ORIGIN_AIRPORT"]],
            "delay_rates": [round(float(r), 2) for r in orig_grp["delay_rate"]],
            "flight_counts": [int(c) for c in orig_grp["total"]],
        }

        # Chart 6: Destination Airport Analysis (Top 12 Hubs)
        top_dest = filtered_df["DESTINATION_AIRPORT"].value_counts().nlargest(12).index.tolist()
        dest_df = filtered_df[filtered_df["DESTINATION_AIRPORT"].isin(top_dest)]
        dest_grp = (
            dest_df.groupby("DESTINATION_AIRPORT")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
        )
        dest_grp["delay_rate"] = (dest_grp["delayed"] / dest_grp["total"]) * 100
        dest_grp = dest_grp.sort_values("delay_rate", ascending=False)

        charts["dest_delays"] = {
            "airports": [str(c) for c in dest_grp["DESTINATION_AIRPORT"]],
            "delay_rates": [round(float(r), 2) for r in dest_grp["delay_rate"]],
            "flight_counts": [int(c) for c in dest_grp["total"]],
        }

        # Chart 7: Hourly Departure Pattern (Diurnal curve)
        hour_grp = (
            filtered_df.groupby("SCHEDULED_DEPARTURE_HOUR")
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
            .sort_values("SCHEDULED_DEPARTURE_HOUR")
        )
        hour_grp["delay_rate"] = (hour_grp["delayed"] / hour_grp["total"]) * 100

        charts["hourly_delays"] = {
            "hours": [f"{int(h):02d}:00" for h in hour_grp["SCHEDULED_DEPARTURE_HOUR"]],
            "delay_rates": [round(float(r), 2) for r in hour_grp["delay_rate"]],
            "flight_counts": [int(c) for c in hour_grp["total"]],
        }

        # Chart 8: Distance vs Delay Analysis (Binned)
        dist_bins = [0, 500, 1000, 1500, 2000, 6000]
        dist_labels = ["<500 mi", "500-1000 mi", "1000-1500 mi", "1500-2000 mi", ">2000 mi"]
        f_copy = filtered_df.copy()
        f_copy["dist_bin"] = pd.cut(f_copy["DISTANCE"], bins=dist_bins, labels=dist_labels, right=False)
        dist_grp = (
            f_copy.groupby("dist_bin", observed=False)
            .agg(total=("DELAY_STATUS", "count"), delayed=("DELAY_STATUS", "sum"))
            .reset_index()
        )
        dist_grp["delay_rate"] = (dist_grp["delayed"] / dist_grp["total"].replace(0, 1)) * 100

        charts["distance_delay"] = {
            "bins": [str(b) for b in dist_grp["dist_bin"]],
            "delay_rates": [round(float(r), 2) for r in dist_grp["delay_rate"]],
            "flight_counts": [int(c) for c in dist_grp["total"]],
        }

        # Dynamic Summary Table: Carrier Performance Under Active Filters
        table_rows = []
        al_table_grp = (
            filtered_df.groupby("AIRLINE")
            .agg(
                total_flights=("DELAY_STATUS", "count"),
                delayed_flights=("DELAY_STATUS", "sum"),
                avg_distance=("DISTANCE", "mean"),
                avg_time=("SCHEDULED_TIME", "mean"),
            )
            .reset_index()
        )
        al_table_grp["delay_rate"] = (al_table_grp["delayed_flights"] / al_table_grp["total_flights"]) * 100
        al_table_grp["ontime_rate"] = 100.0 - al_table_grp["delay_rate"]
        al_table_grp = al_table_grp.sort_values("total_flights", ascending=False)

        for _, r in al_table_grp.iterrows():
            code = str(r["AIRLINE"])
            table_rows.append({
                "carrier_code": code,
                "carrier_name": self.airline_names_map.get(code, code),
                "total_flights": int(r["total_flights"]),
                "delayed_flights": int(r["delayed_flights"]),
                "ontime_flights": int(r["total_flights"] - r["delayed_flights"]),
                "delay_rate": round(float(r["delay_rate"]), 1),
                "ontime_rate": round(float(r["ontime_rate"]), 1),
                "avg_distance": round(float(r["avg_distance"]), 0),
                "avg_duration": round(float(r["avg_time"]), 0),
            })

        response = {
            "success": True,
            "is_empty": False,
            "kpis": kpis,
            "charts": charts,
            "summary_table": table_rows,
        }

        if len(self.query_cache) >= self.max_cache_entries:
            self.query_cache.clear()
        self.query_cache[cache_key] = response
        return response


# Singleton instance
chart_service = ChartService()
