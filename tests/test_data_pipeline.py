"""
Tests for Data Loader, Preprocessing, and Feature Engineering modules.
"""
import pytest
import pandas as pd
import numpy as np

import config
from src.data_loader import validate_dataset_files, load_clean_dataset, load_airline_metadata
from src.feature_engineering import (
    apply_feature_engineering,
    prepare_prediction_input,
    EXCLUDED_LEAKAGE_FEATURES,
)
from src.data_preprocessing import create_preprocessor_pipeline


class TestDataPipeline:
    def test_validate_dataset_files(self):
        status = validate_dataset_files()
        assert status["is_ready"] is True
        assert status["airlines_file_exists"] is True
        assert status["airports_file_exists"] is True

    def test_load_airline_metadata(self):
        airlines = load_airline_metadata()
        assert len(airlines) > 0
        assert "DL" in airlines
        assert "Delta Air Lines" in airlines["DL"]

    def test_clean_dataset_structure(self):
        df = load_clean_dataset()
        assert len(df) > 50000
        assert config.TARGET_COLUMN in df.columns
        assert df[config.TARGET_COLUMN].isin([0, 1]).all()

        # Strict Leakage check: Ensure no post-flight outcome columns are used as model features
        for leakage_col in EXCLUDED_LEAKAGE_FEATURES:
            assert leakage_col not in config.ALL_MODEL_FEATURES

    def test_feature_engineering(self):
        df = load_clean_dataset()
        engineered = apply_feature_engineering(df.head(100))
        assert "ORIGIN_AIRPORT_TOP" in engineered.columns
        assert "DESTINATION_AIRPORT_TOP" in engineered.columns

    def test_prediction_input_preparation(self):
        input_df = prepare_prediction_input(
            airline="AA",
            origin_airport="JFK",
            destination_airport="LAX",
            month=12,
            day=24,
            day_of_week=4,
            scheduled_departure_hour=9,
            distance=2475,
            scheduled_time=360,
        )
        assert len(input_df) == 1
        assert input_df["AIRLINE"].iloc[0] == "AA"
        assert input_df["ORIGIN_AIRPORT_TOP"].iloc[0] == "JFK"
        assert input_df["DESTINATION_AIRPORT_TOP"].iloc[0] == "LAX"
        assert input_df["SCHEDULED_DEPARTURE_HOUR"].iloc[0] == 9
