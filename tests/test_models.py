"""
Tests for ML Models persistence, inference, and evaluation metrics.
"""
import pytest
import joblib
import numpy as np

import config
from src.evaluate_models import load_evaluation_results


class TestModels:
    def test_all_four_models_exist(self):
        for name, meta in config.MODELS_CONFIG.items():
            path = config.MODELS_DIR / meta["file"]
            assert path.exists(), f"Model file for {name} missing at {path}"

    def test_preprocessor_exists(self):
        assert config.PREPROCESSOR_FILE.exists()

    def test_evaluation_metrics_complete(self):
        eval_data = load_evaluation_results()
        assert eval_data.get("success") is True
        summary = eval_data.get("metrics_summary", {})
        assert len(summary) == 4

        for model_name in ["Decision Tree", "Random Forest", "Logistic Regression", "Gaussian Naive Bayes"]:
            assert model_name in summary
            m = summary[model_name]
            assert 0.0 <= m["accuracy"] <= 1.0
            assert 0.0 <= m["roc_auc"] <= 1.0
            assert 0.0 <= m["f1_score"] <= 1.0
            assert m["training_time_seconds"] >= 0.0

        best = eval_data.get("best_model_selection", {})
        assert best.get("best_model_name") == "Random Forest"
        assert best.get("roc_auc") > 0.60
