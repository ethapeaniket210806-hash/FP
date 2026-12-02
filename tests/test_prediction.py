"""
Tests for Prediction Service and Explainability module.
"""
import pytest
from src.prediction import prediction_service


class TestPredictionService:
    def test_service_is_ready(self):
        ready, msg = prediction_service.is_ready()
        assert ready is True

    def test_prediction_all_four_models(self):
        models = ["Decision Tree", "Random Forest", "Logistic Regression", "Gaussian Naive Bayes"]
        base_payload = {
            "airline": "UA",
            "origin_airport": "SFO",
            "destination_airport": "ORD",
            "month": 6,
            "day": 20,
            "day_of_week": 6,
            "scheduled_departure_hour": 14,
            "distance": 1846,
            "scheduled_time": 260,
        }

        for m_name in models:
            payload = base_payload.copy()
            payload["model_name"] = m_name
            result = prediction_service.predict(payload)
            assert result["success"] is True
            pred = result["prediction"]
            assert pred["class"] in [0, 1]
            assert 0.0 <= pred["delay_probability"] <= 100.0
            assert 0.0 <= pred["ontime_probability"] <= 100.0
            assert pred["model_used"] == m_name
            assert "feature_contributions" in pred
            assert len(pred["feature_contributions"]) > 0

    def test_input_validation_invalid_month(self):
        payload = {
            "airline": "DL",
            "origin_airport": "ATL",
            "destination_airport": "MIA",
            "month": 13,  # Invalid
        }
        res = prediction_service.predict(payload)
        assert res["success"] is False
        assert "month" in res["error"].lower()

    def test_input_validation_invalid_departure_hour(self):
        payload = {
            "airline": "DL",
            "origin_airport": "ATL",
            "destination_airport": "MIA",
            "scheduled_departure_hour": 25,  # Invalid
        }
        res = prediction_service.predict(payload)
        assert res["success"] is False
        assert "hour" in res["error"].lower()

    def test_get_reference_options(self):
        opts = prediction_service.get_reference_options()
        assert len(opts["airlines"]) > 0
        assert len(opts["airports"]) > 0
        assert len(opts["models"]) == 4
