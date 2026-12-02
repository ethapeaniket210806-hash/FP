"""
Integration tests for Flask application routes and API endpoints.
"""
import json
import pytest
from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


class TestAppRoutes:
    def test_home_page_renders(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        assert b"AeroPredict" in resp.data

    def test_dashboard_page_renders(self, client):
        resp = client.get("/dashboard")
        assert resp.status_code == 200
        assert b"Dynamic Slicers" in resp.data

    def test_predict_page_renders(self, client):
        resp = client.get("/predict")
        assert resp.status_code == 200
        assert b"Live Flight Delay Inference" in resp.data

    def test_models_page_renders(self, client):
        resp = client.get("/models")
        assert resp.status_code == 200
        assert b"Supervised Classification Model Benchmark" in resp.data

    def test_delay_analysis_page_renders(self, client):
        resp = client.get("/delay-analysis")
        assert resp.status_code == 200
        assert b"Historical Flight Delay Reasons Breakdown" in resp.data

    def test_about_page_renders(self, client):
        resp = client.get("/about")
        assert resp.status_code == 200
        assert b"Academic Methodology" in resp.data


class TestAPIEndpoints:
    def test_dashboard_filters_api(self, client):
        resp = client.get("/api/dashboard/filters")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "airlines" in data
        assert "months" in data
        assert "days_of_week" in data
        assert len(data["airlines"]) > 0

    def test_dashboard_stats_api(self, client):
        resp = client.post("/api/dashboard/stats", json={"airline": "ALL"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert "kpis" in data
        assert "charts" in data
        assert "summary_table" in data
        assert data["kpis"]["total_flights"] > 0

    def test_models_comparison_api(self, client):
        resp = client.get("/api/models/comparison")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert "models" in data["data"]
        assert "best_model_selection" in data["data"]
        assert len(data["data"]["models"]) == 4

    def test_dataset_status_api(self, client):
        resp = client.get("/api/dataset/status")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["is_ready"] is True

    def test_delay_reasons_filters_api(self, client):
        resp = client.get("/api/delay-reasons/filters")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "airlines" in data
        assert len(data["airlines"]) > 0

    def test_delay_reasons_stats_api(self, client):
        resp = client.post("/api/delay-reasons/stats", json={"airline": "ALL"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert "cause_totals" in data
        assert "monthly_traces" in data
        assert "airline_traces" in data
        assert "origin_airport_data" in data
        assert "dest_airport_data" in data
        assert "summary_table" in data

    def test_predict_api_valid(self, client):
        payload = {
            "airline": "DL",
            "model_name": "Random Forest",
            "origin_airport": "ORD",
            "destination_airport": "ATL",
            "month": 7,
            "day": 15,
            "day_of_week": 5,
            "scheduled_departure_hour": 18,
            "distance": 606,
            "scheduled_time": 116,
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert "prediction" in data
        assert data["prediction"]["class"] in [0, 1]
        assert "delay_probability" in data["prediction"]
        assert "feature_contributions" in data["prediction"]

    def test_predict_api_identical_airports(self, client):
        payload = {
            "airline": "DL",
            "origin_airport": "ATL",
            "destination_airport": "ATL",
        }
        resp = client.post("/api/predict", json=payload)
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["success"] is False
        assert "identical" in data["error"].lower()
