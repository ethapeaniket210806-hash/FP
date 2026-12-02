"""
Flask Web Application for Flight Delay Prediction Using Classification Techniques.
Implements all HTML page routes and REST API endpoints for live prediction,
Power BI-style dynamic filtering dashboard, and historical delay reasons analysis.
"""
import logging
import os
import sys
from pathlib import Path
from flask import Flask, jsonify, render_template, request

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.chart_service import chart_service
from src.data_loader import validate_dataset_files
from src.delay_reasons_service import delay_reasons_service
from src.evaluate_models import load_evaluation_results
from src.prediction import prediction_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("FlaskServer")

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = "flight-delay-prediction-secret-key-2025"
app.config["JSON_SORT_KEYS"] = False


# ==============================================================================
# Custom Template Filters & Context Processors
# ==============================================================================

@app.template_filter("format_number")
def format_number_filter(val):
    """Formats numbers with comma separators for clean UI presentation."""
    try:
        return f"{int(val):,}"
    except (ValueError, TypeError):
        return str(val) if val is not None else "0"


@app.context_processor
def inject_theme():
    """Injects aviation dark-forest-neon theme colors across all templates."""
    return {"theme": config.THEME_COLORS}


# ==============================================================================
# HTML Page Routes (6 Distinct Application Pages)
# ==============================================================================

@app.route("/")
@app.route("/home")
def home():
    """Renders the Home / Landing page."""
    dataset_status = validate_dataset_files()
    evaluation = load_evaluation_results()
    best_model = evaluation.get("best_model_selection", {})
    return render_template(
        "index.html",
        active_page="home",
        dataset_status=dataset_status,
        best_model=best_model,
    )


@app.route("/dashboard")
def dashboard():
    """Renders the Power BI-style interactive analytics dashboard."""
    dataset_status = validate_dataset_files()
    filters = chart_service.get_filter_options()
    return render_template(
        "dashboard.html",
        active_page="dashboard",
        dataset_status=dataset_status,
        filters=filters,
    )


@app.route("/predict")
def predict_page():
    """Renders the live Flight Delay Prediction interface."""
    dataset_status = validate_dataset_files()
    options = prediction_service.get_reference_options()
    is_ready, ready_msg = prediction_service.is_ready()
    return render_template(
        "prediction.html",
        active_page="predict",
        dataset_status=dataset_status,
        options=options,
        is_ready=is_ready,
        ready_msg=ready_msg,
    )


@app.route("/models")
def models_page():
    """Renders the 4-algorithm benchmark comparison page."""
    dataset_status = validate_dataset_files()
    evaluation = load_evaluation_results()
    return render_template(
        "models.html",
        active_page="models",
        dataset_status=dataset_status,
        evaluation=evaluation,
    )


@app.route("/delay-analysis")
@app.route("/delay-reasons")
def delay_analysis():
    """Renders the Historical Flight Delay Reasons Analysis page."""
    dataset_status = validate_dataset_files()
    filters = delay_reasons_service.get_filter_options()
    return render_template(
        "delay_analysis.html",
        active_page="delay_reasons",
        dataset_status=dataset_status,
        filters=filters,
        data_available=delay_reasons_service.data_available,
        row_count=delay_reasons_service.row_count,
    )


@app.route("/about")
def about():
    """Renders the comprehensive project overview, architecture and methodology."""
    dataset_status = validate_dataset_files()
    evaluation = load_evaluation_results()
    return render_template(
        "about.html",
        active_page="about",
        dataset_status=dataset_status,
        evaluation=evaluation,
    )


# ==============================================================================
# REST API Endpoints (Dynamic JSON Services)
# ==============================================================================

@app.route("/api/dashboard/filters", methods=["GET"])
def api_dashboard_filters():
    """Returns dynamic filter options for dashboard dropdowns."""
    return jsonify(chart_service.get_filter_options())


@app.route("/api/dashboard/stats", methods=["POST"])
def api_dashboard_stats():
    """
    Accepts filter payload and returns recalculated KPIs, 8 Plotly charts,
    and carrier performance table under active filters.
    """
    filters = request.get_json() or {}
    try:
        data = chart_service.get_dashboard_data(filters)
        return jsonify(data)
    except Exception as e:
        logger.error(f"Error computing dashboard data: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Executes real-time inference on flight parameters using the selected algorithm.
    """
    try:
        payload = request.get_json()
        if not payload:
            return jsonify({"success": False, "error": "Missing JSON request body."}), 400

        result = prediction_service.predict(payload)
        status_code = 200 if result.get("success") else 400
        return jsonify(result), status_code
    except Exception as e:
        logger.error(f"Prediction exception: {e}")
        return jsonify({"success": False, "error": f"Internal prediction failure: {str(e)}"}), 500


@app.route("/api/reference/options", methods=["GET"])
def api_reference_options():
    """Returns autocomplete catalogs for airlines, airports, and models."""
    return jsonify(prediction_service.get_reference_options())


@app.route("/api/models/comparison", methods=["GET"])
def api_models_comparison():
    """Returns evaluation metrics, ROC curves, and confusion matrices for all 4 models."""
    try:
        evaluation = load_evaluation_results()
        if not evaluation:
            return jsonify({"success": False, "error": "No model metrics found. Train models first."}), 404
        return jsonify({"success": True, "data": evaluation})
    except Exception as e:
        logger.error(f"Error loading model comparison: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/dataset/status", methods=["GET"])
def api_dataset_status():
    """Returns live dataset integrity status."""
    return jsonify(validate_dataset_files())


@app.route("/api/delay-reasons/filters", methods=["GET"])
def api_delay_reasons_filters():
    """Returns filter options for the delay reasons analysis."""
    return jsonify(delay_reasons_service.get_filter_options())


@app.route("/api/delay-reasons/stats", methods=["POST"])
def api_delay_reasons_stats():
    """Computes all 7 historical delay cause charts and summary tables for active filters."""
    filters = request.get_json() or {}
    try:
        data = delay_reasons_service.get_reasons_data(filters)
        return jsonify(data)
    except Exception as e:
        logger.error(f"Error computing delay reasons: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


# ==============================================================================
# Error Handlers
# ==============================================================================

@app.errorhandler(404)
def page_not_found(e):
    return render_template(
        "base.html",
        error_title="404 - Page Not Found",
        error_msg="The requested aviation analytics page could not be located.",
    ), 404


@app.errorhandler(500)
def internal_error(e):
    return render_template(
        "base.html",
        error_title="500 - Server Error",
        error_msg="An unexpected internal server error occurred while processing flight data.",
    ), 500


if __name__ == "__main__":
    logger.info(f"Starting Flask server on http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(host=config.FLASK_HOST, port=config.FLASK_PORT, debug=config.DEBUG)
