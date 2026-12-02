"""
Model Evaluation and Benchmark Module.
Computes comprehensive academic performance metrics on held-out test data:
Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrices, ROC Curves.
Selects the best model with empirical justification and persists metrics.
"""
import json
import logging
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

import config

logger = logging.getLogger("EvaluateModels")


def evaluate_all_models(
    models: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    training_times: dict,
    feature_names: list[str] = None,
) -> dict:
    """
    Evaluates all trained classifiers against identical test data.
    """
    metrics_summary = {}
    detailed_results = {}

    for name, model in models.items():
        logger.info(f"Evaluating {name} on {len(y_test):,} test samples...")

        # Predictions
        y_pred = model.predict(X_test)

        # Probabilities
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            try:
                auc = float(roc_auc_score(y_test, y_proba))
                fpr, tpr, _ = roc_curve(y_test, y_proba)
                # Sample 50 points evenly along ROC curve for lightweight plotting
                indices = np.linspace(0, len(fpr) - 1, 50, dtype=int)
                roc_curve_data = {
                    "fpr": [round(float(fpr[i]), 4) for i in indices],
                    "tpr": [round(float(tpr[i]), 4) for i in indices],
                }
            except Exception as e:
                logger.warning(f"ROC-AUC calculation failed for {name}: {e}")
                auc = 0.5
                roc_curve_data = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}
        else:
            y_proba = y_pred.astype(float)
            auc = float(roc_auc_score(y_test, y_proba))
            roc_curve_data = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred, zero_division=0))
        rec = float(recall_score(y_test, y_pred, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, zero_division=0))
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

        # Feature importances / coefficients if applicable
        feature_importance_list = []
        if feature_names:
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
                top_indices = np.argsort(importances)[::-1][:15]
                feature_importance_list = [
                    {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
                    for i in top_indices
                ]
            elif hasattr(model, "coef_"):
                coeffs = np.abs(model.coef_[0])
                top_indices = np.argsort(coeffs)[::-1][:15]
                feature_importance_list = [
                    {"feature": feature_names[i], "importance": round(float(coeffs[i]), 4)}
                    for i in top_indices
                ]

        metrics_summary[name] = {
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4),
            "training_time_seconds": training_times.get(name, 0.0),
        }

        detailed_results[name] = {
            "metrics": metrics_summary[name],
            "confusion_matrix": {
                "matrix": [[tn, fp], [fn, tp]],
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
            },
            "roc_curve": roc_curve_data,
            "top_features": feature_importance_list,
            "description": config.MODELS_CONFIG.get(name, {}).get("description", ""),
        }

    # Best Model Selection based on ROC-AUC
    best_model_name = max(metrics_summary.keys(), key=lambda m: metrics_summary[m]["roc_auc"])
    best_auc = metrics_summary[best_model_name]["roc_auc"]
    best_f1 = metrics_summary[best_model_name]["f1_score"]

    best_model_selection = {
        "best_model_name": best_model_name,
        "criterion": "ROC-AUC (Area Under the Receiver Operating Characteristic Curve)",
        "roc_auc": best_auc,
        "f1_score": best_f1,
        "justification": (
            f"{best_model_name} achieved the superior ROC-AUC score of {best_auc:.4f} on the held-out test partition. "
            f"In commercial flight delay forecasting, severe class imbalance (~18% delayed vs ~82% on-time) renders raw accuracy "
            f"misleading. ROC-AUC evaluates discrimination power across all operational classification thresholds, making "
            f"{best_model_name} the most reliable classifier for aviation operations."
        ),
    }

    final_payload = {
        "success": True,
        "test_sample_count": len(y_test),
        "test_delayed_count": int(np.sum(y_test)),
        "test_delayed_ratio": round(float(np.mean(y_test)), 4),
        "metrics_summary": metrics_summary,
        "models": detailed_results,
        "best_model_selection": best_model_selection,
    }

    # Persist metrics to JSON
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2)

    with open(config.METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump({
            "best_model_name": best_model_name,
            "best_auc": best_auc,
            "test_samples": len(y_test),
            "features_count": len(feature_names) if feature_names else 0,
        }, f, indent=2)

    logger.info(f"Saved evaluation metrics to {config.METRICS_FILE}")
    logger.info(f"Best model selected: {best_model_name} (ROC-AUC: {best_auc:.4f})")

    return final_payload


def load_evaluation_results() -> dict:
    """
    Loads saved evaluation metrics from JSON file.
    """
    if config.METRICS_FILE.exists():
        try:
            with open(config.METRICS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading {config.METRICS_FILE}: {e}")
    return {}
