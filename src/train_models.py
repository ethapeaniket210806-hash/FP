"""
Model Training Module.
Trains all 4 supervised classification models on preprocessed data:
1. Decision Tree Classifier
2. Random Forest Classifier
3. Logistic Regression
4. Gaussian Naive Bayes
Measures genuine training time and persists model artifacts.
"""
import logging
import time
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import config
from src.data_preprocessing import prepare_train_test_data

logger = logging.getLogger("TrainModels")


def get_model_instances(random_state: int = config.RANDOM_STATE) -> dict:
    """
    Instantiates the 4 benchmark classifiers with hyperparameters tailored for
    imbalanced flight delay classification.
    """
    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=14,
            min_samples_split=20,
            min_samples_leaf=8,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=random_state,
        ),
        "Gaussian Naive Bayes": GaussianNB(),
    }
    return models


def train_and_save_all_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    models: dict = None,
) -> dict:
    """
    Trains each classifier on X_train, y_train, records actual training time,
    and saves each model using joblib.
    """
    if models is None:
        models = get_model_instances()

    trained_models = {}
    training_times = {}

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        logger.info(f"Training {name} on {len(X_train):,} samples...")
        start_time = time.time()
        model.fit(X_train, y_train)
        elapsed_time = time.time() - start_time
        elapsed_seconds = round(elapsed_time, 3)

        trained_models[name] = model
        training_times[name] = elapsed_seconds

        # Save model artifact
        filename = config.MODELS_CONFIG[name]["file"]
        model_path = config.MODELS_DIR / filename
        joblib.dump(model, model_path)
        logger.info(f"Saved {name} to {model_path} (Training time: {elapsed_seconds}s)")

    return {
        "models": trained_models,
        "training_times": training_times,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger.info("Starting model training pipeline...")
    X_train, X_test, y_train, y_test, preprocessor, feature_names = prepare_train_test_data()
    results = train_and_save_all_models(X_train, y_train)
    logger.info(f"All 4 models successfully trained: {list(results['training_times'].items())}")
