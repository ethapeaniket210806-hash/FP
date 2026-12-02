"""
Data Preprocessing Pipeline Module.
Implements scikit-learn ColumnTransformer, train/test splitting,
and preprocessor persistence with strict data leakage prevention.
"""
import logging
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config
from src.data_loader import load_clean_dataset
from src.feature_engineering import (
    apply_feature_engineering,
    identify_top_airports,
    get_top_airports,
)

logger = logging.getLogger("DataPreprocessing")


def create_preprocessor_pipeline() -> ColumnTransformer:
    """
    Constructs a ColumnTransformer that:
    - Scales numerical features with median imputation + standard scaling
    - Encodes categorical features with One-Hot encoding handling unknown categories gracefully
    """
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="OTHER")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, config.NUMERICAL_FEATURES),
            ("cat", categorical_transformer, config.CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_train_test_data(
    df: pd.DataFrame = None,
    test_size: float = config.TEST_SIZE,
    random_state: int = config.RANDOM_STATE,
) -> tuple:
    """
    Prepares training and testing matrices:
    1. Loads clean data if not provided
    2. Identifies top airports and applies feature engineering
    3. Splits into train/test using stratified splitting on TARGET_COLUMN
    4. Fits preprocessor strictly on X_train (leak-free)
    5. Saves fitted preprocessor to models/preprocessor.joblib
    6. Returns (X_train_trans, X_test_trans, y_train, y_test, preprocessor, feature_names)
    """
    if df is None:
        df = load_clean_dataset()

    # Step 1: Identify top airports from training dataset
    top_airports = identify_top_airports(df, top_n=config.TOP_AIRPORTS_COUNT)
    df_engineered = apply_feature_engineering(df, top_airports=top_airports)

    # Step 2: Separate features and target
    X = df_engineered[config.ALL_MODEL_FEATURES].copy()
    y = df_engineered[config.TARGET_COLUMN].astype(int).values

    logger.info(f"Feature matrix shape: {X.shape}. Target class 1 proportion: {np.mean(y):.2%}")

    # Step 3: Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(f"Train split: {len(X_train):,} samples. Test split: {len(X_test):,} samples.")

    # Step 4: Fit preprocessor strictly on training data
    preprocessor = create_preprocessor_pipeline()
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    # Step 5: Save fitted preprocessor
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, config.PREPROCESSOR_FILE)
    logger.info(f"Saved fitted preprocessor to {config.PREPROCESSOR_FILE}")

    # Step 6: Extract feature names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = cat_encoder.get_feature_names_out(config.CATEGORICAL_FEATURES).tolist()
    feature_names = config.NUMERICAL_FEATURES + cat_feature_names

    return X_train_transformed, X_test_transformed, y_train, y_test, preprocessor, feature_names
