"""Load and preprocess the wine quality dataset."""


import os
import pandas as pd
import numpy as np


FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]


def load_and_preprocess_data(csv_path="data/wine_quality.csv"):
    """Load wine quality dataset and return feature matrix and labels.

    The dataset holds 11 numerical wine measurements plus two label columns:
    ``quality`` (score 3-9) and ``wine_type`` (red/white). Only the 11
    measurements feed the decomposition; the labels are returned separately
    for coloring plots and evaluation.

    Returns
    -------
    X : numpy array of shape (n_samples, n_features)
        Standardized feature matrix (zero mean, unit variance).
    y_quality : numpy array of shape (n_samples,)
        Raw quality scores (3-9).
    wine_type : numpy array of shape (n_samples,)
        Wine type labels ("red" / "white").
    feature_names : list of str
        Names of the feature columns.

    Raises
    ------
    FileNotFoundError
        If the specified CSV file does not exist.
    ValueError
        If the CSV file is missing required columns or contains no valid data.
    """
    # Check that the file exists
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset file not found at: {csv_path}. "
            "Please ensure data/wine_quality.csv is present "
            "or provide the correct path."
        )

    # Load the combined dataset (semicolon-delimited)
    try:
        df = pd.read_csv(csv_path, sep=";")
    except Exception as e:
        raise ValueError(f"Failed to read CSV file: {e}")

    # Remove any rows with missing values
    df = df.dropna()

    # Check that we have data remaining
    if df.empty:
        raise ValueError(
            "No valid data remaining after removing missing values. "
            "The CSV file may contain only missing values."
        )

    # Validate required columns are present
    missing = [c for c in FEATURE_COLUMNS + ["quality", "wine_type"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}. "
            f"Expected columns: {FEATURE_COLUMNS + ['quality', 'wine_type']}"
        )

    # Features = the 11 measurements; labels = quality and wine_type
    X = df[FEATURE_COLUMNS].values.astype(float)
    y_quality = df["quality"].values.astype(float)
    wine_type = df["wine_type"].values

    # Standardize features: zero mean, unit variance
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero
    X = (X - mean) / std

    return X, y_quality, wine_type, FEATURE_COLUMNS