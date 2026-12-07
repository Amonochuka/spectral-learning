"""Load and preprocess the wine quality dataset."""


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
    """
    # Load the combined dataset (semicolon-delimited)
    df = pd.read_csv(csv_path, sep=";")

    # Remove any rows with missing values
    df = df.dropna()

    # Validate required columns are present
    missing = [c for c in FEATURE_COLUMNS + ["quality", "wine_type"] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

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
