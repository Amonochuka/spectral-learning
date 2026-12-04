"""Load and preprocess the wine quality dataset."""


import pandas as pd
import numpy as np


def load_and_preprocess_data(csv_path="data/wine_quality.csv"):
    """Load wine quality dataset and return feature matrix and labels.
    
    Returns:
        X: numpy array of shape (n_samples, n_features) - standardized features
        y: numpy array of shape (n_samples,) - quality labels
        feature_names: list of feature names
    """
    # Try to load the combined dataset; fall back to red wine if not found
    try:
        df = pd.read_csv(csv_path, sep=";")
    except FileNotFoundError:
        # Try red wine dataset as fallback
        df = pd.read_csv("data/winequality-red.csv", sep=";")

    # Remove any rows with missing values
    df = df.dropna()

    # The last column is quality (target); separate it
    X = df.iloc[:, :-1].values.astype(float)
    y = df.iloc[:, -1].values.astype(float)

    # Standardize features: zero mean, unit variance
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1  # Avoid division by zero
    X = (X - mean) / std

    # Convert quality to class labels (discretize into 3 classes)
    # Low (3-4), Medium (5), High (6-8)
    y_discretized = np.digitize(y, bins=[4, 6, 7]) - 1
    y_discretized = y_discretized.astype(int)

    return X, y_discretized, list(df.columns[:-1])