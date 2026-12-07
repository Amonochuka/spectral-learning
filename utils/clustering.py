"""Clustering utilities for evaluating reduced-dimensional data."""


import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def compute_clustering_metrics(X_pca, X_svd, y, n_clusters=3):
    """Compute clustering evaluation metrics on PCA and SVD reduced data.
    
    Parameters
    ----------
    X_pca : numpy array of shape (n_samples, n_components_pca)
        Data reduced via PCA.
    X_svd : numpy array of shape (n_samples, n_components_svd)
        Data reduced via SVD.
    y : numpy array of shape (n_samples,)
        True labels.
    n_clusters : int, default=3
        Number of clusters for K-means.
        
    Returns
    -------
    dict
        Dictionary with silhouette scores for PCA and SVD.
    """
    # A valid clustering needs at least 2 clusters and no more clusters
    # than samples. This does NOT depend on the number of dimensions.
    result = {}
    for name, X_reduced in (("pca", X_pca), ("svd", X_svd)):
        if n_clusters >= 2 and n_clusters < X_reduced.shape[0]:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_reduced)
            result[f"{name}_silhouette"] = silhouette_score(X_reduced, labels)
            result[f"{name}_inertia"] = kmeans.inertia_
        else:
            result[f"{name}_silhouette"] = 0.0
            result[f"{name}_inertia"] = 0.0

    return result