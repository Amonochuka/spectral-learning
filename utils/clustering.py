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
    # PCA clustering metrics
    if X_pca.shape[1] >= n_clusters:
        kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_pca = kmeans_pca.fit_predict(X_pca)
        pca_silhouette = silhouette_score(X_pca, labels_pca)
    else:
        pca_silhouette = 0.0
    
    # SVD clustering metrics
    if X_svd.shape[1] >= n_clusters:
        kmeans_svd = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels_svd = kmeans_svd.fit_predict(X_svd)
        svd_silhouette = silhouette_score(X_svd, labels_svd)
    else:
        svd_silhouette = 0.0
    
    return {
        "pca_silhouette": pca_silhouette,
        "svd_silhouette": svd_silhouette,
        "pca_inertia": kmeans_pca.inertia_ if X_pca.shape[1] >= n_clusters else 0,
        "svd_inertia": kmeans_svd.inertia_ if X_svd.shape[1] >= n_clusters else 0,
    }