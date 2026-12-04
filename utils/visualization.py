"""Visualization functions for PCA and SVD results."""


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def plot_cumulative_variance(pca_model, svd_model):
    """Plot cumulative variance explained by PCA and SVD.
    
    Parameters
    ----------
    pca_model : PCAFromScratch
        Fitted PCA model.
    svd_model : SVDFromScratch
        Fitted SVD model.
    """
    # Compute cumulative variance for PCA
    pca_cumsum = np.cumsum(pca_model.explained_variance_ratio_)
    
    # Compute cumulative variance for SVD
    svd_cumsum = np.cumsum(svd_model.explained_variance_ratio_)
    
    n_components_pca = len(pca_cumsum)
    n_components_svd = len(svd_cumsum)
    
    # Create plot
    plt.figure(figsize=(10, 5))
    
    # Plot PCA cumulative variance
    plt.plot(
        range(1, n_components_pca + 1),
        pca_cumsum,
        "bo-",
        label="PCA Cumulative Variance",
        linewidth=2,
    )
    
    # Plot SVD cumulative variance
    plt.plot(
        range(1, n_components_svd + 1),
        svd_cumsum,
        "ro-",
        label="SVD Cumulative Variance",
        linewidth=2,
    )
    
    # Add horizontal line at 95% variance threshold
    plt.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, label="95% Variance Threshold")
    
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Variance Explained")
    plt.title("PCA vs SVD: Cumulative Variance Explained")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_2d_projection(X_reduced, y, title, figsize=(8, 6)):
    """Create a 2D scatter projection colored by labels.
    
    Parameters
    ----------
    X_reduced : numpy array of shape (n_samples, 2)
        The reduced-dimensional data (2 components).
    y : numpy array of shape (n_samples,)
        Labels to color by.
    title : str
        Plot title.
    figsize : tuple
        Figure size.
    """
    plt.figure(figsize=figsize)
    scatter = sns.scatterplot(
        x=X_reduced[:, 0],
        y=X_reduced[:, 1],
        hue=y,
        palette="viridis",
        alpha=0.7,
        s=60,
    )
    plt.xlabel("Component 1")
    plt.ylabel("Component 2")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()