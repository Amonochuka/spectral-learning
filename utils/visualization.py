"""Visualization functions for PCA and SVD results."""


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.manifold import TSNE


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


def plot_learning_curves(pca_model, svd_model):
    """Plot learning curves: cumulative variance explained vs. number of components.
    
    Shows how much variance is retained as we increase the number of components
    from 1 up to the total available (all singular values / eigenvectors).
    
    Parameters
    ----------
    pca_model : PCAFromScratch
        Fitted PCA model.
    svd_model : SVDFromScratch
        Fitted SVD model.
    """
    # Use the full ratio arrays (stored during fit) so the plot shows all components
    pca_ratios = pca_model.explained_variance_ratio_full_
    svd_ratios = svd_model.explained_variance_ratio_full_
    
    # Cumulative sum for each number of components 1..n
    pca_cumsum = np.cumsum(pca_ratios)
    svd_cumsum = np.cumsum(svd_ratios)
    
    n_total = len(pca_ratios)
    
    plt.figure(figsize=(10, 5))
    
    plt.plot(
        range(1, n_total + 1),
        pca_cumsum,
        "bo-",
        label="PCA Cumulative Variance",
        linewidth=2,
    )
    
    plt.plot(
        range(1, n_total + 1),
        svd_cumsum,
        "ro-",
        label="SVD Cumulative Variance",
        linewidth=2,
    )
    
    plt.axhline(y=0.95, color="gray", linestyle="--", alpha=0.5, label="95% Variance Threshold")
    
    plt.xlabel("Number of Components Kept")
    plt.ylabel("Cumulative Variance Explained")
    plt.title("Learning Curves: Variance Explained vs. Number of Components")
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


def plot_tsne(X, y, title="t-SNE Projection", perplexity=30, random_state=42):
    """Plot 2D t‑SE embedding of the original high‑dimensional data.
    
    Parameters
    ----------
    X : numpy array of shape (n_samples, n_features)
        Original data (e.g., the 11 wine measurements).
    y : numpy array of shape (n_samples,)
        Labels to color the points by (e.g., quality scores).
    title : str
        Title of the plot.
    perplexity : float
        t‑SE perplexity parameter (default 30).
    random_state : int
        Random seed for reproducibility.
    """
    # t‑SE is computationally expensive on large datasets;
    # we use a subset if needed.
    n_samples = X.shape[0]
    actual_perplexity = min(perplexity, n_samples - 1)
    
    tsne = TSNE(
        n_components=2,
        perplexity=actual_perplexity,
        random_state=random_state,
        learning_rate="auto",
    )
    
    X_tsne = tsne.fit_transform(X)
    
    plt.figure(figsize=(8, 6))
    scatter = sns.scatterplot(
        x=X_tsne[:, 0],
        y=X_tsne[:, 1],
        hue=y,
        palette="viridis",
        alpha=0.7,
        s=60,
    )
    plt.xlabel("t‑SE Dimension 1")
    plt.ylabel("t‑SE Dimension 2")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()