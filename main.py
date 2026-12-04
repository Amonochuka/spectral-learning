"""Main script orchestrating the PCA and SVD workflow."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Import project modules
from utils.data_loader import load_and_preprocess_data
from models.pca_model import PCAFromScratch
from models.svd_model import SVDFromScratch
from utils.visualization import plot_cumulative_variance, plot_2d_projection
from utils.clustering import compute_clustering_metrics


def main():
    """Run the full workflow: load data → PCA → SVD → compare → visualize."""
    print("=" * 60)
    print("SPECTRAL LEARNING PROJECT")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n[1] Loading wine quality dataset...")
    X, y, feature_names = load_and_preprocess_data()

    print(f"   Shape: {X.shape} (samples × features)")
    print(f"   Features: {len(feature_names)}")

    # Step 2: PCA from scratch
    print("\n[2] Running PCA from scratch...")
    pca = PCAFromScratch(n_components=2)
    X_pca = pca.fit_transform(X)

    print(f"   Explained variance ratio: {pca.explained_variance_ratio_}")
    print(f"   Total variance kept: {np.sum(pca.explained_variance_ratio_):.2%}")

    # Step 3: SVD from scratch
    print("\n[3] Running SVD from scratch...")
    svd = SVDFromScratch(n_components=2)
    X_svd = svd.fit_transform(X)

    print(f"   Singular values: {np.round(svd.singular_values_, 2)}")
    print(f"   Total variance kept: {np.sum(svd.explained_variance_ratio_):.2%}")

    # Step 4: Compare PCA vs SVD
    print("\n[4] Comparing PCA vs SVD results...")
    compare_results(X_pca, X_svd, y)

    # Step 5: Clustering evaluation
    print("\n[5] Clustering on reduced dimensions...")
    clustering_metrics = compute_clustering_metrics(X_pca, X_svd, y)
    print(f"   PCA clustering silhouette: {clustering_metrics['pca_silhouette']:.3f}")
    print(f"   SVD clustering silhouette: {clustering_metrics['svd_silhouette']:.3f}")

    # Step 6: Visualizations
    print("\n[6] Generating visualizations...")

    # Cumulative variance plot
    plot_cumulative_variance(pca, svd)

    # 2D projections colored by quality
    plot_2d_projection(X_pca, y, "PCA Projection")
    plot_2d_projection(X_svd, y, "SVD Projection")

    # Scatter plots comparing PCA vs SVD
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=y, ax=axes[0],
                    palette="viridis", alpha=0.7)
    axes[0].set_title("PCA Projection")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")

    sns.scatterplot(x=X_svd[:, 0], y=X_svd[:, 1], hue=y, ax=axes[1],
                    palette="viridis", alpha=0.7)
    axes[1].set_title("SVD Projection")
    axes[1].set_xlabel("SV 1")
    axes[1].set_ylabel("SV 2")

    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("Workflow complete!")
    print("=" * 60)


def compare_results(X_pca, X_svd, y):
    """Compare PCA and SVD results side by side."""
    # Compute variance explained
    pca_variance = np.sum(pca.explained_variance_ratio_) if 'pca' in dir() else 0
    svd_variance = np.sum(svd.explained_variance_ratio_) if 'svd' in dir() else 0

    print(f"   PCA variance kept: {pca_variance:.2%}")
    print(f"   SVD variance kept: {svd_variance:.2%}")

    # Simple comparison: look at scatter plot patterns
    # (handled in visualization step)


if __name__ == "__main__":
    main()