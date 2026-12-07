"""Main script orchestrating the PCA and SVD workflow."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Import project modules
from utils.data_loader import load_and_preprocess_data
from models.pca_model import PCAFromScratch
from models.svd_model import SVDFromScratch
from utils.visualization import (
    plot_cumulative_variance,
    plot_learning_curves,
    plot_2d_projection,
    plot_tsne,
)
from utils.clustering import compute_clustering_metrics


def main():
    """Run the full workflow: load data -> PCA -> SVD -> compare -> visualize."""
    print("=" * 60)
    print("SPECTRAL LEARNING PROJECT")
    print("=" * 60)

    # Step 1: Load and preprocess data
    print("\n[1] Loading wine quality dataset...")
    X, y_quality, wine_type, feature_names = load_and_preprocess_data()

    print(f"   Shape: {X.shape} (samples x features)")
    print(f"   Features: {len(feature_names)}")
    print(f"   Wine types: {{'red': {np.sum(wine_type == 'red')}, "
          f"'white': {np.sum(wine_type == 'white')}}}")

    # Step 2: PCA from scratch
    print("\n[2] Running PCA from scratch...")
    pca = PCAFromScratch(n_components=2)
    X_pca = pca.fit_transform(X)

    print(f"   Explained variance ratio: {np.round(pca.explained_variance_ratio_, 4)}")
    print(f"   Total variance kept: {np.sum(pca.explained_variance_ratio_):.2%}")

    # Step 3: SVD from scratch
    print("\n[3] Running SVD from scratch...")
    svd = SVDFromScratch(n_components=2)
    X_svd = svd.fit_transform(X)

    print(f"   Singular values: {np.round(svd.singular_values_, 2)}")
    print(f"   Total variance kept: {np.sum(svd.explained_variance_ratio_):.2%}")

    # Step 4: Compare PCA vs SVD
    print("\n[4] Comparing PCA vs SVD results...")
    compare_results(pca, svd)

    # Step 5: Clustering evaluation
    print("\n[5] Clustering on reduced dimensions...")
    metrics = compute_clustering_metrics(X_pca, X_svd, y_quality)
    print(f"   PCA clustering silhouette: {metrics['pca_silhouette']:.3f}")
    print(f"   SVD clustering silhouette: {metrics['svd_silhouette']:.3f}")

    # Step 6: Visualizations
    print("\n[6] Generating visualizations...")

    # Cumulative variance plot
    plot_cumulative_variance(pca, svd)

    # Learning curves: variance explained vs. number of components
    plot_learning_curves(pca, svd)

    # 2D projections colored by wine quality
    plot_2d_projection(X_pca, y_quality, "PCA Projection (colored by quality)")
    plot_2d_projection(X_svd, y_quality, "SVD Projection (colored by quality)")

    # 2D projections colored by wine type (red vs white)
    plot_2d_projection(X_pca, wine_type, "PCA Projection (colored by wine type)")
    plot_2d_projection(X_svd, wine_type, "SVD Projection (colored by wine type)")

    # t‑SE embedding of the original high‑dimensional data
    plot_tsne(X, y_quality, "t‑SE Projection (colored by quality)")

    # Side-by-side PCA vs SVD (colored by wine type)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=wine_type, ax=axes[0],
                    palette="Set1", alpha=0.6, s=30)
    axes[0].set_title("PCA Projection")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")

    sns.scatterplot(x=X_svd[:, 0], y=X_svd[:, 1], hue=wine_type, ax=axes[1],
                    palette="Set1", alpha=0.6, s=30)
    axes[1].set_title("SVD Projection")
    axes[1].set_xlabel("SV 1")
    axes[1].set_ylabel("SV 2")

    plt.tight_layout()
    plt.show()

    print("\n" + "=" * 60)
    print("Workflow complete!")
    print("=" * 60)


def compare_results(pca, svd):
    """Compare PCA and SVD variance explained side by side."""
    print(f"   PCA variance kept: {np.sum(pca.explained_variance_ratio_):.2%}")
    print(f"   SVD variance kept: {np.sum(svd.explained_variance_ratio_):.2%}")


if __name__ == "__main__":
    main()
