# Spectral Learning Project

This project explores **spectral methods** (PCA and SVD) for dimensionality reduction. The goal is to simplify high-dimensional data while keeping the most important patterns.

## What This Does

- Takes a dataset with many features (e.g., 12 wine measurements)
- Finds the 2 or 3 most important "views" of the data
- Makes it easy to visualize and find patterns
- Implements PCA and SVD from scratch (using NumPy only)

## Dataset

Wine Quality dataset - red and white wine features about acidity, sugar, pH, alcohol, etc.

## Project Structure

```
spectral-learning/
├── data/              # Contains wine_quality.csv
├── models/            # PCA and SVD implementations
├── utils/             # Helper scripts
├── main.py            # Main workflow orchestrator
├── requirements.txt   # Dependencies
└── README.md          # This file
```

## Learning Goals

1. Understand how PCA finds the best "viewing angle" for data
2. Understand how SVD breaks data into importance layers
3. Learn to reduce dimensions from 12 → 2 or 3 while keeping the meaningful patterns
4. Compare PCA vs SVD results
   - Note: PCA and SVD on mean‑centered data recover the same principal directions, so their cumulative‑variance plots overlap almost exactly (both report identical variance ratios for the same k).
5. Visualize whether wine types group together in reduced dimensions

## Requirements

- Python 3.8+
- NumPy (for matrix math)
- scikit-learn (K-means clustering only)
- matplotlib & seaborn (visualizations)
- pandas (data loading)

## How to run

```bash
# 1. Clone the repo and install dependencies:
#   pip install numpy scikit-learn matplotlib seaborn pandas

# 2. Ensure the dataset is in place:
#   The file data/wine_quality.csv should contain the combined red/white wine data
#   (or run the script once to generate it from the zip).

# 3. Run the main script:
#   python main.py

# 4. View the output:
#   - Terminal: variance explained, silhouette scores, clustering metrics
#   - Plots: cumulative variance, 2D projections, t‑SE embedding (saved to PNGs
#     if running in a headless environment; add plt.savefig() calls to
#     utils/visualization.py if you want automatic file output).
```