# Progress Log - Spectral Learning Project

## Project Overview
Exploring spectral methods (PCA and SVD) for dimensionality reduction on the Wine Quality dataset. Goal: simplify high-dimensional data while retaining meaningful patterns, implementing algorithms from scratch using NumPy.

## What's Been Completed (Skeleton Phase)

### Project Structure Created
```
spectral-learning/
├── data/              # Will contain wine_quality.csv
├── models/
│   ├── pca_model.py
│   ├── svd_model.py
│   └── __init__.py
├── utils/
│   ├── data_loader.py
│   ├── visualization.py
│   ├── clustering.py
│   └── __init__.py
├── main.py
├── requirements.txt
├── README.md
└── progress.md  # This file
```

### Files Created & Their Purposes

**1. `main.py`** - Main workflow orchestrator
- Loads and preprocesses data
- Runs PCA and SVD implementations
- Compares results (variance explained, clustering)
- Generates all visualizations
- Entry point: `python main.py`

**2. `models/pca_model.py`** - PCA from scratch
- Implements mean centering
- Calculates covariance matrix
- Uses `numpy.linalg.eig` for eigenvalue decomposition
- Sorts eigenvalues in descending order
- Selects top k eigenvectors (principal components)
- Transforms data to lower dimensions
- Calculates explained variance ratio

**3. `models/svd_model.py`** - SVD from scratch
- Uses `numpy.linalg.svd` for matrix decomposition
- Decomposes into U, S, V^T components
- Keeps top k singular values and vectors
- Projects data onto reduced dimensions
- Calculates explained variance from singular values

**4. `utils/data_loader.py`** - Data loading & preprocessing
- Loads wine quality CSV (semicolon-delimited)
- Standardizes features (zero mean, unit variance)
- Converts quality scores to class labels (Low/Medium/High)
- Handles missing values

**5. `utils/visualization.py`** - Plotting functions
- `plot_cumulative_variance()` - Shows how much variance is retained as components are added
- `plot_2d_projection()` - 2D scatter plots colored by wine quality/class
- Compares PCA vs SVD visualization side-by-side

**6. `utils/clustering.py`** - Clustering evaluation
- Runs K-means on reduced-dimensional data
- Calculates silhouette scores (cluster separability)
- Compares PCA vs SVD clustering quality
- Reports inertia (within-cluster sum of squares)

**7. `requirements.txt`** - Project dependencies
```
numpy>=1.21.0
scikit-learn>=1.0.0  # K-means only
matplotlib>=3.4.0
seaborn>=0.11.0
pandas>=1.3.0
```

**8. `README.md`** - Project documentation
- Project overview in simple terms
- Dataset description (Wine Quality)
- Learning goals
- Project structure
- Requirements list

**9. `progress.md`** - This progress log
- Tracks what's been completed
- Documents decisions and explanations
- Serves as reference for continuing work

## Key Concepts Explained Simply

### PCA (Principal Component Analysis)
- **Analogy**: Finding the best angle to take a group photo
- **What it does**: Finds the directions of maximum variance in data
- **From-scratch implementation**: 
  1. Subtract mean from each feature
  2. Calculate covariance matrix (how features vary together)
  3. Find eigenvectors of covariance matrix (these are the principal components)
  4. Sort eigenvectors by eigenvalues (variance they explain)
  5. Keep top k eigenvectors
  6. Project data onto those eigenvectors

### SVD (Singular Value Decomposition)
- **Analogy**: Breaking a music track into layers (melody, vocals, noise)
- **What it does**: Matrix factorization that reveals importance layers
- **From-scratch implementation**: Uses `numpy.linalg.svd` to get singular values/vectors, keeps top k

### Why Reduce Dimensions?
1. **Easy visualization**: Plot 2 things instead of 12 on paper
2. **Find patterns**: Maybe "good quality" wines group together in 2D
3. **Faster processing**: Computers work faster with fewer dimensions
4. **Remove noise**: Ignore confusing/unclear stuff

### What "From Scratch" Means
- ✅ You write the algorithm logic (mean centering, covariance, component selection)
- ✅ You can use NumPy's eigenvalue/SVD decomposition as building blocks
- ❌ You cannot use pre-built PCA/SVD classes from scikit-learn
- The goal: understand *why* these work, not just calling `sklearn.decomposition.PCA`

## What's Left to Do

### Immediate Next Steps
1. **Add dataset**: Download Wine Quality CSV and save as `data/wine_quality.csv`
2. **Test run**: Run `python main.py` to see PCA/SVD in action
3. **Review results**: Check variance explained, clustering scores, visualizations

### Potential Extensions
- Experiment with different `n_components` values
- Add t-SNE or UMAP for non-linear reduction
- Try different clustering algorithms
- Add more detailed error handling
- Create more sophisticated visualizations

### Dataset Source
- UCI Wine Quality Dataset
- Two files: `winequality-red.csv` and `winequality-white.csv`
- Can combine both or use one
- Features: fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free SO2, total SO2, density, pH, sulphates, alcohol, quality (score 3-9)

## Commit History
- Initial skeleton committed with all framework files
- All Python modules implemented from scratch (no sklearn PCA/SVD)
- Dependencies documented in requirements.txt
- Project structure ready for dataset addition

## Notes
- Project emphasizes understanding mechanics over using black-box implementations
- All PCA/SVD logic implemented using NumPy only (as permitted by project guidelines)
- scikit-learn allowed only for K-means clustering and evaluation metrics
- Matplotlib & Seaborn for all visualizations