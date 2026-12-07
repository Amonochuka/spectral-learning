"""SVD implementation from scratch using NumPy."""


import numpy as np


class SVDFromScratch:
    """Singular Value Decomposition from scratch.
    
    Uses numpy.linalg.svd for matrix decomposition.
    
    Parameters
    ----------
    n_components : int
        Number of singular values/vectors to keep. If None, keeps all components.
    """
    
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None  # Right singular vectors (V^T)
        self.singular_values_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
   
    def fit(self, X):
        """Fit SVD model to the data.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            
        Returns
        -------
        self : object
        """
        # Use numpy.linalg.svd for decomposition
        # U, s, Vt = numpy.linalg.svd(X, full_matrices=False)
        # Note: numpy returns singular values (s), not the full SVD matrices
        # We need Vt (right singular vectors transpose) and singular values (s)
        
        U, s, Vt = np.linalg.svd(X, full_matrices=False)

        n_samples = X.shape[0]

        # Explained variance along each singular vector, computed from ALL
        # singular values: variance_i = s_i^2 / (n - 1)
        full_explained_variance = (s ** 2) / (n_samples - 1)

        # Total variance across all components, so the ratio is measured
        # against the whole dataset, not just the kept components.
        total_variance = np.sum(full_explained_variance)
        full_ratio = full_explained_variance / total_variance

        # Keep the top k components (all of them if n_components is None)
        k = s.shape[0] if self.n_components is None else self.n_components
        self.singular_values_ = s[:k]
        self.components_ = Vt[:k]  # First k rows of Vt
        self.explained_variance_ = full_explained_variance[:k]
        self.explained_variance_ratio_ = full_ratio[:k]
        # Store full versions for learning‑curve plots
        self.explained_variance_ratio_full_ = full_ratio

        return self
    
    def transform(self, X):
        """Transform the data using the selected singular vectors.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            
        Returns
        -------
        X_transformed : numpy array of shape (n_samples, n_components)
        """
        if self.components_ is None:
            raise ValueError("SVD model not fitted yet. Call 'fit' first.")
        
        # Project data onto the singular vectors
        # X_centered = X - mean (we'll center inside the method for consistency)
        X_centered = X - X.mean(axis=0)
        
        # Transform: X_centered @ V^T (where V^T is the first k rows of Vt)
        X_transformed = X_centered @ self.components_.T
        
        return X_transformed
    
    def fit_transform(self, X):
        """Fit the model and transform the data in one step.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            
        Returns
        -------
        X_transformed : numpy array of shape (n_samples, n_components)
        """
        return self.fit(X).transform(X)