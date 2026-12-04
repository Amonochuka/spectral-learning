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
        
        self.singular_values_ = s
        
        # Select top k singular values and corresponding vectors
        if self.n_components is not None:
            self.singular_values_ = s[:self.n_components]
            self.components_ = Vt[:self.n_components]  # First k rows of Vt
        else:
            self.components_ = Vt  # All rows of Vt
        
        # Calculate explained variance from singular values
        # variance = singular_value^2 / (n - 1)
        n_samples = X.shape[0]
        self.explained_variance_ = (self.singular_values_ ** 2) / (n_samples - 1)
        
        # Calculate explained variance ratio
        total_variance = np.sum(self.explained_variance_)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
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