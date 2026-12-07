"""PCA implementation from scratch using NumPy."""


import numpy as np


class PCAFromScratch:
    """Principal Component Analysis from scratch.
    
    Uses numpy.linalg.eig for eigenvalue decomposition.
    
    Parameters
    ----------
    n_components : int
        Number of principal components to keep. If None, keeps all components.
    """
    
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
    
    def fit(self, X):
        """Fit PCA model to the data.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
        """
        # Store the mean for later transformation
        self.mean_ = X.mean(axis=0)
        
        # Center the data by subtracting the mean
        X_centered = X - self.mean_
        
        # Calculate the covariance matrix
        # Covariance = (1/(n-1)) * X_centered^T @ X_centered
        cov_matrix = np.cov(X_centered, rowvar=False)
        
        # Compute eigenvalues and eigenvectors using numpy.linalg.eig.
        # eig can return tiny imaginary parts for a symmetric covariance
        # matrix, so keep only the real components.
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        eigenvalues = np.real(eigenvalues)
        eigenvectors = np.real(eigenvectors)

        # Sort eigenvalues in descending order and get the indices
        sorted_indices = np.argsort(eigenvalues)[::-1]

        # Sort eigenvectors based on sorted eigenvalues
        sorted_eigenvectors = eigenvectors[:, sorted_indices]
        sorted_eigenvalues = eigenvalues[sorted_indices]

        # Select the top k eigenvectors
        if self.n_components is not None:
            self.components_ = sorted_eigenvectors[:, :self.n_components]
        else:
            self.components_ = sorted_eigenvectors

        # Sort eigenvalues in descending order and get the indices
        sorted_indices = np.argsort(eigenvalues)[::-1]

        # Sort eigenvectors based on sorted eigenvalues
        sorted_eigenvectors = eigenvectors[:, sorted_indices]
        sorted_eigenvalues = eigenvalues[sorted_indices]

        # Select the top k eigenvectors
        if self.n_components is not None:
            self.components_ = sorted_eigenvectors[:, :self.n_components]
        else:
            self.components_ = sorted_eigenvectors

        # Explained variance = kept eigenvalues (one per selected component)
        self.explained_variance_ = sorted_eigenvalues[:self.components_.shape[1]]
        
        # Explained variance ratio = kept eigenvalues / total eigenvalues
        total_variance = np.sum(sorted_eigenvalues)
        self.explained_variance_ratio_ = self.explained_variance_ / total_variance
        
        # Store full ratio for learning‑curve plots (keep all if n_components is None)
        n_total = len(sorted_eigenvalues)
        self.explained_variance_ratio_full_ = sorted_eigenvalues / total_variance

        return self
    
    def transform(self, X):
        """Transform the data using the selected principal components.
        
        Parameters
        ----------
        X : numpy array of shape (n_samples, n_features)
            
        Returns
        -------
        X_transformed : numpy array of shape (n_samples, n_components)
        """
        if self.components_ is None:
            raise ValueError("PCA model not fitted yet. Call 'fit' first.")
        
        # Center the data using the stored mean
        X_centered = X - self.mean_
        
        # Project onto the principal components
        X_transformed = X_centered @ self.components_
        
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