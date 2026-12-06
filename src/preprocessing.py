"""Data-splitting and feature-standardization helpers.

Keeping these operations separate from the model makes the training pipeline
easy to audit.  In particular, the scaler is fitted on the training set only;
the validation and test sets are transformed with those same statistics.  This
prevents "data leakage" (test knowledge sneaking into training).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class StandardScaler:
    """Standardize each feature to zero mean and unit variance.

    For a column with training mean ``mu`` and standard deviation ``sigma``:

        x_scaled = (x - mu) / sigma

    Standardization helps gradient descent because all features then have a
    similar scale.  Without it, a feature measured in tens of thousands (income)
    would dominate one measured in single digits (debt-to-income).

    The class deliberately uses the same public idea as common ML libraries,
    but it is implemented here with plain NumPy.
    """

    def __init__(self) -> None:
        # These are filled in by ``fit``.  ``None`` means "not fitted yet".
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Learn one mean and one standard deviation per feature.

        This method must be called with *training data only*.  Values are
        computed in float64 for numerical stability, then stored as float32 to
        match the rest of the pipeline.

        Args:
            X: Array of shape ``(n_samples, n_features)``.

        Returns:
            ``self``, so calls can be chained: ``StandardScaler().fit(X)``.
        """
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array (n_samples, n_features)")

        self.mean_ = X.mean(axis=0, dtype=np.float64).astype(np.float32)
        self.std_ = X.std(axis=0, dtype=np.float64).astype(np.float32)

        # A constant feature has std == 0.  Replacing it with 1.0 avoids
        # dividing by zero; the transformed column simply becomes all zeros.
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply the learned mean/std to a new array.

        The same fitted statistics must be used for validation, test, and
        prediction data.  Using different statistics would create a mismatch
        with the weights learned during training.
        """
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform()")

        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2:
            raise ValueError("X must be a 2-D array (n_samples, n_features)")
        if X.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected {self.mean_.shape[0]} features, got {X.shape[1]}"
            )

        # Broadcasting subtracts the mean row and divides by the std row for
        # every sample at once -- a single vectorized NumPy operation.
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Convenience method: fit on ``X`` and return its transformed values."""
        return self.fit(X).transform(X)


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_fraction: float = 0.70,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Shuffle once, then split into train / validation / test subsets.

    The validation set is used to monitor generalization and to choose the best
    epoch (early stopping).  The test set is touched only once, at the very end,
    so it gives an honest estimate of performance on unseen data.

    Args:
        X: Feature matrix, shape ``(n_samples, n_features)``.
        y: Labels, shape ``(n_samples, 1)``.
        train_fraction: Fraction of rows assigned to training.
        val_fraction: Fraction assigned to validation.  The remainder becomes
            the test set.
        seed: Random seed for the reproducible shuffle.

    Returns:
        Three ``(X, y)`` pairs in the order train, validation, test.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_samples = X.shape[0]

    if X.shape[0] != y.shape[0]:
        raise ValueError("X and y must contain the same number of rows")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be less than 1")

    # ``permutation`` returns a shuffled list of row indices.  Indexing with it
    # rearranges the whole dataset using fast NumPy indexing.
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    n_train = int(n_samples * train_fraction)
    n_val = int(n_samples * val_fraction)

    train_idx = indices[:n_train]
    val_idx = indices[n_train : n_train + n_val]
    test_idx = indices[n_train + n_val :]

    return (
        (X[train_idx], y[train_idx]),
        (X[val_idx], y[val_idx]),
        (X[test_idx], y[test_idx]),
    )
