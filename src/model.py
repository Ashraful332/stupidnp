"""A tiny two-layer neural network implemented with nothing but NumPy.

Network shape::

    input (6 features)
        -> linear layer + ReLU       hidden layer (default 16 units)
        -> linear layer + sigmoid    one probability

For a batch of ``m`` samples, the forward pass is:

    Z1 = X  @ W1 + b1            # first linear transformation
    A1 = max(Z1, 0)              # ReLU activation
    Z2 = A1 @ W2 + b2            # second linear transformation
    p  = sigmoid(Z2)             # probability that the label is 1

The loss is binary cross-entropy plus an L2 penalty:

    L = -(1/m) * sum[y*log(p) + (1-y)*log(1-p)] + (lambda/2) * (||W1||^2 + ||W2||^2)

The L2 term discourages huge weights and therefore helps the model generalize.

Everything is vectorized over the batch.  There are no Python loops over
individual samples or features during forward/backward computation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from preprocessing import StandardScaler


class TwoLayerNeuralNetwork:
    """Binary classifier with one ReLU hidden layer and a sigmoid output.

    Parameters are stored as attributes so they are easy to inspect:

    Attributes:
        W1: Hidden weights, shape ``(n_features, hidden_size)``.
        b1: Hidden biases, shape ``(1, hidden_size)``.
        W2: Output weights, shape ``(hidden_size, 1)``.
        b2: Output bias, shape ``(1, 1)``.
        learning_rate: Step size used by mini-batch gradient descent.
        l2: Strength of the L2 regularization penalty.
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 16,
        learning_rate: float = 0.05,
        l2: float = 1e-3,
        seed: int = 42,
    ) -> None:
        if n_features <= 0 or hidden_size <= 0:
            raise ValueError("n_features and hidden_size must be positive")

        self.n_features = int(n_features)
        self.hidden_size = int(hidden_size)
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)

        # He initialization: N(0, sqrt(2 / fan_in)) works well with ReLU
        # because it keeps activation variance from collapsing or exploding.
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(
            loc=0.0,
            scale=np.sqrt(2.0 / self.n_features),
            size=(self.n_features, self.hidden_size),
        ).astype(np.float32)

        # Biases start at zero; symmetry is already broken by the random W1.
        self.b1 = np.zeros((1, self.hidden_size), dtype=np.float32)

        # The sigmoid output layer uses a smaller scale, similar to Xavier
        # initialization, which keeps early output logits near zero.
        self.W2 = rng.normal(
            loc=0.0,
            scale=np.sqrt(1.0 / self.hidden_size),
            size=(self.hidden_size, 1),
        ).astype(np.float32)
        self.b2 = np.zeros((1, 1), dtype=np.float32)

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        """Return ``1 / (1 + exp(-z))`` without overflowing.

        A naive implementation computes ``exp(-z)``.  If ``z`` is very negative,
        ``-z`` is very large and ``exp`` overflows.  Splitting the array by sign
        and using the mathematically equivalent form for negative values keeps
        every exponent bounded.
        """
        out = np.empty_like(z, dtype=np.float32)
        positive = z >= 0
        out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        out[~positive] = exp_z / (1.0 + exp_z)
        return out

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(
        self, X: np.ndarray, cache: bool = False
    ) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
        """Compute predicted default probabilities for every row in ``X``.

        Args:
            X: Feature matrix, shape ``(m, n_features)``.  It must already be
                standardized with the training-set scaler.
            cache: When ``True``, also return the intermediate values needed by
                backpropagation.  Training uses this; inference does not, which
                saves a little memory.

        Returns:
            ``p`` of shape ``(m, 1)`` when ``cache`` is false, otherwise
            ``(p, cache_dict)`` where the dict holds ``Z1``, ``A1``, and ``p``.
        """
        X = np.asarray(X, dtype=np.float32)

        # First linear layer: one matrix multiply for the whole batch.
        Z1 = X @ self.W1 + self.b1

        # ReLU: keep positive activations, replace negative ones with zero.
        A1 = np.maximum(Z1, 0.0)

        # Second linear layer, then squash the score into a probability.
        Z2 = A1 @ self.W2 + self.b2
        probabilities = self._sigmoid(Z2)

        if cache:
            return probabilities, {"Z1": Z1, "A1": A1, "p": probabilities}
        return probabilities

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    def compute_loss(
        self,
        X: np.ndarray,
        y: np.ndarray,
        include_regularization: bool = True,
    ) -> float:
        """Measure how wrong the current predictions are.

        Binary cross-entropy penalizes confident wrong answers heavily:

            BCE = -(1/m) * sum[y*log(p) + (1-y)*log(1-p)]

        Probabilities are clipped to ``[1e-7, 1 - 1e-7]`` before taking the
        logarithm, so ``log(0)`` can never produce ``-inf``.

        Args:
            X: Standardized features, shape ``(m, n_features)``.
            y: True labels, shape ``(m, 1)`` or ``(m,)``.
            include_regularization: If true, add ``(l2/2) * sum(W**2)``.
                Validation loss usually excludes this term because it measures
                predictive quality rather than the training objective.

        Returns:
            A plain Python float, suitable for printing and history tracking.
        """
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        probabilities = self.forward(X)

        epsilon = 1e-7
        p = np.clip(probabilities, epsilon, 1.0 - epsilon)
        data_loss = -np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))

        if include_regularization:
            # Only weights are regularized; biases do not cause overfitting in
            # the same way and are normally left out.
            l2_penalty = 0.5 * self.l2 * (
                np.sum(self.W1 * self.W1) + np.sum(self.W2 * self.W2)
            )
            return float(data_loss + l2_penalty)
        return float(data_loss)

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------
    def compute_gradients(
        self, X: np.ndarray, y: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Compute gradients of the regularized loss for one mini-batch.

        This is ordinary backpropagation, written one matrix operation at a
        time.  For a batch of ``m`` rows:

        1. ``dZ2 = (p - y) / m``
           The derivative of binary cross-entropy combined with sigmoid has
           this pleasantly simple form.
        2. ``dW2 = A1.T @ dZ2 + l2 * W2`` and ``db2 = sum(dZ2)``.
        3. ``dA1 = dZ2 @ W2.T``, then route it through the ReLU derivative:
           ``dZ1 = dA1 * (Z1 > 0)``.
        4. ``dW1 = X.T @ dZ1 + l2 * W1`` and ``db1 = sum(dZ1)``.

        Args:
            X: Standardized features, shape ``(m, n_features)``.
            y: True labels, shape ``(m, 1)`` or ``(m,)``.

        Returns:
            A dictionary with keys ``dW1``, ``db1``, ``dW2``, ``db2``.
        """
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)
        m = X.shape[0]

        # Re-run the forward pass and keep intermediates for the chain rule.
        probabilities, cache = self.forward(X, cache=True)
        Z1 = cache["Z1"]
        A1 = cache["A1"]

        # Gradient of BCE + sigmoid with respect to the output logit Z2.
        dZ2 = (probabilities - y) / m

        # Gradients of the output layer.  The L2 derivative is l2 * W because
        # the penalty is (l2/2) * sum(W^2).
        dW2 = A1.T @ dZ2 + self.l2 * self.W2
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # Push the error backwards through the output weights.
        dA1 = dZ2 @ self.W2.T

        # ReLU derivative: 1 where the pre-activation was positive, else 0.
        dZ1 = dA1 * (Z1 > 0.0)

        # Gradients of the hidden layer, with its own L2 penalty.
        dW1 = X.T @ dZ1 + self.l2 * self.W1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    # ------------------------------------------------------------------
    # Inference helpers
    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return default probabilities, shape ``(m, 1)``."""
        return self.forward(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Return hard 0/1 predictions, shape ``(m,)``.

        A probability at or above ``threshold`` becomes class 1.  Lowering the
        threshold catches more defaults (higher recall) at the cost of more
        false alarms (lower precision).
        """
        probabilities = self.predict_proba(X).reshape(-1)
        return (probabilities >= threshold).astype(np.int32)


def save_model(
    path: str | Path,
    model: TwoLayerNeuralNetwork,
    scaler: StandardScaler,
    feature_names: list[str] | tuple[str, ...],
    metadata: Optional[dict[str, Any]] = None,
) -> Path:
    """Save network weights and scaler statistics into one compressed ``.npz``.

    Everything needed for inference is stored together:

    * ``W1``, ``b1``, ``W2``, ``b2`` -- the learned parameters.
    * ``mean``, ``std`` -- the training-set standardization statistics.
    * ``feature_names`` -- the expected input column order.
    * ``metadata`` -- a JSON string with hyperparameters and test metrics.

    Args:
        path: Destination file.  ``.npz`` is appended if missing.
        model: Trained network.
        scaler: Fitted scaler used before training.
        feature_names: Column names in the same order used during training.
        metadata: Optional JSON-serializable dictionary.

    Returns:
        The final path that was written.
    """
    if scaler.mean_ is None or scaler.std_ is None:
        raise RuntimeError("The scaler must be fitted before saving the model")

    path = Path(path)
    if path.suffix.lower() != ".npz":
        path = path.with_suffix(".npz")
    path.parent.mkdir(parents=True, exist_ok=True)

    # ``metadata`` is stored as a JSON string because ``np.savez`` arrays are
    # more awkward for nested data such as the metrics dictionary.
    metadata_json = json.dumps(metadata or {}, indent=2, sort_keys=True)

    np.savez_compressed(
        path,
        W1=model.W1,
        b1=model.b1,
        W2=model.W2,
        b2=model.b2,
        mean=scaler.mean_,
        std=scaler.std_,
        feature_names=np.asarray(feature_names, dtype=str),
        metadata=np.asarray(metadata_json),
    )
    return path


def load_model(
    path: str | Path,
) -> tuple[TwoLayerNeuralNetwork, StandardScaler, list[str], dict[str, Any]]:
    """Load a model previously written by :func:`save_model`.

    Args:
        path: Path to the ``.npz`` file.

    Returns:
        A tuple ``(model, scaler, feature_names, metadata)``.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: {path}. Run 'python3 src/train.py' first."
        )

    # ``allow_pickle=False`` is safer: it refuses to execute arbitrary pickled
    # objects.  Our file only contains numbers and Unicode strings, so it loads
    # without needing pickle support.
    with np.load(path, allow_pickle=False) as data:
        W1 = np.array(data["W1"], dtype=np.float32)
        b1 = np.array(data["b1"], dtype=np.float32)
        W2 = np.array(data["W2"], dtype=np.float32)
        b2 = np.array(data["b2"], dtype=np.float32)
        mean = np.array(data["mean"], dtype=np.float32)
        std = np.array(data["std"], dtype=np.float32)
        feature_names = [str(name) for name in data["feature_names"]]
        metadata = json.loads(str(data["metadata"].item()))

    # Reconstruct the network shape from the saved weight matrix, then replace
    # the randomly initialized parameters with the saved ones.
    model = TwoLayerNeuralNetwork(
        n_features=W1.shape[0],
        hidden_size=W1.shape[1],
        learning_rate=float(metadata.get("learning_rate", 0.05)),
        l2=float(metadata.get("l2", 0.0)),
        seed=int(metadata.get("model_seed", 42)),
    )
    model.W1 = W1
    model.b1 = b1
    model.W2 = W2
    model.b2 = b2

    scaler = StandardScaler()
    scaler.mean_ = mean
    scaler.std_ = std

    return model, scaler, feature_names, metadata
