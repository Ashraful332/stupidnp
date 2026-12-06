"""Train the two-layer neural network end to end.

Run from the project root:

    python3 src/train.py

The script generates a synthetic loan-default dataset, splits it, standardizes
the features using training statistics, trains with mini-batch gradient descent,
restores the best validation epoch, evaluates once on the test set, and saves
the model and a JSON report.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from data import FEATURE_NAMES, generate_loan_dataset
from metrics import accuracy_score, binary_classification_report
from model import TwoLayerNeuralNetwork, save_model
from preprocessing import StandardScaler, train_val_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "loan_default_model.npz"

# The same fractions are stored in the model metadata so that evaluate.py can
# reproduce the exact train/validation/test split.
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    hidden_size: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    l2: float,
    seed: int,
    patience: int,
    log_every: int,
) -> tuple[TwoLayerNeuralNetwork, dict[str, list[float]], dict[str, Any]]:
    """Fit the network with mini-batch gradient descent.

    One "epoch" is one pass over the training set.  Each epoch:

    1. Shuffle the training row indices.
    2. Visit mini-batches of ``batch_size`` rows.
    3. For every batch, compute gradients and update parameters:

           W1 <- W1 - learning_rate * dW1
           b1 <- b1 - learning_rate * db1
           W2 <- W2 - learning_rate * dW2
           b2 <- b2 - learning_rate * db2

    4. Measure training and validation loss/accuracy.
    5. Remember the epoch with the lowest validation loss.

    If validation loss stops improving for ``patience`` consecutive epochs, the
    loop stops early and the best parameters are restored.  This saves CPU time
    and avoids overfitting.

    Args:
        X_train: Standardized training features.
        y_train: Training labels, shape ``(n_train, 1)``.
        X_val: Standardized validation features.
        y_val: Validation labels.
        hidden_size: Number of ReLU units in the hidden layer.
        epochs: Maximum number of full passes over the training data.
        batch_size: Rows processed per gradient update.
        learning_rate: Gradient-descent step size.
        l2: L2 regularization strength.
        seed: Seed for parameter initialization and batch shuffling.
        patience: Epochs allowed without validation improvement.  Use 0 to
            disable early stopping.
        log_every: Print progress every this many epochs.

    Returns:
        ``(model, history, info)`` where ``history`` stores per-epoch curves
        and ``info`` records the best epoch and whether training stopped early.
    """
    n_samples, n_features = X_train.shape
    model = TwoLayerNeuralNetwork(
        n_features=n_features,
        hidden_size=hidden_size,
        learning_rate=learning_rate,
        l2=l2,
        seed=seed,
    )

    # A dedicated generator shuffles batch order reproducibly.  It is separate
    # from parameter initialization so changing one seed does not affect the
    # other.
    rng = np.random.default_rng(seed + 1)

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, np.ndarray] | None = None
    epochs_without_improvement = 0
    epoch = 0

    for epoch in range(1, epochs + 1):
        # Shuffle row indices, not the feature values themselves.  Indexing
        # each mini-batch creates only a small temporary array, avoiding a full
        # copy of the dataset.
        shuffled_indices = rng.permutation(n_samples)

        for start in range(0, n_samples, batch_size):
            batch_indices = shuffled_indices[start : start + batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            # Backpropagation returns the average gradient for this batch.
            gradients = model.compute_gradients(X_batch, y_batch)

            # Gradient-descent update.  Subtracting the gradient moves the
            # parameters in the direction that lowers the loss.
            model.W1 -= learning_rate * gradients["dW1"]
            model.b1 -= learning_rate * gradients["db1"]
            model.W2 -= learning_rate * gradients["dW2"]
            model.b2 -= learning_rate * gradients["db2"]

        # Evaluate the full training and validation sets once per epoch.
        # These forward passes are cheap for this small dataset and give smooth,
        # comparable curves.
        train_probabilities = model.predict_proba(X_train)
        val_probabilities = model.predict_proba(X_val)

        # Training loss includes L2 because that is the objective being
        # optimized.  Validation loss excludes it so it reflects predictive
        # quality on unseen rows.
        train_loss = model.compute_loss(
            X_train, y_train, include_regularization=True
        )
        val_loss = model.compute_loss(X_val, y_val, include_regularization=False)
        train_accuracy = accuracy_score(y_train, train_probabilities)
        val_accuracy = accuracy_score(y_val, val_probabilities)

        history["epoch"].append(float(epoch))
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        # Keep a copy of the best parameters.  Copying is important because the
        # arrays are updated in place; without copy() every snapshot would
        # point at the same changing data.
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                "W1": model.W1.copy(),
                "b1": model.b1.copy(),
                "W2": model.W2.copy(),
                "b2": model.b2.copy(),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        # Concise progress output: first epoch, periodic checkpoints, and the
        # final epoch.  This avoids thousands of lines on long runs.
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"train loss {train_loss:.4f} acc {train_accuracy:.3f} | "
                f"val loss {val_loss:.4f} acc {val_accuracy:.3f}"
            )

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"Early stopping at epoch {epoch}: validation loss has not "
                f"improved for {patience} epochs."
            )
            break

    # Restore the parameters from the best validation epoch.  This is the model
    # that will be saved and evaluated on the untouched test set.
    if best_state is not None:
        model.W1 = best_state["W1"]
        model.b1 = best_state["b1"]
        model.W2 = best_state["W2"]
        model.b2 = best_state["b2"]

    info = {
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "epochs_run": epoch,
        "early_stopped": epoch < epochs,
    }
    return model, history, info


def parse_args() -> argparse.Namespace:
    """Read command-line options, with sensible CPU-friendly defaults."""
    parser = argparse.ArgumentParser(
        description="Train a pure-NumPy loan-default classifier."
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=5000,
        help="Number of synthetic applicants (default: 5000).",
    )
    parser.add_argument(
        "--data-seed", type=int, default=42, help="Dataset generation seed."
    )
    parser.add_argument(
        "--split-seed", type=int, default=42, help="Train/val/test shuffle seed."
    )
    parser.add_argument(
        "--model-seed", type=int, default=42, help="Weight initialization seed."
    )
    parser.add_argument(
        "--hidden", type=int, default=16, help="Hidden ReLU units (default: 16)."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=300,
        help="Maximum training epochs (default: 300).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Mini-batch size (default: 64).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.05,
        help="Learning rate for gradient descent (default: 0.05).",
    )
    parser.add_argument(
        "--l2",
        type=float,
        default=1e-3,
        help="L2 regularization strength (default: 0.001).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Early-stopping patience in epochs; 0 disables it (default: 50).",
    )
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
        help="Print progress every N epochs (default: 50).",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Where to save the .npz model.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complete generate -> split -> scale -> train -> evaluate flow."""
    args = parse_args()
    if args.log_every <= 0:
        raise SystemExit("--log-every must be a positive integer")
    if args.hidden <= 0:
        raise SystemExit("--hidden must be a positive integer")
    if args.epochs <= 0:
        raise SystemExit("--epochs must be a positive integer")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be a positive integer")
    if args.lr <= 0.0:
        raise SystemExit("--lr must be positive")
    if args.l2 < 0.0:
        raise SystemExit("--l2 cannot be negative")
    if args.patience < 0:
        raise SystemExit("--patience cannot be negative")

    # ------------------------------------------------------------------
    # 1. Generate the self-contained synthetic dataset.
    # ------------------------------------------------------------------
    print(f"Generating {args.samples:,} synthetic loan applicants...")
    X, y = generate_loan_dataset(n_samples=args.samples, seed=args.data_seed)
    print(
        f"Dataset shape: X={X.shape}, y={y.shape} | "
        f"default rate: {float(y.mean()):.1%}"
    )

    # ------------------------------------------------------------------
    # 2. Split before fitting the scaler, then standardize each split.
    # ------------------------------------------------------------------
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = train_val_test_split(
        X,
        y,
        train_fraction=TRAIN_FRACTION,
        val_fraction=VAL_FRACTION,
        seed=args.split_seed,
    )

    # The scaler sees only training rows.  Validation and test rows are
    # transformed with the learned mean/std, exactly like future predictions.
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    print(
        f"Splits: train={X_train.shape[0]:,} | "
        f"validation={X_val.shape[0]:,} | test={X_test.shape[0]:,}"
    )
    print(
        f"Network: {X_train.shape[1]} input -> {args.hidden} hidden (ReLU) -> 1 "
        f"output (sigmoid)"
    )
    print(
        f"Training: batch={args.batch_size}, lr={args.lr}, L2={args.l2}, "
        f"max epochs={args.epochs}"
    )
    print("-" * 78)

    # ------------------------------------------------------------------
    # 3. Train and restore the best validation epoch.
    # ------------------------------------------------------------------
    model, history, info = train_model(
        X_train,
        y_train,
        X_val,
        y_val,
        hidden_size=args.hidden,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        l2=args.l2,
        seed=args.model_seed,
        patience=args.patience,
        log_every=args.log_every,
    )
    print("-" * 78)
    print(
        f"Restored best epoch {info['best_epoch']} "
        f"(validation loss {info['best_val_loss']:.4f}, "
        f"ran {info['epochs_run']} epochs)"
    )

    # ------------------------------------------------------------------
    # 4. Evaluate once on the held-out test set.
    # ------------------------------------------------------------------
    test_probabilities = model.predict_proba(X_test)
    report = binary_classification_report(y_test, test_probabilities, threshold=0.5)
    cm = report["confusion_matrix"]

    print("Test metrics (threshold = 0.50):")
    print(f"  accuracy : {report['accuracy']:.4f}")
    print(f"  precision: {report['precision']:.4f}")
    print(f"  recall   : {report['recall']:.4f}")
    print(f"  F1 score : {report['f1']:.4f}")
    print("  confusion matrix (rows = truth, columns = prediction):")
    print(f"                 pred 0    pred 1")
    print(f"    true 0       {cm['tn']:6d}    {cm['fp']:6d}")
    print(f"    true 1       {cm['fn']:6d}    {cm['tp']:6d}")

    # ------------------------------------------------------------------
    # 5. Save model + human-readable report.
    # ------------------------------------------------------------------
    metadata: dict[str, Any] = {
        "model_type": "two_layer_mlp",
        "dataset": "synthetic_loan_default_v1",
        "feature_names": list(FEATURE_NAMES),
        "n_features": int(X_train.shape[1]),
        "n_samples": args.samples,
        "train_fraction": TRAIN_FRACTION,
        "val_fraction": VAL_FRACTION,
        "hidden_size": args.hidden,
        "learning_rate": args.lr,
        "l2": args.l2,
        "batch_size": args.batch_size,
        "epochs_requested": args.epochs,
        "epochs_run": info["epochs_run"],
        "best_epoch": info["best_epoch"],
        "best_val_loss": info["best_val_loss"],
        "early_stopped": info["early_stopped"],
        "train_size": int(X_train.shape[0]),
        "val_size": int(X_val.shape[0]),
        "test_size": int(X_test.shape[0]),
        "data_seed": args.data_seed,
        "split_seed": args.split_seed,
        "model_seed": args.model_seed,
        "test_metrics": report,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    saved_path = save_model(
        args.model_path,
        model,
        scaler,
        feature_names=list(FEATURE_NAMES),
        metadata=metadata,
    )

    # A sidecar JSON is not required by the model, but it is convenient for
    # inspecting hyperparameters, final metrics, and the full training curves.
    report_path = saved_path.with_suffix(".json")
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {"metadata": metadata, "history": history},
            handle,
            indent=2,
        )

    print(f"Saved model:  {saved_path}")
    print(f"Saved report: {report_path}")
    print(
        "Try a prediction:\n"
        "  python3 src/predict.py --values 68000,0.28,735,36,8,18000\n"
        "Re-evaluate the saved model:\n"
        "  python3 src/evaluate.py"
    )


if __name__ == "__main__":
    main()
