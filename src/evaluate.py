"""Reload a saved model and evaluate it on the same held-out test split.

This is useful after training: it proves the saved weights and scaler statistics
are self-contained and gives a repeatable evaluation command::

    python3 src/evaluate.py

The split is reproduced from the metadata stored inside the model file
(dataset seed, split seed, sample count, and split fractions).  The scaler is
loaded from the ``.npz`` rather than re-fitted, so no information from the test
set can leak into preprocessing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data import generate_loan_dataset
from metrics import binary_classification_report
from model import load_model
from preprocessing import train_val_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "loan_default_model.npz"


def parse_args() -> argparse.Namespace:
    """Read command-line options for evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate a saved pure-NumPy loan-default model."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved .npz model.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for predicting default (default: 0.5).",
    )
    return parser.parse_args()


def main() -> None:
    """Load the model, rebuild the exact test split, and print metrics."""
    args = parse_args()
    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be strictly between 0 and 1")

    # ------------------------------------------------------------------
    # 1. Load everything needed for inference.
    # ------------------------------------------------------------------
    try:
        model, scaler, feature_names, metadata = load_model(args.model)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise SystemExit(f"Could not load model: {exc}") from exc

    required_keys = ("n_samples", "data_seed", "split_seed", "train_fraction")
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise SystemExit(
            "Model metadata is missing split information: " + ", ".join(missing)
        )

    print(f"Loaded model: {args.model}")
    print(
        f"Trained epoch {metadata.get('best_epoch', '?')} | "
        f"hidden units {metadata.get('hidden_size', '?')} | "
        f"features {', '.join(feature_names)}"
    )

    # ------------------------------------------------------------------
    # 2. Regenerate the dataset with the original seed.
    # ------------------------------------------------------------------
    X, y = generate_loan_dataset(
        n_samples=int(metadata["n_samples"]),
        seed=int(metadata["data_seed"]),
    )

    # Reproduce the original split.  Row order is deterministic because both
    # the dataset generator and the split shuffler are seeded.
    (_, _), (_, _), (X_test, y_test) = train_val_test_split(
        X,
        y,
        train_fraction=float(metadata["train_fraction"]),
        val_fraction=float(metadata["val_fraction"]),
        seed=int(metadata["split_seed"]),
    )

    # ------------------------------------------------------------------
    # 3. Standardize with the saved training statistics and evaluate.
    # ------------------------------------------------------------------
    X_test_scaled = scaler.transform(X_test)
    probabilities = model.predict_proba(X_test_scaled)
    report = binary_classification_report(
        y_test, probabilities, threshold=args.threshold
    )
    cm = report["confusion_matrix"]

    print(f"Test rows: {X_test.shape[0]:,} | default rate: {float(y_test.mean()):.1%}")
    print(f"Metrics (threshold = {args.threshold:.2f}):")
    print(f"  accuracy : {report['accuracy']:.4f}")
    print(f"  precision: {report['precision']:.4f}")
    print(f"  recall   : {report['recall']:.4f}")
    print(f"  F1 score : {report['f1']:.4f}")
    print("  confusion matrix (rows = truth, columns = prediction):")
    print(f"                 pred 0    pred 1")
    print(f"    true 0       {cm['tn']:6d}    {cm['fp']:6d}")
    print(f"    true 1       {cm['fn']:6d}    {cm['tp']:6d}")

    # The metrics stored at training time should match exactly.  Showing both
    # makes it easy to notice a corrupted or partially overwritten model file.
    saved_accuracy = metadata.get("test_metrics", {}).get("accuracy")
    if saved_accuracy is not None:
        print(f"Saved accuracy at training time: {saved_accuracy:.4f}")


if __name__ == "__main__":
    main()
