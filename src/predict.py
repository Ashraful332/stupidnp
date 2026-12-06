"""CLI inference demo for the trained loan-default classifier.

Examples::

    # One prediction from comma-separated values (order shown by --help)
    python3 src/predict.py --values 68000,0.28,735,36,8,18000

    # Interactive prompts, with realistic defaults on every question
    python3 src/predict.py

The script loads the network weights *and* the training-set scaler from the
same ``.npz`` file, so raw user inputs are standardized exactly like the
training data before the forward pass.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data import FEATURE_NAMES, FEATURE_SPECS
from model import load_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "loan_default_model.npz"


def parse_args() -> argparse.Namespace:
    """Read command-line options for inference."""
    parser = argparse.ArgumentParser(
        description=(
            "Predict loan default with the pure-NumPy model. "
            "Without --values, an interactive prompt is shown."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the saved .npz model.",
    )
    parser.add_argument(
        "--values",
        type=str,
        default=None,
        help=(
            "Comma-separated feature values in this order: "
            + ", ".join(FEATURE_NAMES)
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for predicting default (default: 0.5).",
    )
    return parser.parse_args()


def parse_values(text: str, n_features: int) -> np.ndarray:
    """Turn ``"1, 2, 3"`` into a float32 row vector of the expected width.

    Args:
        text: Comma-separated numbers supplied on the command line.
        n_features: Number of values that must be present.

    Returns:
        Array with shape ``(1, n_features)``.
    """
    parts = [part.strip() for part in text.split(",")]
    if len(parts) != n_features:
        raise ValueError(
            f"Expected {n_features} comma-separated values, got {len(parts)}.\n"
            f"Feature order: {', '.join(FEATURE_NAMES)}"
        )

    try:
        values = np.asarray([float(part) for part in parts], dtype=np.float32)
    except ValueError as exc:
        raise ValueError(f"Every value must be a number: {exc}") from exc

    if not np.all(np.isfinite(values)):
        raise ValueError("Values must be finite numbers (not NaN or infinity)")

    return values.reshape(1, -1)


def prompt_float(label: str, default: float) -> float:
    """Ask for one number interactively, falling back to a default.

    Pressing Enter accepts ``default``.  Invalid input re-prompts instead of
    crashing, which makes the demo friendlier.
    """
    while True:
        raw = input(f"{label} [{default:g}]: ").strip()
        if raw == "":
            return float(default)
        try:
            value = float(raw)
        except ValueError:
            print("  Please enter a valid number (or press Enter for default).")
            continue
        if not np.isfinite(value):
            print("  Please enter a finite number.")
            continue
        return value


def collect_interactive_values() -> np.ndarray:
    """Prompt for every feature using the human-readable feature specs."""
    print("Interactive inference demo. Press Enter to accept each default.\n")
    values = [prompt_float(spec.prompt, spec.example) for spec in FEATURE_SPECS]
    return np.asarray(values, dtype=np.float32).reshape(1, -1)


def main() -> None:
    """Load the model, make one prediction, and print a readable result."""
    args = parse_args()

    if not 0.0 < args.threshold < 1.0:
        raise SystemExit("--threshold must be strictly between 0 and 1")

    # Load weights, scaler statistics, feature order, and metadata together.
    try:
        model, scaler, feature_names, metadata = load_model(args.model)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        raise SystemExit(f"Could not load model: {exc}") from exc

    # Warn if the saved model expects a different feature order than this
    # script's human-readable specs; the numeric values would otherwise be
    # interpreted in the wrong columns.
    if feature_names != list(FEATURE_NAMES):
        raise SystemExit(
            "Model feature order does not match this prediction script.\n"
            f"Model:  {feature_names}\n"
            f"Script: {list(FEATURE_NAMES)}"
        )

    print(f"Loaded model: {args.model}")
    test_metrics = metadata.get("test_metrics", {})
    if test_metrics:
        print(
            f"Saved test accuracy: {test_metrics.get('accuracy', 0.0):.4f} | "
            f"trained at epoch {metadata.get('best_epoch', '?')}"
        )

    # ------------------------------------------------------------------
    # 1. Gather raw inputs in the documented column order.
    # ------------------------------------------------------------------
    if args.values is not None:
        try:
            raw_values = parse_values(args.values, len(feature_names))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    else:
        try:
            raw_values = collect_interactive_values()
        except EOFError as exc:
            raise SystemExit(
                "\nNo interactive input available. Use --values instead, e.g.\n"
                "  python3 src/predict.py --values 68000,0.28,735,36,8,18000"
            ) from exc

    # ------------------------------------------------------------------
    # 2. Standardize with training statistics, then run the forward pass.
    # ------------------------------------------------------------------
    scaled_values = scaler.transform(raw_values)
    probability = float(model.predict_proba(scaled_values)[0, 0])
    predicted_class = int(probability >= args.threshold)

    # ------------------------------------------------------------------
    # 3. Print the inputs and the prediction.
    # ------------------------------------------------------------------
    print("\nInput features:")
    for spec, value in zip(FEATURE_SPECS, raw_values.reshape(-1)):
        print(f"  {spec.name:<18} {value:>12,.4f} {spec.unit}")

    label = "DEFAULT (class 1)" if predicted_class == 1 else "REPAY (class 0)"
    print(f"\nDefault probability: {probability:.4f}")
    print(f"Prediction at threshold {args.threshold:.2f}: {label}")


if __name__ == "__main__":
    main()
