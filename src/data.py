"""Synthetic dataset generation for the loan-default example.

The project is intentionally self-contained: no CSV download and no external
data source are needed.  ``generate_loan_dataset`` creates a realistic-looking
table of loan applicants and a binary label:

    target = 1  ->  the applicant is predicted to default on the loan
    target = 0  ->  the applicant is predicted to repay the loan

Why synthetic data?  It lets us focus on the machine-learning mechanics while
keeping runtime tiny on a CPU-only laptop.  The label is produced by a
non-linear function of the features (with a little random noise), so the
two-layer neural network has something interesting to learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    """Human-readable description of one input column.

    Attributes:
        name: Short machine-friendly column name.
        unit: Measurement unit shown by the prediction CLI.
        description: Plain-English explanation shown by the prediction CLI.
        example: A realistic value used as the interactive-prompt default.
        prompt: Friendly label used by the interactive CLI.
    """

    name: str
    unit: str
    description: str
    example: float
    prompt: str


# The exact column order used everywhere in the project.  Changing this tuple
# would also require changing the feature engineering inside
# ``generate_loan_dataset`` and the saved model.
FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec(
        name="annual_income",
        unit="USD/year",
        description="Gross yearly income before taxes.",
        example=68000.0,
        prompt="Annual income (USD/year)",
    ),
    FeatureSpec(
        name="debt_to_income",
        unit="ratio",
        description="Monthly debt payments divided by monthly income.",
        example=0.28,
        prompt="Debt-to-income ratio (0.0 - 1.0)",
    ),
    FeatureSpec(
        name="credit_score",
        unit="points",
        description="Credit bureau score, typically 300-850.",
        example=735.0,
        prompt="Credit score (300 - 850)",
    ),
    FeatureSpec(
        name="age",
        unit="years",
        description="Applicant age in years.",
        example=36.0,
        prompt="Age (years)",
    ),
    FeatureSpec(
        name="employment_years",
        unit="years",
        description="Years in current job.",
        example=8.0,
        prompt="Years at current job",
    ),
    FeatureSpec(
        name="loan_amount",
        unit="USD",
        description="Requested loan principal.",
        example=18000.0,
        prompt="Loan amount (USD)",
    ),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function, used only inside data generation.

    ``sigmoid(z) = 1 / (1 + exp(-z))`` maps any real number to ``(0, 1)``.
    Splitting on the sign of ``z`` avoids computing ``exp`` of a large positive
    number, which would overflow.
    """
    out = np.empty_like(z, dtype=np.float64)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def generate_loan_dataset(
    n_samples: int = 5000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic binary-classification dataset.

    The generator first samples plausible feature values, then assigns each
    applicant a default probability using a hand-written logistic model.  A
    Bernoulli draw turns that probability into the observed 0/1 label.

    Args:
        n_samples: Number of applicants to generate.
        seed: Seed for NumPy's random generator, making the dataset exactly
            reproducible.

    Returns:
        X: Float32 array of shape ``(n_samples, 6)`` in ``FEATURE_NAMES`` order.
        y: Float32 array of shape ``(n_samples, 1)`` containing 0.0 or 1.0.
    """
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")

    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # 1. Sample realistic raw features.
    # ------------------------------------------------------------------
    # Age is roughly bell-shaped and clipped to the working-age range.
    age = np.clip(rng.normal(loc=40.0, scale=11.0, size=n_samples), 21, 65)

    # Employment length cannot exceed a sensible portion of adult life.
    max_employment = np.minimum(age - 18.0, 40.0)
    employment_years = rng.random(n_samples) * max_employment

    # Income is right-skewed, so a log-normal distribution is a good fit.
    annual_income = rng.lognormal(
        mean=np.log(52000.0), sigma=0.42, size=n_samples
    )
    annual_income = np.clip(annual_income, 18000.0, 160000.0)

    # Debt-to-income ratio: most people are between 0.1 and 0.6.
    debt_to_income = np.clip(
        rng.normal(loc=0.33, scale=0.14, size=n_samples), 0.02, 0.85
    )

    # Credit score is mildly correlated with income plus independent noise.
    credit_score = 560.0 + 0.0032 * annual_income + rng.normal(
        loc=0.0, scale=55.0, size=n_samples
    )
    credit_score = np.clip(credit_score, 480.0, 850.0)

    # Loan amounts are also right-skewed; larger loans are rarer.
    loan_amount = rng.lognormal(
        mean=np.log(14000.0), sigma=0.55, size=n_samples
    )
    loan_amount = np.clip(loan_amount, 1000.0, 60000.0)

    # Stack columns in the documented order.  ``column_stack`` creates one
    # compact float32 array, which keeps memory use tiny.
    X = np.column_stack(
        [
            annual_income,
            debt_to_income,
            credit_score,
            age,
            employment_years,
            loan_amount,
        ]
    ).astype(np.float32)

    # ------------------------------------------------------------------
    # 2. Build the latent "risk score" (logit) with non-linear interactions.
    # ------------------------------------------------------------------
    # Dividing by approximate standard deviations puts every term on a
    # comparable scale, so the coefficients below are easy to reason about.
    z_income = (annual_income - 60000.0) / 30000.0
    z_dti = (debt_to_income - 0.33) / 0.16
    z_credit = (credit_score - 700.0) / 80.0
    z_age = (age - 40.0) / 13.0
    z_employment = (employment_years - 8.0) / 8.0
    z_loan = (loan_amount - 16000.0) / 12000.0

    logit = (
        -0.35
        # Linear effects: lower credit and higher debt increase risk.
        - 1.35 * z_credit
        + 1.45 * z_dti
        - 0.45 * z_income
        + 0.40 * z_loan
        - 0.35 * z_employment
        # A mild non-linear age effect (middle-aged applicants are lowest risk).
        + 0.12 * (z_age**2 - 1.0)
        # Interactions make the boundary non-linear.  A plain logistic
        # regression cannot represent these terms directly:
        #   - high debt + weak credit is extra risky,
        #   - high income + high debt is less scary,
        #   - a large loan with little job tenure is extra risky.
        + 1.00 * np.maximum(z_dti, 0.0) * np.maximum(-z_credit, 0.0)
        - 0.55 * np.maximum(z_income, 0.0) * np.maximum(z_dti, 0.0)
        + 0.35 * np.maximum(z_loan, 0.0) * np.maximum(-z_employment, 0.0)
        # Unobserved factors (e.g. a medical bill) add label noise, which
        # prevents the network from fitting a perfectly separable boundary.
        + 0.20 * rng.normal(loc=0.0, scale=1.0, size=n_samples)
    )

    # Convert the risk score into a probability, then draw a binary label.
    default_probability = _sigmoid(logit)
    y = (rng.random(n_samples) < default_probability).astype(np.float32)

    return X, y.reshape(-1, 1)
