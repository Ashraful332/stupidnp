# Pure-NumPy Loan Default Classifier

A small, fast, dependency-free machine-learning project that learns to predict
whether a loan applicant is likely to **default**. The model is a **2-layer
neural network** (one ReLU hidden layer, one sigmoid output) written from
scratch with **NumPy and Python's standard library only**. It trains with
**mini-batch gradient descent**, uses **L2 regularization**, and includes
standardization, a train/validation/test split, early stopping, evaluation
metrics, model save/load, and a CLI prediction demo.

No scikit-learn, pandas, matplotlib, SciPy, PyTorch, or TensorFlow.

---

## 1. What the model learns

Each applicant is described by six numeric features:

| Feature | Meaning | Typical unit |
|---|---|---|
| `annual_income` | Gross yearly income | USD/year |
| `debt_to_income` | Monthly debt payments / monthly income | ratio |
| `credit_score` | Credit bureau score | points |
| `age` | Applicant age | years |
| `employment_years` | Time in current job | years |
| `loan_amount` | Requested loan principal | USD |

The target is binary:

- `1` = the applicant is expected to **default**
- `0` = the applicant is expected to **repay**

The project generates a self-contained synthetic dataset of realistic-looking
applicants. The label is created from a hand-written risk formula containing
**non-linear interactions** (for example, high debt is especially risky when
the credit score is low). The network has to discover those patterns from data.

The network architecture is:

```text
6 input features
      │
      ▼
linear layer  Z1 = X @ W1 + b1        (6 × 16 weights)
      │
      ▼
ReLU activation  A1 = max(Z1, 0)
      │
      ▼
linear layer  Z2 = A1 @ W2 + b2       (16 × 1 weights)
      │
      ▼
sigmoid  p = 1 / (1 + exp(-Z2))       probability of default
```

This is intentionally small: about 130 learned parameters. It trains in about
1–2 seconds on a low-end CPU and the saved model is only a few kilobytes.

---

## 2. Hardware and environment setup

### Target machine

- Intel Core i3 (6th gen) or similar
- 8 GB RAM
- No GPU required
- Python 3.12 (3.10+ should also work)

### Using the existing virtual environment

The repository already contains a `venv/`. Activate it and check NumPy:

```bash
source venv/bin/activate
python3 -c "import numpy; print(numpy.__version__)"
```

Then run training directly:

```bash
python3 src/train.py
```

If you prefer not to activate the environment, call its interpreter directly:

```bash
./venv/bin/python3 src/train.py
```

### Creating the environment from scratch (only NumPy is needed)

```bash
python3 -m venv venv
source venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
```

`requirements.txt` contains exactly one third-party package:

```text
numpy>=1.26
```

Everything else (`argparse`, `csv`-style parsing, `json`, `pathlib`, `math`,
`datetime`, `dataclasses`) comes from the Python standard library.

---

## 3. How to run training, evaluation, and predictions

### Train

```bash
python3 src/train.py
```

This runs the complete pipeline out of the box:

1. Generate 5,000 synthetic applicants.
2. Split them 70% train / 15% validation / 15% test.
3. Fit the feature scaler on the training split only.
4. Train the 2-layer network with mini-batch gradient descent.
5. Restore the epoch with the best validation loss.
6. Evaluate once on the untouched test set.
7. Save `models/loan_default_model.npz` and a JSON report.

Example output:

```text
Generating 5,000 synthetic loan applicants...
Dataset shape: X=(5000, 6), y=(5000, 1) | default rate: 36.2%
Splits: train=3,500 | validation=750 | test=750
Network: 6 input -> 16 hidden (ReLU) -> 1 output (sigmoid)
Training: batch=64, lr=0.05, L2=0.001, max epochs=300
------------------------------------------------------------------------------
Epoch    1/300 | train loss 0.5420 acc 0.746 | val loss 0.5351 acc 0.743
Epoch   50/300 | train loss 0.4182 acc 0.802 | val loss 0.4095 acc 0.804
Early stopping at epoch 95: validation loss has not improved for 50 epochs.
------------------------------------------------------------------------------
Restored best epoch 45 (validation loss 0.4091, ran 95 epochs)
Test metrics (threshold = 0.50):
  accuracy : 0.8200
  precision: 0.8276
  recall   : 0.6690
  F1 score : 0.7399
  confusion matrix (rows = truth, columns = prediction):
                 pred 0    pred 1
    true 0          423        40
    true 1           95       192
Saved model:  /.../models/loan_default_model.npz
Saved report: /.../models/loan_default_model.json
```

The exact numbers can vary slightly if you change the seeds or hyperparameters.

### Re-evaluate the saved model

```bash
python3 src/evaluate.py
```

This reloads the `.npz`, regenerates the same dataset with the saved seed,
reproduces the exact test split, applies the saved scaler, and prints the same
metrics. It is a useful check that the model file is self-contained.

Try a different decision threshold:

```bash
python3 src/evaluate.py --threshold 0.35
```

A lower threshold flags more applicants as risky, usually increasing **recall**
while decreasing **precision**.

### Predict one applicant

Pass the six values in the documented order:

```bash
python3 src/predict.py --values 68000,0.28,735,36,8,18000
```

Example output:

```text
Loaded model: /.../models/loan_default_model.npz
Saved test accuracy: 0.8200 | trained at epoch 45

Input features:
  annual_income       68,000.0000 USD/year
  debt_to_income           0.2800 ratio
  credit_score           735.0000 points
  age                     36.0000 years
  employment_years         8.0000 years
  loan_amount         18,000.0000 USD

Default probability: 0.1626
Prediction at threshold 0.50: REPAY (class 0)
```

Run without `--values` for an interactive demo with realistic defaults:

```bash
python3 src/predict.py
```

Adjust the cutoff:

```bash
python3 src/predict.py --values 28000,0.72,540,24,1,35000 --threshold 0.4
```

Use a different saved model:

```bash
python3 src/predict.py --model models/my_model.npz --values 60000,0.3,700,40,10,20000
```

### Tune the training run

All options have CPU-friendly defaults:

```bash
python3 src/train.py \
  --samples 5000 \
  --hidden 16 \
  --epochs 300 \
  --batch-size 64 \
  --lr 0.05 \
  --l2 0.001 \
  --patience 50 \
  --log-every 50
```

Useful flags:

| Flag | Meaning |
|---|---|
| `--samples` | Number of synthetic rows |
| `--data-seed` | Dataset generation seed |
| `--split-seed` | Train/validation/test shuffle seed |
| `--model-seed` | Weight initialization and batch shuffle seed |
| `--hidden` | Number of ReLU hidden units |
| `--epochs` | Maximum epochs |
| `--batch-size` | Rows per gradient update |
| `--lr` | Gradient-descent learning rate |
| `--l2` | L2 regularization strength |
| `--patience` | Early-stopping patience; `0` disables it |
| `--log-every` | Print progress every N epochs |
| `--model-path` | Where to write the `.npz` model |

---

## 4. Project structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt          # NumPy only
├── .gitignore
├── src/
│   ├── data.py               # synthetic dataset + feature descriptions
│   ├── preprocessing.py      # StandardScaler + train/val/test split
│   ├── model.py              # network, loss, gradients, save/load
│   ├── metrics.py            # accuracy, precision, recall, F1, confusion
│   ├── train.py              # training loop + full CLI pipeline
│   ├── evaluate.py           # reload and evaluate a saved model
│   └── predict.py            # CLI inference demo
├── models/                   # generated by training (ignored by git)
│   ├── loan_default_model.npz
│   └── loan_default_model.json
└── venv/                     # existing virtual environment
```

### `src/data.py`

- `FeatureSpec` — a small dataclass holding a feature's name, unit,
  description, example value, and interactive prompt.
- `FEATURE_SPECS` / `FEATURE_NAMES` — the single source of truth for column
  order. Every module uses this order.
- `_sigmoid(z)` — numerically stable logistic function used while generating
  labels.
- `generate_loan_dataset(n_samples, seed)` — samples realistic feature values,
  builds a non-linear latent risk score, converts it to a default probability,
  and draws Bernoulli labels. Returns `X` of shape `(n, 6)` and `y` of shape
  `(n, 1)`.

The generated data is reproducible for a given seed and makes no network
requests or file downloads.

### `src/preprocessing.py`

- `StandardScaler.fit(X)` — computes one mean and standard deviation per
  feature from **training data only**.
- `StandardScaler.transform(X)` — applies `(x - mean) / std` to new data.
- `StandardScaler.fit_transform(X)` — convenience combination.
- `train_val_test_split(...)` — shuffles row indices with a seeded RNG and
  returns train, validation, and test subsets.

Data-leakage rule: the scaler never sees validation or test rows during `fit`.
The same fitted statistics are reused for validation, test, and future
predictions.

### `src/model.py`

`TwoLayerNeuralNetwork`:

- `__init__` — He-initializes `W1`, zero-initializes biases, Xavier-style
  initializes `W2`, and stores hyperparameters.
- `_sigmoid` — overflow-safe sigmoid.
- `forward(X)` — vectorized forward pass. Optionally caches `Z1` and `A1` for
  backpropagation.
- `compute_loss` — binary cross-entropy plus optional L2 penalty.
- `compute_gradients` — full backpropagation for one mini-batch.
- `predict_proba` — probability of default for each row.
- `predict` — hard 0/1 predictions using a threshold.

Module helpers:

- `save_model(path, model, scaler, feature_names, metadata)` — writes weights,
  biases, scaler mean/std, feature order, and JSON metadata into one compressed
  `.npz`.
- `load_model(path)` — reconstructs the network and scaler without pickle.

### `src/metrics.py`

- `accuracy_score` — fraction of correct 0/1 predictions.
- `binary_classification_report` — accuracy, precision, recall, F1, threshold,
  and the confusion matrix (TN, FP, FN, TP).

### `src/train.py`

- `train_model(...)` — the explicit mini-batch gradient-descent loop, epoch
  logging, validation tracking, best-parameter snapshots, and early stopping.
- `main()` — generates data, splits, scales, trains, evaluates, saves the model,
  and writes the JSON report.

### `src/evaluate.py`

Reloads a saved model, reproduces the exact test split from model metadata,
applies the saved scaler, and prints classification metrics.

### `src/predict.py`

Parses `--values` or prompts interactively, validates the number of inputs,
standardizes the row with the saved scaler, runs one forward pass, and prints
the default probability and class.

---

## 5. Key math, explained simply

### 5.1 Feature standardization

For each feature column:

```text
mean  = average of training values
std   = standard deviation of training values
x_scaled = (x - mean) / std
```

After scaling, every feature has roughly mean 0 and standard deviation 1.
Gradient descent converges faster because income (tens of thousands) no longer
drowns out a ratio such as `debt_to_income` (around 0.3).

### 5.2 Forward pass

For a mini-batch `X` with `m` rows:

```text
Z1 = X  @ W1 + b1        # (m, 6)  @ (6, 16)  -> (m, 16)
A1 = max(Z1, 0)          # ReLU: negative values become 0
Z2 = A1 @ W2 + b2        # (m, 16) @ (16, 1)  -> (m, 1)
p  = sigmoid(Z2)         # probability of class 1, shape (m, 1)
```

ReLU lets the network learn non-linear interactions. The sigmoid output keeps
`p` between 0 and 1 so it can be interpreted as a probability.

### 5.3 Loss function

Binary cross-entropy measures prediction error:

```text
BCE = -(1/m) * Σ [ y * log(p) + (1 - y) * log(1 - p) ]
```

- If `y = 1`, the second term disappears and the loss punishes small `p`.
- If `y = 0`, the first term disappears and the loss punishes large `p`.

L2 regularization is added to the training objective:

```text
L = BCE + (λ/2) * (Σ W1² + Σ W2²)
```

The penalty discourages large weights and reduces overfitting. Biases are not
penalized.

### 5.4 Backpropagation

The gradients used by the training loop are:

```text
dZ2 = (p - y) / m
dW2 = A1ᵀ @ dZ2 + λ * W2
db2 = sum(dZ2)

dA1 = dZ2 @ W2ᵀ
dZ1 = dA1 * (Z1 > 0)          # ReLU derivative: 1 if active, else 0
dW1 = Xᵀ @ dZ1 + λ * W1
db1 = sum(dZ1)
```

The `(p - y)` term is the elegant result of combining sigmoid with binary
cross-entropy. Every gradient is computed with matrix multiplication over the
whole batch, not with loops over samples.

### 5.5 Parameter updates

Mini-batch gradient descent takes one step per batch:

```text
W1 ← W1 - learning_rate * dW1
b1 ← b1 - learning_rate * db1
W2 ← W2 - learning_rate * dW2
b2 ← b2 - learning_rate * db2
```

Subtracting the gradient moves each parameter in the direction that lowers the
loss. The learning rate controls step size.

### 5.6 Early stopping

After each epoch, the script computes validation loss:

- If it improves, the current parameters are copied as the "best so far".
- If it does not improve for `patience` consecutive epochs, training stops.
- The best parameters are restored before the final test evaluation.

This avoids wasting CPU cycles and prevents the network from memorizing the
training data.

### 5.7 Evaluation metrics

With class 1 meaning "default":

```text
accuracy  = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
F1        = 2 * precision * recall / (precision + recall)
```

- **Precision** answers: when we flag an applicant, how often are we right?
- **Recall** answers: of all applicants who actually default, how many did we
  catch?
- **F1** balances the two.

The confusion matrix printed by the scripts shows the raw counts:

```text
                 predicted 0   predicted 1
actual 0              TN            FP
actual 1              FN            TP
```

### 5.8 What is saved

`models/loan_default_model.npz` contains:

- `W1`, `b1`, `W2`, `b2` — learned parameters
- `mean`, `std` — training-set scaler statistics
- `feature_names` — expected input order
- `metadata` — JSON string with hyperparameters, seeds, and test metrics

A human-readable `models/loan_default_model.json` sidecar stores metadata plus
the full per-epoch loss/accuracy history.

---

## 6. Running efficiently on a CPU-only 8 GB machine

This project is designed around the target hardware:

- **Vectorized NumPy** — matrix multiplication handles all samples/features at
  once. There are no Python loops over rows or columns in the math.
- **Compact `float32` arrays** — the full dataset is roughly 120 KB, so memory
  use is negligible.
- **Small mini-batches** — default batch size 64 keeps temporary gradient
  arrays tiny and cache-friendly.
- **No full-dataset copies per epoch** — the training loop shuffles indices and
  indexes only the current mini-batch.
- **Early stopping** — the default run stops around epoch 100 instead of always
  running 300.
- **Concise logging** — progress prints every 50 epochs by default, not every
  epoch.
- **No plotting or heavy libraries** — evaluation metrics are plain arithmetic
  in NumPy.
- **No GPU code** — everything runs on the CPU; no CUDA setup is required.

The measured default run on a typical CPU takes about **1.5 seconds** and peaks
around **37 MB** of resident memory. If you want to reduce BLAS threading
overhead for these very small matrices, you can optionally try:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/train.py
```

Performance tips if you change the defaults:

- Keep `--samples` between 2,000 and 20,000 for a responsive CPU run.
- Prefer a hidden size of 8–32; larger layers add little accuracy here.
- Use `--log-every 100` for quieter output.
- Tune `--lr` before increasing `--epochs`; `0.01`, `0.03`, and `0.05` are
  reasonable starting points.
- Increase `--l2` if training loss keeps falling while validation loss rises.

---

## 7. Reproducibility

Three independent seeds control the pipeline:

1. `--data-seed` — synthetic feature/label generation.
2. `--split-seed` — train/validation/test shuffle.
3. `--model-seed` — weight initialization and per-epoch batch shuffling.

All of them are saved in the model metadata. Running the same command twice
produces the same dataset, split, initialization order, and final metrics.

To reproduce the default result:

```bash
python3 src/train.py --data-seed 42 --split-seed 42 --model-seed 42
python3 src/evaluate.py
```

Set `--patience 0` to disable early stopping and see the full loss curves.

---

## 8. Troubleshooting

**`ModuleNotFoundError: No module named 'numpy'`**

You are probably using a Python interpreter outside the virtual environment:

```bash
source venv/bin/activate
# or
./venv/bin/python3 src/train.py
```

**`Model file not found`**

Train first:

```bash
python3 src/train.py
```

**`Expected 6 comma-separated values`**

The `--values` order is:

```text
annual_income,debt_to_income,credit_score,age,employment_years,loan_amount
```

**Predictions look extreme (near 0 or 1)**

That is expected for clearly safe or clearly risky synthetic applicants. The
model is small and the synthetic label function has strong signals.

**Want a different precision/recall trade-off?**

Use `--threshold` with `evaluate.py` or `predict.py`. Lower thresholds flag more
applicants as risky.

---

## 9. Limitations and possible extensions

This is an educational project, not a production credit-scoring system.

- The dataset is synthetic; it does not represent real applicants or real
  lending outcomes.
- No fairness, calibration, or regulatory analysis is included.
- There is no missing-value handling, feature engineering for categorical data,
  or hyperparameter search.
- The model is a small neural network, not a state-of-the-art tabular pipeline.

Natural next steps, still using only NumPy and the standard library:

- Add a CSV loader for your own numeric dataset.
- Try different hidden sizes, learning rates, and L2 values.
- Compare against a from-scratch logistic regression baseline.
- Add ROC-AUC or precision-recall curves.
- Experiment with learning-rate decay or momentum.

---

## License

See [LICENSE](LICENSE).
