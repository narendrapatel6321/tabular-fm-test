# tabular-fm-test

A small, plain-English experiment asking one practical question:

> **Can a tabular foundation model (`TabICLv2`) replace standard ML models on everyday spreadsheet-style data — where does it help today, how fast is it, and how does it age over 3 future months?**

Everything is built to be **readable, swappable, and honest**:
- **All knobs live in your notebook's Config cell** — nothing hidden inside `.py` files.
- **All glue code lives in small `.py` modules** — clone this repo inside Google Colab and drive it from your notebook.
- **Swap any model** (`Mitra-v2`, `TabPFN`, `CatBoost`, or your own) in ~15 lines without touching splits, features, metrics, or charts.

---

## Locked Design Choices

| Piece | Choice | Why |
|---|---|---|
| **Split (`Layout A`)** | `~78 d Train \| 14 d Val \| 30 d Test 1 \| 30 d Test 2 \| ~30 d Test 3` | 3 separate future test months break ties cleanly and show aging/drift over time. |
| **Role of `Val`** | Early stopping (and light tuning if needed) **only** | Never trained on by any model. Keeps `Train` honest and cuts artificial staleness down to 2 weeks. |
| **Training blocks** | Intact windows ending right before `Val`: `1w`, `2w`, `1m`, `full` | Avoids "Swiss-cheese" random sampling and avoids 1–2 day single-attack artifacts. |
| **Features (`Features B`)** | Consensus core + `log1p`/cents + normalized `D*n` + `tx_hour`/`tx_dow` + missing flags + correlation-pruned `V*` + train-only frequency & proxy `UID` stats | Proven IEEE-CIS feature families without bloating to 300+ columns or leaking future rows. Raw `TransactionDT` and raw `uid` are **always dropped**. |
| **`V`-column pruning** | Frozen **once on full `Train`** by default (`FREEZE_V_ON_FULL_TRAIN = True` in notebook; never peeks at `Val`/`Test`!) | Keeps the curve smooth across block sizes. Flip to `False` in the notebook to prune strictly inside each block. |
| **Models** | `Logistic`, `XGBoost`, `LightGBM`, `TabICLv2` | Simple linear baseline + classic GBDTs + open-source tabular foundation model (`soda-inria/tabicl`). |
| **Primary scoreboard** | **`PR-AUC`** and **`Speed (s/1k)`** (CPU vs T4 GPU clearly labeled) | Crisp, zero fake dollar formulas, zero arbitrary `Top 2%` cutoff. |
| **README backup table** | Adds **`Recall @ 1% FPR`** and **`ROC-AUC` footnote** | Customer-friction guardrail + comparison to classic IEEE-CIS scores (with imbalance caveat). |

---

## How to Run (Google Colab Only)

1. Open your Colab notebook (Runtime → Change runtime type → **T4 GPU**).
2. Clone this repo into `/content/simple_benchmark` so `from simple_benchmark...` imports work cleanly:
   ```bash
   git clone https://github.com/narendrapatel6321/tabular-fm-test.git /content/simple_benchmark
   ```
3. Place `train_transaction.csv` and `train_identity.csv` in Google Drive (or upload them to Colab) and set `DATA_DIR` in your notebook's Config cell.
4. Run all cells. Results are checkpointed after every `block × model` run so a Colab disconnect never wastes finished work.

### `TabICLv2` Memory Knobs on Colab T4

If the largest block (`full`, ~78 days) runs tight on T4 VRAM, adjust these two knobs right in the notebook's Config cell:
- Lower `TABICL_BATCH_SIZE` from `8` → `4` or `2`.
- Change `TABICL_OFFLOAD` from `"auto"` → `"cpu"` or `"disk"`.

Exact applied kwargs are automatically recorded in the `Notes` column of the backup table.

---

## Swap in Any Other Model (~15 Lines)

Every model uses the same two-method contract in [`models.py`](models.py):

```python
from simple_benchmark.models import register_model

class MyModelAdapter:
    name = "MyModel"
    device = "GPU"   # or "CPU"
    notes = "default settings"

    def fit(self, X_train, y_train, X_val, y_val, num_cols, cat_cols, low_card_cat_cols):
        # Train your model here
        return self

    def predict_proba(self, X):
        # Return a 1-D numpy float array of fraud probabilities in [0, 1]
        ...

register_model("MyModel", MyModelAdapter)
```

Then add `"MyModel"` to `MODELS_TO_RUN` in the notebook Config cell. Nothing else changes.

---

## File Map

```text
├── splits.py              # Chronological Layout A splits & intact blocks
├── features.py            # Leakage-free Features B pipeline
├── models.py              # Swappable ModelAdapter contract & 4 model adapters
├── metrics.py             # PR-AUC, Speed, Recall @ 1% FPR, ROC-AUC, Markdown table
├── plotting.py            # 3-panel LinkedIn chart (PR-AUC vs block size across Test 1-3)
├── tests/test_benchmark.py # Fast CPU-only leakage & contract tests
└── requirements.txt
```

Run local CPU tests anytime (from the parent folder containing `simple_benchmark/`):

```bash
pytest simple_benchmark/tests/test_benchmark.py -v
```

---

## Backup Results Table (Fill After Colab Run)

Paste the Markdown output printed at the end of your Colab run here:

| Block | Model | Test Window | Device | Train Rows | PR-AUC | Speed (s/1k) | Recall @ 1% FPR | ROC-AUC (footnote) | Notes |
|---|---|---|---|---:|---:|---:|---:|---:|---|
| *(pending Colab run)* | — | — | — | — | — | — | — | — | — |
