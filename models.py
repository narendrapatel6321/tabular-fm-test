"""Model registry and adapter interfaces.

Each adapter implements:
    fit(X_train, y_train, X_val, y_val, num_cols, cat_cols, low_card_cat_cols)
    predict_proba(X) -> 1-D numpy float array in [0, 1]

To add or replace a model (e.g., Mitra-v2, TabPFN, CatBoost), implement an
adapter class matching this protocol and call register_model(...).
"""

from __future__ import annotations

import inspect
import os
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@runtime_checkable
class ModelAdapter(Protocol):
    """Protocol interface for tabular binary classifiers."""

    name: str
    device: str
    notes: str

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "ModelAdapter": ...

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


class LogisticBaselineAdapter:
    """Logistic regression baseline with median imputation, scaling, and one-hot encoding."""

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str | dict | None = "balanced",
        random_state: int = 42,
    ) -> None:
        self.name = "Logistic"
        self.device = "CPU"
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state
        self.notes = f"C={C}, class_weight={class_weight}"
        self._pipeline: Pipeline | None = None
        self._keep_cols: list[str] = []
        self._usable_num: list[str] = []

    def _select_input(self, X: pd.DataFrame) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        num_set = set(self._usable_num)
        for col in self._keep_cols:
            s = X[col]
            if col in num_set and s.dtype != np.float32:
                cols[col] = s.astype(np.float32, copy=False)
            else:
                cols[col] = s
        return pd.DataFrame(cols, index=X.index)

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "LogisticBaselineAdapter":
        del X_val, y_val  # Linear baseline uses Train only.
        # Drop numeric columns that are entirely NaN in this training block.
        usable_num = [c for c in num_cols if X_train[c].notna().any()]
        usable_low_cat = [c for c in low_card_cat_cols if c in X_train.columns]
        self._usable_num = usable_num
        self._keep_cols = usable_num + usable_low_cat

        transformers: list[tuple[str, Any, list[str]]] = []
        if usable_num:
            num_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", num_pipe, usable_num))
        if usable_low_cat:
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
                ]
            )
            transformers.append(("cat", cat_pipe, usable_low_cat))

        prep = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)
        clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )
        self._pipeline = Pipeline([("prep", prep), ("clf", clf)])
        self._pipeline.fit(self._select_input(X_train), np.asarray(y_train))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._pipeline.predict_proba(self._select_input(X))[:, 1].astype(float)


class XGBoostAdapter:
    """XGBoost adapter (lazy-imported to avoid requiring libomp for CPU-only tests)."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        use_gpu: bool = False,
        random_state: int = 42,
    ) -> None:
        self.name = "XGBoost"
        self.device = "GPU" if use_gpu else "CPU"
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        default_params: dict[str, Any] = {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "enable_categorical": True,
            "eval_metric": "aucpr",
            "random_state": random_state,
            "n_jobs": -1,
        }
        if use_gpu:
            default_params["device"] = "cuda"
        if params:
            default_params.update(params)
        self.params = default_params
        self.notes = f"early_stop={early_stopping_rounds} on Val"
        self._model: Any = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "XGBoostAdapter":
        del num_cols, cat_cols, low_card_cat_cols
        import xgboost as xgb  # Lazy import.

        self._model = xgb.XGBClassifier(
            **self.params,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        self._model.fit(
            X_train,
            np.asarray(y_train),
            eval_set=[(X_val, np.asarray(y_val))],
            verbose=False,
        )
        best_iter = getattr(self._model, "best_iteration", None)
        if best_iter is not None:
            self.notes = f"best_iter={best_iter}, early_stop={self.early_stopping_rounds} on Val"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._model.predict_proba(X)[:, 1].astype(float)


class LightGBMAdapter:
    """LightGBM adapter (lazy-imported to keep optional dependencies isolated)."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
    ) -> None:
        self.name = "LightGBM"
        self.device = "CPU"
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state
        default_params: dict[str, Any] = {
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.notes = f"early_stop={early_stopping_rounds} on Val"
        self._model: Any = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "LightGBMAdapter":
        del num_cols, low_card_cat_cols
        import lightgbm as lgb  # Lazy import.

        self._model = lgb.LGBMClassifier(**self.params)
        callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        self._model.fit(
            X_train,
            np.asarray(y_train),
            eval_set=[(X_val, np.asarray(y_val))],
            eval_metric="average_precision",
            categorical_feature=cat_cols or "auto",
            callbacks=callbacks,
        )
        best_iter = getattr(self._model, "best_iteration_", None)
        if best_iter is not None:
            self.notes = f"best_iter={best_iter}, early_stop={self.early_stopping_rounds} on Val"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._model.predict_proba(X)[:, 1].astype(float)


class TabICLv2Adapter:
    """TabICLv2 adapter with configurable inference memory parameters."""

    def __init__(
        self,
        batch_size: int = 8,
        offload: str = "auto",
        n_estimators: int = 8,
        device: str = "GPU",
        random_state: int = 42,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.name = "TabICLv2"
        self.device = device
        self.batch_size = batch_size
        self.offload = offload
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.extra_kwargs = dict(extra_kwargs or {})
        self.notes = f"zero-tuning, n_estimators={n_estimators}, batch_size={batch_size}, offload={offload}"
        self._model: Any = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "TabICLv2Adapter":
        del X_val, y_val, num_cols, cat_cols, low_card_cat_cols  # TabICLv2 uses Train context only.
        from tabicl import TabICLClassifier  # Lazy import.

        sig_params = inspect.signature(TabICLClassifier.__init__).parameters
        kwargs: dict[str, Any] = {
            "n_estimators": self.n_estimators,
            "batch_size": self.batch_size,
            "random_state": self.random_state,
            "device": "cuda" if self.device.upper() == "GPU" else "cpu",
        }
        # Only forward offload if the installed tabicl version accepts it directly.
        if "offload" in sig_params:
            kwargs["offload"] = self.offload
        elif "offload_mode" in sig_params:
            kwargs["offload_mode"] = self.offload
        kwargs.update(self.extra_kwargs)

        # Drop any kwargs unsupported by an older installed version safely.
        filtered = {k: v for k, v in kwargs.items() if k in sig_params}
        self._model = TabICLClassifier(**filtered)
        self._model.fit(X_train, np.asarray(y_train))

        applied = ", ".join(f"{k}={v}" for k, v in filtered.items() if k != "random_state")
        self.notes = f"zero-tuning, {applied}"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._model.predict_proba(X)[:, 1].astype(float)


class TabPFNAdapter:
    """TabPFN API adapter via tabpfn-client (zero tuning; defaults to TabPFN-4)."""

    def __init__(
        self,
        model_path: str | None = None,
        n_estimators: int | None = None,
        access_token: str | None = None,
        random_state: int = 42,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.name = "TabPFN"
        self.device = "API"
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.access_token = access_token
        self.random_state = random_state
        self.extra_kwargs = dict(extra_kwargs or {})
        model_label = model_path or "default"
        self.notes = f"zero-tuning, API, model={model_label}"
        self._model: Any = None

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        num_cols: list[str],
        cat_cols: list[str],
        low_card_cat_cols: list[str],
    ) -> "TabPFNAdapter":
        del X_val, y_val, num_cols, cat_cols, low_card_cat_cols  # In-context learning uses Train only.
        import tabpfn_client  # Lazy import.
        from tabpfn_client import TabPFNClassifier

        token = self.access_token or os.environ.get("TABPFN_TOKEN")
        if token:
            tabpfn_client.set_access_token(token)

        sig_params = inspect.signature(TabPFNClassifier.__init__).parameters
        kwargs: dict[str, Any] = {"random_state": self.random_state}
        if self.model_path is not None:
            kwargs["model_path"] = self.model_path
        if self.n_estimators is not None:
            kwargs["n_estimators"] = self.n_estimators
        kwargs.update(self.extra_kwargs)

        filtered = {k: v for k, v in kwargs.items() if k in sig_params}
        self._model = TabPFNClassifier(**filtered)
        self._model.fit(X_train, np.asarray(y_train))

        applied = ", ".join(f"{k}={v}" for k, v in filtered.items() if k != "random_state")
        self.notes = f"zero-tuning, API{', ' + applied if applied else ''}"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._model.predict_proba(X)[:, 1].astype(float)


MODEL_REGISTRY: dict[str, Callable[[], ModelAdapter]] = {
    "Logistic": LogisticBaselineAdapter,
    "XGBoost": XGBoostAdapter,
    "LightGBM": LightGBMAdapter,
    "TabPFN": TabPFNAdapter,
    "TabICLv2": TabICLv2Adapter,
}


def register_model(name: str, factory: Callable[[], ModelAdapter]) -> None:
    """Register or replace a model factory by name."""
    MODEL_REGISTRY[name] = factory


def build_models(names: list[str] | None = None) -> list[ModelAdapter]:
    """Instantiate selected models from MODEL_REGISTRY in order."""
    selected = list(MODEL_REGISTRY.keys()) if names is None else names
    missing = [n for n in selected if n not in MODEL_REGISTRY]
    if missing:
        raise KeyError(f"Unknown model(s): {missing}. Available: {list(MODEL_REGISTRY.keys())}")
    return [MODEL_REGISTRY[n]() for n in selected]
