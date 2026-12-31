"""Model registry and adapter interfaces.

Each adapter implements:
    fit(X_train, y_train, X_val, y_val, num_cols, cat_cols, low_card_cat_cols)
    predict_proba(X) -> 1-D numpy float array in [0, 1]

To add or replace a model (e.g., CatBoost or another tabular FM), implement an
adapter class matching this protocol and call register_model(...).
"""

from __future__ import annotations

import inspect
import os
import time
from typing import Any, Callable, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _create_optuna_study(random_state: int) -> Any:
    """Create a reproducible silent Optuna maximization study (lazy-imported)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=random_state)
    return optuna.create_study(direction="maximize", sampler=sampler)


def _format_params_brief(params: dict[str, Any]) -> str:
    """Compact parameter summary for backup table notes."""
    parts = []
    for k, v in params.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.3g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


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
    """Logistic regression baseline with median imputation, scaling, and sparse OHE."""

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: str | dict | None = "balanced",
        use_all_cats: bool = True,
        tune_trials: int = 0,
        random_state: int = 42,
    ) -> None:
        self.name = "Logistic"
        self.device = "CPU"
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.use_all_cats = use_all_cats
        self.tune_trials = tune_trials
        self.random_state = random_state
        self.best_params: dict[str, Any] = {"C": C, "class_weight": class_weight}
        self.notes = f"C={C}, class_weight={class_weight}, cats={'all' if use_all_cats else 'low'}"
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

    def _build_pipeline(self, usable_num: list[str], usable_cat: list[str], C: float, class_weight: str | dict | None) -> Pipeline:
        transformers: list[tuple[str, Any, list[str]]] = []
        if usable_num:
            num_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", num_pipe, usable_num))
        if usable_cat:
            cat_pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
                ]
            )
            transformers.append(("cat", cat_pipe, usable_cat))

        prep = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)
        clf = LogisticRegression(
            C=C,
            max_iter=self.max_iter,
            class_weight=class_weight,
            random_state=self.random_state,
        )
        return Pipeline([("prep", prep), ("clf", clf)])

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
        # Drop numeric columns that are entirely NaN in this training block.
        usable_num = [c for c in num_cols if X_train[c].notna().any()]
        raw_cats = cat_cols if self.use_all_cats else low_card_cat_cols
        usable_cat = [c for c in raw_cats if c in X_train.columns]
        self._usable_num = usable_num
        self._keep_cols = usable_num + usable_cat

        X_tr_sel = self._select_input(X_train)
        y_tr = np.asarray(y_train)
        y_va = np.asarray(y_val)

        best_C = self.C
        best_cw = self.class_weight
        val_score: float | None = None

        if self.tune_trials > 0 and y_va.size > 0 and np.unique(y_va).size >= 2:
            X_va_sel = self._select_input(X_val)
            # Fit preprocessing once for fast C / class_weight trials (Train-only transform).
            base_prep = self._build_pipeline(usable_num, usable_cat, best_C, best_cw).named_steps["prep"]
            X_tr_mat = base_prep.fit_transform(X_tr_sel)
            X_va_mat = base_prep.transform(X_va_sel)

            study = _create_optuna_study(self.random_state)

            def objective(trial: Any) -> float:
                c_val = trial.suggest_float("C", 1e-3, 10.0, log=True)
                cw_val = trial.suggest_categorical("class_weight", ["balanced", None])
                clf = LogisticRegression(
                    C=c_val,
                    max_iter=self.max_iter,
                    class_weight=cw_val,
                    random_state=self.random_state,
                )
                clf.fit(X_tr_mat, y_tr)
                preds = clf.predict_proba(X_va_mat)[:, 1]
                return float(average_precision_score(y_va, preds))

            study.optimize(objective, n_trials=self.tune_trials, show_progress_bar=False)
            best_C = float(study.best_params["C"])
            best_cw = study.best_params["class_weight"]
            val_score = float(study.best_value)

        self.best_params = {"C": best_C, "class_weight": best_cw}
        self._pipeline = self._build_pipeline(usable_num, usable_cat, best_C, best_cw)
        self._pipeline.fit(X_tr_sel, y_tr)

        cat_tag = "all" if self.use_all_cats else "low"
        if val_score is not None:
            self.notes = (
                f"optuna={self.tune_trials}t, val_pr={val_score:.4f}, "
                f"C={best_C:.3g}, class_weight={best_cw}, cats={cat_tag}"
            )
        else:
            self.notes = f"C={best_C:.3g}, class_weight={best_cw}, cats={cat_tag}"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._pipeline.predict_proba(self._select_input(X))[:, 1].astype(float)


class XGBoostAdapter:
    """XGBoost adapter with optional Val-only Optuna tuning (lazy-imported)."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        use_gpu: bool = False,
        tune_trials: int = 0,
        random_state: int = 42,
    ) -> None:
        self.name = "XGBoost"
        self.device = "GPU" if use_gpu else "CPU"
        self.early_stopping_rounds = early_stopping_rounds
        self.tune_trials = tune_trials
        self.random_state = random_state
        default_params: dict[str, Any] = {
            "n_estimators": 2000,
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
        self.best_params: dict[str, Any] = dict(default_params)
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

        y_tr = np.asarray(y_train)
        y_va = np.asarray(y_val)
        fit_params = dict(self.params)
        tuned_params: dict[str, Any] | None = None
        val_score: float | None = None

        if self.tune_trials > 0 and y_va.size > 0 and np.unique(y_va).size >= 2:
            study = _create_optuna_study(self.random_state)

            def objective(trial: Any) -> float:
                trial_params = dict(self.params)
                trial_params.update(
                    {
                        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                        "max_depth": trial.suggest_int("max_depth", 4, 9),
                        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0, log=True),
                        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                    }
                )
                model = xgb.XGBClassifier(**trial_params, early_stopping_rounds=self.early_stopping_rounds)
                model.fit(X_train, y_tr, eval_set=[(X_val, y_va)], verbose=False)
                preds = model.predict_proba(X_val)[:, 1]
                return float(average_precision_score(y_va, preds))

            study.optimize(objective, n_trials=self.tune_trials, show_progress_bar=False)
            tuned_params = dict(study.best_params)
            fit_params.update(tuned_params)
            val_score = float(study.best_value)

        self.best_params = fit_params
        self._model = xgb.XGBClassifier(
            **fit_params,
            early_stopping_rounds=self.early_stopping_rounds,
        )
        self._model.fit(
            X_train,
            y_tr,
            eval_set=[(X_val, y_va)],
            verbose=False,
        )
        best_iter = getattr(self._model, "best_iteration", None)
        if tuned_params is not None and val_score is not None:
            self.notes = (
                f"optuna={self.tune_trials}t, val_pr={val_score:.4f}, best_iter={best_iter}, "
                f"{_format_params_brief(tuned_params)}"
            )
        elif best_iter is not None:
            self.notes = f"best_iter={best_iter}, early_stop={self.early_stopping_rounds} on Val"
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._model.predict_proba(X)[:, 1].astype(float)


class LightGBMAdapter:
    """LightGBM adapter with subsample_freq=1 and optional Val-only Optuna tuning."""

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        early_stopping_rounds: int = 50,
        tune_trials: int = 0,
        random_state: int = 42,
    ) -> None:
        self.name = "LightGBM"
        self.device = "CPU"
        self.early_stopping_rounds = early_stopping_rounds
        self.tune_trials = tune_trials
        self.random_state = random_state
        default_params: dict[str, Any] = {
            "n_estimators": 2000,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "subsample": 0.8,
            "subsample_freq": 1,  # Required so LightGBM actually applies subsample.
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if params:
            default_params.update(params)
        self.params = default_params
        self.best_params: dict[str, Any] = dict(default_params)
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

        y_tr = np.asarray(y_train)
        y_va = np.asarray(y_val)
        cat_feat = cat_cols or "auto"
        fit_params = dict(self.params)
        tuned_params: dict[str, Any] | None = None
        val_score: float | None = None

        if self.tune_trials > 0 and y_va.size > 0 and np.unique(y_va).size >= 2:
            study = _create_optuna_study(self.random_state)

            def objective(trial: Any) -> float:
                trial_params = dict(self.params)
                trial_params.update(
                    {
                        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                        "min_child_samples": trial.suggest_int("min_child_samples", 15, 150),
                        "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                        "subsample_freq": 1,
                        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                    }
                )
                model = lgb.LGBMClassifier(**trial_params)
                callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
                model.fit(
                    X_train,
                    y_tr,
                    eval_set=[(X_val, y_va)],
                    eval_metric="average_precision",
                    categorical_feature=cat_feat,
                    callbacks=callbacks,
                )
                preds = model.predict_proba(X_val)[:, 1]
                return float(average_precision_score(y_va, preds))

            study.optimize(objective, n_trials=self.tune_trials, show_progress_bar=False)
            tuned_params = dict(study.best_params)
            fit_params.update(tuned_params)
            fit_params["subsample_freq"] = 1
            val_score = float(study.best_value)

        self.best_params = fit_params
        self._model = lgb.LGBMClassifier(**fit_params)
        callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)]
        self._model.fit(
            X_train,
            y_tr,
            eval_set=[(X_val, y_va)],
            eval_metric="average_precision",
            categorical_feature=cat_feat,
            callbacks=callbacks,
        )
        best_iter = getattr(self._model, "best_iteration_", None)
        if tuned_params is not None and val_score is not None:
            self.notes = (
                f"optuna={self.tune_trials}t, val_pr={val_score:.4f}, best_iter={best_iter}, "
                f"{_format_params_brief(tuned_params)}"
            )
        elif best_iter is not None:
            self.notes = f"best_iter={best_iter}, early_stop={self.early_stopping_rounds} on Val"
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
        fit_mode: str | None = None,
        access_token: str | None = None,
        random_state: int = 42,
        extra_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.name = "TabPFN"
        self.device = "API"
        self.model_path = model_path
        self.n_estimators = n_estimators
        self.fit_mode = fit_mode
        self.access_token = access_token
        self.random_state = random_state
        self.extra_kwargs = dict(extra_kwargs or {})
        self.fit_seconds: float | None = None
        note_parts = ["zero-tuning", "API", f"model={model_path or 'default'}"]
        if n_estimators is not None:
            note_parts.append(f"n_estimators={n_estimators}")
        if fit_mode is not None:
            note_parts.append(f"fit_mode={fit_mode}")
        self.notes = ", ".join(note_parts)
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
        if self.fit_mode is not None:
            kwargs["fit_mode"] = self.fit_mode
        kwargs.update(self.extra_kwargs)

        filtered = {k: v for k, v in kwargs.items() if k in sig_params}
        self._model = TabPFNClassifier(**filtered)
        t0 = time.perf_counter()
        self._model.fit(X_train, np.asarray(y_train))
        self.fit_seconds = time.perf_counter() - t0

        applied = ", ".join(f"{k}={v}" for k, v in filtered.items() if k != "random_state")
        self.notes = f"zero-tuning, API{', ' + applied if applied else ''}, fit={self.fit_seconds:.1f}s"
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
