"""Baseline trainers (Logistic Regression, XGBoost, LightGBM) with Val-only Optuna tuning."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _create_study(random_state: int) -> Any:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))


def _tune_gbdt(
    make_and_fit: Callable[[dict[str, Any]], Any],
    base_params: dict[str, Any],
    extra_space: Callable[[Any], dict[str, Any]],
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    tune_trials: int,
    early_stopping_rounds: int,
    random_state: int,
) -> tuple[Any, str]:
    """Run optional Val-only Optuna search, refit on best params, and return (model, notes)."""
    fit_params = dict(base_params)
    tuned: dict[str, Any] | None = None
    val_score: float | None = None

    if tune_trials > 0 and y_val.size > 0 and np.unique(y_val).size >= 2:
        study = _create_study(random_state)

        def objective(trial: Any) -> float:
            trial_params = {
                **base_params,
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 0.95),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.95),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
                **extra_space(trial),
            }
            m = make_and_fit(trial_params)
            return float(average_precision_score(y_val, m.predict_proba(X_val)[:, 1]))

        study.optimize(objective, n_trials=tune_trials, show_progress_bar=False)
        tuned = dict(study.best_params)
        fit_params.update(tuned)
        val_score = float(study.best_value)

    model = make_and_fit(fit_params)
    best_iter = getattr(model, "best_iteration", getattr(model, "best_iteration_", None))
    if tuned is not None and val_score is not None:
        param_str = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in tuned.items())
        notes = f"optuna={tune_trials}t, val_pr={val_score:.4f}, best_iter={best_iter}, {param_str}"
    elif best_iter is not None:
        notes = f"best_iter={best_iter}, early_stop={early_stopping_rounds} on Val"
    else:
        notes = f"early_stop={early_stopping_rounds} on Val"
    return model, notes


def fit_logistic(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    num_cols: list[str],
    cat_cols: list[str],
    C: float = 1.0,
    max_iter: int = 10000,
    class_weight: str | dict | None = "balanced",
    tune_trials: int = 0,
    random_state: int = 42,
) -> tuple[Pipeline, str]:
    """Fit sparse float32 Logistic Regression pipeline with optional Val-only Optuna tuning."""
    usable_num = [c for c in num_cols if c in X_train.columns and X_train[c].notna().any()]
    usable_cat = [c for c in cat_cols if c in X_train.columns]
    y_tr, y_va = np.asarray(y_train), np.asarray(y_val)

    def _make_pipe(c_val: float, cw_val: str | dict | None) -> Pipeline:
        transformers: list[tuple[str, Any, list[str]]] = []
        if usable_num:
            transformers.append(
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), usable_num)
            )
        if usable_cat:
            transformers.append(
                (
                    "cat",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
                        ]
                    ),
                    usable_cat,
                )
            )
        prep = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.3)
        clf = LogisticRegression(C=c_val, max_iter=max_iter, class_weight=cw_val, random_state=random_state)
        return Pipeline([("prep", prep), ("clf", clf)])

    best_c, best_cw, val_score = C, class_weight, None
    if tune_trials > 0 and y_va.size > 0 and np.unique(y_va).size >= 2:
        prep = _make_pipe(best_c, best_cw).named_steps["prep"]
        X_tr_mat = prep.fit_transform(X_train)
        X_va_mat = prep.transform(X_val)
        study = _create_study(random_state)

        def objective(trial: Any) -> float:
            clf = LogisticRegression(
                C=trial.suggest_float("C", 1e-3, 10.0, log=True),
                max_iter=max_iter,
                class_weight=trial.suggest_categorical("class_weight", ["balanced", None]),
                random_state=random_state,
            )
            clf.fit(X_tr_mat, y_tr)
            return float(average_precision_score(y_va, clf.predict_proba(X_va_mat)[:, 1]))

        study.optimize(objective, n_trials=tune_trials, show_progress_bar=False)
        best_c = float(study.best_params["C"])
        best_cw = study.best_params["class_weight"]
        val_score = float(study.best_value)

    pipeline = _make_pipe(best_c, best_cw)
    pipeline.fit(X_train, y_tr)
    notes = (
        f"optuna={tune_trials}t, val_pr={val_score:.4f}, C={best_c:.3g}, class_weight={best_cw}"
        if val_score is not None
        else f"C={best_c:.3g}, class_weight={best_cw}"
    )
    return pipeline, notes


def fit_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 50,
    use_gpu: bool = False,
    tune_trials: int = 0,
    random_state: int = 42,
) -> tuple[Any, str]:
    """Fit XGBoost classifier with early stopping and optional Val-only Optuna tuning."""
    import xgboost as xgb

    y_tr, y_va = np.asarray(y_train), np.asarray(y_val)
    base_params: dict[str, Any] = {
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
        **({"device": "cuda"} if use_gpu else {}),
        **(params or {}),
    }

    def make_and_fit(p: dict[str, Any]) -> Any:
        m = xgb.XGBClassifier(**p, early_stopping_rounds=early_stopping_rounds)
        m.fit(X_train, y_tr, eval_set=[(X_val, y_va)], verbose=False)
        return m

    return _tune_gbdt(
        make_and_fit,
        base_params,
        lambda t: {
            "max_depth": t.suggest_int("max_depth", 4, 9),
            "min_child_weight": t.suggest_float("min_child_weight", 1.0, 30.0, log=True),
        },
        X_val,
        y_va,
        tune_trials,
        early_stopping_rounds,
        random_state,
    )


def fit_lgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cat_cols: list[str] | None = None,
    params: dict[str, Any] | None = None,
    early_stopping_rounds: int = 50,
    tune_trials: int = 0,
    random_state: int = 42,
) -> tuple[Any, str]:
    """Fit LightGBM classifier with early stopping and optional Val-only Optuna tuning."""
    import lightgbm as lgb

    y_tr, y_va = np.asarray(y_train), np.asarray(y_val)
    cat_feat = cat_cols or "auto"
    base_params: dict[str, Any] = {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample": 0.8,
        "subsample_freq": 1,  # Required so LightGBM applies subsample.
        "colsample_bytree": 0.8,
        "random_state": random_state,
        "n_jobs": -1,
        "verbose": -1,
        **(params or {}),
    }

    def make_and_fit(p: dict[str, Any]) -> Any:
        m = lgb.LGBMClassifier(**p)
        m.fit(
            X_train,
            y_tr,
            eval_set=[(X_val, y_va)],
            eval_metric="average_precision",
            categorical_feature=cat_feat,
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        return m

    return _tune_gbdt(
        make_and_fit,
        base_params,
        lambda t: {
            "num_leaves": t.suggest_int("num_leaves", 15, 255),
            "min_child_samples": t.suggest_int("min_child_samples", 15, 200),
        },
        X_val,
        y_va,
        tune_trials,
        early_stopping_rounds,
        random_state,
    )
