"""Chronologically validated LightGBM fraud models: base, causal-sequence, and leaky full-history variants."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.core.crdfx_config import CrdfxModelConfig
from src.core.crdfx_contracts import FraudFeatureBundle, FraudModelScores

BASE_MODEL = "LightGBM base (transaction only)"
CAUSAL_MODEL = "LightGBM + causal card-holder sequence"
LEAKY_MODEL = "LightGBM + full-history aggregates (offline)"
LEAKY_LIVE = "Full-history model replayed live"
LIVE_SUFFIX = "__live"


def train_fraud_booster(features: FraudFeatureBundle, columns: tuple[str, ...], model: CrdfxModelConfig) -> lgb.Booster:
    """Fit on the training window with early stopping on the later validation window (AUC)."""
    frame = features.frame
    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": model.lgbm_learning_rate,
        "num_leaves": model.lgbm_num_leaves,
        "min_child_samples": 100,
        "feature_fraction": 0.6,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 2.0,
        "seed": model.seed,
        "verbose": -1,
    }
    train = lgb.Dataset(frame.iloc[features.train_idx][list(columns)], frame["isFraud"].iloc[features.train_idx])
    valid = lgb.Dataset(frame.iloc[features.valid_idx][list(columns)], frame["isFraud"].iloc[features.valid_idx], reference=train)
    return lgb.train(
        params, train, num_boost_round=model.lgbm_max_rounds, valid_sets=[valid], callbacks=[lgb.early_stopping(150, verbose=False)]
    )


def build_live_replay_matrix(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    """Swap each full-history aggregate for its as-of-now replay so the leaky model is scored as it would run live."""
    matrix = frame[list(columns)].copy()
    for col in columns:
        live_col = f"{col}{LIVE_SUFFIX}"
        if live_col in frame.columns:
            matrix[col] = frame[live_col].to_numpy()
    return matrix


def build_fraud_model_scores(features: FraudFeatureBundle, model: CrdfxModelConfig) -> FraudModelScores:
    """Train the three boosters and score validation and test windows, adding a live replay of the leaky one."""
    frame = features.frame
    specs = ((BASE_MODEL, features.base_features), (CAUSAL_MODEL, features.causal_features), (LEAKY_MODEL, features.leaky_features))
    valid_scores, test_scores, iterations, importances = {}, {}, {}, []
    for name, columns in specs:
        booster = train_fraud_booster(features, columns, model)
        iterations[name] = int(booster.best_iteration)
        valid_scores[name] = booster.predict(frame.iloc[features.valid_idx][list(columns)], num_iteration=booster.best_iteration)
        test_scores[name] = booster.predict(frame.iloc[features.test_idx][list(columns)], num_iteration=booster.best_iteration)
        importances.append(pd.DataFrame({"model_name": name, "feature": columns, "gain": booster.feature_importance("gain")}))
        if name == LEAKY_MODEL:
            live = build_live_replay_matrix(frame, columns)
            valid_scores[LEAKY_LIVE] = booster.predict(live.iloc[features.valid_idx], num_iteration=booster.best_iteration)
            test_scores[LEAKY_LIVE] = booster.predict(live.iloc[features.test_idx], num_iteration=booster.best_iteration)
            iterations[LEAKY_LIVE] = int(booster.best_iteration)
    importance = pd.concat(importances, ignore_index=True)
    importance["gain_share_pct"] = 100 * importance["gain"] / importance.groupby("model_name")["gain"].transform("sum")
    return FraudModelScores(
        valid_scores=valid_scores,
        test_scores=test_scores,
        best_iterations=iterations,
        importance_df=importance.sort_values(["model_name", "gain"], ascending=[True, False]).reset_index(drop=True),
    )
