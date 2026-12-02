"""Immutable domain contracts and custom exception for CRDFX."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class CrdfxDataError(ValueError):
    """Raised when IEEE-CIS tables are missing or fail schema checks."""


@dataclass(frozen=True)
class FraudFeatureBundle:
    """Transaction frame with three nested feature sets and a chronological train / valid / test split.

    `causal_features` only use a card-holder's past transactions; `leaky_features` add the
    full-history aggregates popular in competitions, which see future transactions.
    """

    frame: pd.DataFrame
    base_features: tuple[str, ...]
    causal_features: tuple[str, ...]
    leaky_features: tuple[str, ...]
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray
    n_cardholders: int


@dataclass(frozen=True)
class FraudModelScores:
    """Validation and test fraud scores of every model, plus booster gain importances."""

    valid_scores: dict[str, np.ndarray]
    test_scores: dict[str, np.ndarray]
    best_iterations: dict[str, int]
    importance_df: pd.DataFrame


@dataclass(frozen=True)
class DetectionRow:
    """Out-of-time detection quality of one model."""

    model_name: str
    test_roc_auc: float
    test_pr_auc: float
    recall_at_1pct_alerts: float
    amount_recall_at_1pct_alerts: float
    best_iteration: int


@dataclass(frozen=True)
class PolicyRow:
    """Economic outcome of one alert policy on the test window (USD)."""

    policy: str
    alert_rate_pct: float
    precision_pct: float
    fraud_count_recall_pct: float
    fraud_amount_recall_pct: float
    net_savings_usd: float


@dataclass(frozen=True)
class CrdfxEvaluationReport:
    """Detection metrics, cost-optimal and budgeted alert policies, and leakage evidence."""

    detection_rows: tuple[DetectionRow, ...]
    policy_rows: tuple[PolicyRow, ...]
    cost_optimal_threshold: float
    valid_leak_gap_auc: float
    test_leak_gap_auc: float
    test_fraud_amount_usd: float
    cost_curve_df: pd.DataFrame


@dataclass(frozen=True)
class CrdfxVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    features: FraudFeatureBundle
    scores: FraudModelScores
    evaluation: CrdfxEvaluationReport
