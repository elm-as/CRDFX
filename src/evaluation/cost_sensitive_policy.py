"""Out-of-time detection metrics, cost-optimal alert threshold, alert-budget policies, and leakage gap."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.core.crdfx_config import CrdfxModelConfig
from src.core.crdfx_contracts import CrdfxEvaluationReport, DetectionRow, FraudFeatureBundle, FraudModelScores, PolicyRow
from src.modeling.fraud_gbdt_models import CAUSAL_MODEL, LEAKY_LIVE, LEAKY_MODEL

THRESHOLD_GRID = np.round(np.linspace(0.01, 0.95, 189), 4)


def compute_net_savings(outcome: tuple[np.ndarray, np.ndarray], alerts: np.ndarray, model: CrdfxModelConfig) -> float:
    """Fraud amount stopped minus review cost of every alert and customer friction of false alarms (USD).

    Args:
        outcome: (is_fraud flags, transaction amounts).
        alerts: boolean mask of transactions sent to review / declined.
        model: economics (review cost per alert, friction per false alarm).

    Returns:
        Net savings relative to running no model at all.
    """
    is_fraud, amount = outcome
    caught = float(amount[alerts & (is_fraud == 1)].sum())
    false_alarms = int((alerts & (is_fraud == 0)).sum())
    return caught - model.review_cost_usd * int(alerts.sum()) - model.false_alarm_friction_usd * false_alarms


def select_cost_optimal_threshold(outcome: tuple[np.ndarray, np.ndarray], scores: np.ndarray, model: CrdfxModelConfig) -> tuple[float, pd.DataFrame]:
    """Threshold maximizing net savings on the validation window, with the full savings curve."""
    savings = [compute_net_savings(outcome, scores >= t, model) for t in THRESHOLD_GRID]
    curve = pd.DataFrame({"threshold": THRESHOLD_GRID, "valid_net_savings_usd": savings})
    return float(curve.loc[curve["valid_net_savings_usd"].idxmax(), "threshold"]), curve


def _policy_row(policy: tuple[str, np.ndarray], outcome: tuple[np.ndarray, np.ndarray], model: CrdfxModelConfig) -> PolicyRow:
    """Operational and economic summary of one (name, alert mask) policy on the test window."""
    name, alerts = policy
    is_fraud, amount = outcome
    hits = alerts & (is_fraud == 1)
    return PolicyRow(
        policy=name,
        alert_rate_pct=round(100 * float(alerts.mean()), 3),
        precision_pct=round(100 * float(hits.sum() / max(alerts.sum(), 1)), 2),
        fraud_count_recall_pct=round(100 * float(hits.sum() / max(is_fraud.sum(), 1)), 2),
        fraud_amount_recall_pct=round(100 * float(amount[hits].sum() / max(amount[is_fraud == 1].sum(), 1e-9)), 2),
        net_savings_usd=round(compute_net_savings(outcome, alerts, model), 0),
    )


def _top_share_mask(scores: np.ndarray, share_pct: float) -> np.ndarray:
    """Alert on the highest-scored `share_pct` percent of transactions."""
    return scores >= np.quantile(scores, 1 - share_pct / 100)


def _detection_row(model_scores: tuple[str, np.ndarray], outcome: tuple[np.ndarray, np.ndarray], iteration: int) -> DetectionRow:
    """Ranking metrics and 1%-alert-budget recall of one (name, scores) model on the test window."""
    name, scores = model_scores
    is_fraud, amount = outcome
    top = _top_share_mask(scores, 1.0)
    return DetectionRow(
        model_name=name,
        test_roc_auc=round(float(roc_auc_score(is_fraud, scores)), 4),
        test_pr_auc=round(float(average_precision_score(is_fraud, scores)), 4),
        recall_at_1pct_alerts=round(100 * float((top & (is_fraud == 1)).sum() / is_fraud.sum()), 2),
        amount_recall_at_1pct_alerts=round(100 * float(amount[top & (is_fraud == 1)].sum() / amount[is_fraud == 1].sum()), 2),
        best_iteration=iteration,
    )


def build_crdfx_evaluation_report(
    features: FraudFeatureBundle, scores: FraudModelScores, model: CrdfxModelConfig
) -> CrdfxEvaluationReport:
    """Evaluate every model out-of-time and derive cost-optimal and budgeted alert policies for the causal model."""
    frame = features.frame
    valid_outcome = (frame["isFraud"].to_numpy()[features.valid_idx], frame["TransactionAmt"].to_numpy()[features.valid_idx])
    test_outcome = (frame["isFraud"].to_numpy()[features.test_idx], frame["TransactionAmt"].to_numpy()[features.test_idx])
    detection = tuple(_detection_row((n, s), test_outcome, scores.best_iterations[n]) for n, s in scores.test_scores.items())
    threshold, curve = select_cost_optimal_threshold(valid_outcome, scores.valid_scores[CAUSAL_MODEL], model)
    causal_test = scores.test_scores[CAUSAL_MODEL]
    policies = [_policy_row((f"Cost-optimal threshold {threshold:.3f}", causal_test >= threshold), test_outcome, model)]
    policies += [_policy_row((f"Top {b:g}% alert budget", _top_share_mask(causal_test, b)), test_outcome, model) for b in model.alert_budgets_pct]
    valid_gap = roc_auc_score(valid_outcome[0], scores.valid_scores[LEAKY_MODEL]) - roc_auc_score(valid_outcome[0], scores.valid_scores[LEAKY_LIVE])
    test_gap = roc_auc_score(test_outcome[0], scores.test_scores[LEAKY_MODEL]) - roc_auc_score(test_outcome[0], scores.test_scores[LEAKY_LIVE])
    return CrdfxEvaluationReport(
        detection_rows=detection,
        policy_rows=tuple(policies),
        cost_optimal_threshold=threshold,
        valid_leak_gap_auc=round(float(valid_gap), 4),
        test_leak_gap_auc=round(float(test_gap), 4),
        test_fraud_amount_usd=round(float(test_outcome[1][test_outcome[0] == 1].sum()), 0),
        cost_curve_df=curve,
    )
