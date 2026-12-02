"""Tests for CRDFX card-holder reconstruction, past-only velocity, live replay, and alert economics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.crdfx_config import CrdfxModelConfig
from src.evaluation.cost_sensitive_policy import compute_net_savings, select_cost_optimal_threshold
from src.features.card_sequence_features import (
    build_cardholder_id,
    build_causal_sequence_features,
    build_leaky_aggregates,
    build_live_replay_aggregates,
    compute_past_window_counts,
)
from src.modeling.fraud_gbdt_models import build_live_replay_matrix

MODEL = CrdfxModelConfig()


def _toy_frame() -> pd.DataFrame:
    """Two card-holders; card-holder 0 makes four purchases, the last two within one hour."""
    return pd.DataFrame(
        {
            "TransactionDT": [100, 200_000, 400_000, 401_000, 150, 90_000],
            "TransactionAmt": [10.0, 20.0, 30.0, 30.0, 5.0, 7.0],
            "uid_code": [0, 0, 0, 0, 1, 1],
            "card1": [1, 1, 1, 1, 2, 2],
            "P_emaildomain": ["a", "a", "b", "b", "c", "c"],
        }
    )


def test_cardholder_id_is_stable_across_days() -> None:
    """day - D1 stays constant for the same card-holder on different days."""
    frame = pd.DataFrame({"TransactionDT": [86_400 * 10, 86_400 * 15], "D1": [3.0, 8.0], "card1": [5, 5], "addr1": [100.0, 100.0]})
    uid = build_cardholder_id(frame)
    assert uid.iloc[0] == uid.iloc[1] == "5_100_7"


def test_past_window_counts_exclude_current_and_other_groups() -> None:
    """Counts include only earlier rows of the same group inside the window."""
    codes = np.array([0, 0, 0, 1, 1])
    seconds = np.array([0, 100, 5_000, 50, 60])
    assert compute_past_window_counts(codes, seconds, 3_600).tolist() == [0, 1, 0, 0, 1]


def test_causal_features_never_look_ahead() -> None:
    """Appending a future transaction leaves every earlier row's features unchanged."""
    frame = _toy_frame()
    before = build_causal_sequence_features(frame, MODEL)
    extended = pd.concat([frame, pd.DataFrame([{"TransactionDT": 500_000, "TransactionAmt": 999.0, "uid_code": 0, "card1": 1, "P_emaildomain": "z"}])], ignore_index=True)
    after = build_causal_sequence_features(extended, MODEL).iloc[: len(frame)]
    pd.testing.assert_frame_equal(before, after)
    assert before.loc[3, "uid_count_1h"] == 1
    assert before.loc[3, "amount_to_past_mean"] == pytest.approx(30.0 / 20.0)
    assert before.loc[3, "uid_same_amount_prior"] == 1


def test_leaky_aggregates_see_future_while_live_replay_does_not() -> None:
    """Full-history count is identical on every row; its live replay grows with time."""
    frame = _toy_frame()
    leaky = build_leaky_aggregates(frame)
    live = build_live_replay_aggregates(frame)
    assert leaky.loc[0, "uid_total_count_all"] == 4
    assert live.loc[:3, "uid_total_count_all"].tolist() == [1, 2, 3, 4]
    assert live.loc[3, "uid_email_nunique_all"] == 2


def test_live_replay_matrix_swaps_only_aggregate_columns() -> None:
    """Columns with a __live twin are replaced; others are kept."""
    frame = pd.DataFrame({"a": [1, 2], "agg": [9, 9], "agg__live": [1, 2]})
    matrix = build_live_replay_matrix(frame, ("a", "agg"))
    assert matrix["agg"].tolist() == [1, 2]
    assert matrix["a"].tolist() == [1, 2]


def test_net_savings_and_threshold_choice() -> None:
    """Savings = caught fraud $ - review cost x alerts - friction x false alarms; the optimum avoids alerting on noise."""
    is_fraud = np.array([1, 1, 0, 0, 0])
    amount = np.array([500.0, 300.0, 50.0, 50.0, 50.0])
    alerts = np.array([True, False, True, False, False])
    expected = 500 - MODEL.review_cost_usd * 2 - MODEL.false_alarm_friction_usd * 1
    assert compute_net_savings((is_fraud, amount), alerts, MODEL) == pytest.approx(expected)
    scores = np.array([0.9, 0.8, 0.2, 0.1, 0.05])
    threshold, curve = select_cost_optimal_threshold((is_fraud, amount), scores, MODEL)
    assert 0.2 < threshold <= 0.8
    assert curve["valid_net_savings_usd"].max() == pytest.approx(800 - 2 * MODEL.review_cost_usd)
