"""Card-holder reconstruction, past-only velocity / sequence features, and (for contrast) leaky full-history aggregates."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.crdfx_config import CATEGORICAL_COLUMNS, CrdfxModelConfig
from src.core.crdfx_contracts import CrdfxDataError, FraudFeatureBundle

SECONDS_PER_DAY = 86_400
GROUP_KEY_STRIDE = 10**9


def build_cardholder_id(frame: pd.DataFrame) -> pd.Series:
    """Approximate card-holder id: card1 + addr1 + account-open day (transaction day - D1).

    D1 counts days since the card relationship began, so `day - D1` is constant for one
    card-holder; this is the reconstruction published by the IEEE-CIS first-place team.
    """
    day = frame["TransactionDT"] // SECONDS_PER_DAY
    open_day = (day - frame["D1"]).round()
    parts = [frame["card1"].astype("Int64").astype(str), frame["addr1"].astype("Int64").astype(str), open_day.astype("Int64").astype(str)]
    return parts[0] + "_" + parts[1] + "_" + parts[2]


def compute_past_window_counts(group_codes: np.ndarray, seconds: np.ndarray, window_seconds: int) -> np.ndarray:
    """Number of earlier transactions of the same group within the trailing window (current one excluded).

    Rows must be sorted by (group, time). Encoding group and time into one int64 key lets a single
    searchsorted count the window for every row at once, without a Python loop over 590k rows.
    """
    keys = group_codes.astype(np.int64) * GROUP_KEY_STRIDE + seconds.astype(np.int64)
    lower = np.searchsorted(keys, keys - window_seconds, side="left")
    return np.arange(len(keys)) - lower


def build_causal_sequence_features(frame: pd.DataFrame, model: CrdfxModelConfig) -> pd.DataFrame:
    """Velocity, recency, and amount-deviation features computed from each card-holder's past only."""
    order = np.lexsort((frame.index.to_numpy(), frame["TransactionDT"].to_numpy(), frame["uid_code"].to_numpy()))
    srt = frame.iloc[order]
    codes, seconds, amount = srt["uid_code"].to_numpy(), srt["TransactionDT"].to_numpy(), srt["TransactionAmt"].to_numpy()
    grouped = srt.groupby("uid_code", sort=False)
    out = pd.DataFrame(index=srt.index)
    out["uid_prior_count"] = grouped.cumcount().to_numpy()
    for hours in model.velocity_windows_hours:
        out[f"uid_count_{hours}h"] = compute_past_window_counts(codes, seconds, hours * 3600)
    card_order = np.lexsort((srt.index.to_numpy(), seconds, srt["card1"].fillna(-1).to_numpy()))
    card_counts = compute_past_window_counts(srt["card1"].fillna(-1).to_numpy()[card_order], seconds[card_order], 24 * 3600)
    out["card1_count_24h"] = pd.Series(card_counts, index=srt.index[card_order]).reindex(srt.index).to_numpy()
    previous_seconds = grouped["TransactionDT"].shift(1)
    out["uid_seconds_since_prev"] = (srt["TransactionDT"] - previous_seconds).to_numpy()
    past_sum = grouped["TransactionAmt"].cumsum().to_numpy() - amount
    past_mean = np.where(out["uid_prior_count"] > 0, past_sum / np.maximum(out["uid_prior_count"], 1), np.nan)
    out["uid_amount_mean_past"] = past_mean
    out["amount_to_past_mean"] = amount / past_mean
    out["uid_same_amount_prior"] = srt.groupby(["uid_code", "TransactionAmt"], sort=False).cumcount().to_numpy()
    return out.sort_index()


def build_leaky_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    """Competition-style aggregates over the whole history, including transactions after the current one."""
    by_uid = frame.groupby("uid_code")
    return pd.DataFrame(
        {
            "uid_total_count_all": by_uid["TransactionAmt"].transform("size"),
            "uid_amount_mean_all": by_uid["TransactionAmt"].transform("mean"),
            "uid_amount_std_all": by_uid["TransactionAmt"].transform("std"),
            "uid_email_nunique_all": by_uid["P_emaildomain"].transform("nunique"),
            "card1_total_count_all": frame.groupby("card1")["TransactionAmt"].transform("size"),
        },
        index=frame.index,
    )


def build_live_replay_aggregates(frame: pd.DataFrame) -> pd.DataFrame:
    """What the leaky aggregates would equal at scoring time: the same statistics over history up to now.

    Feeding these to a model trained on full-history aggregates reproduces its production
    behaviour, which is how the offline-vs-live leakage gap is measured.
    """
    order = np.lexsort((frame.index.to_numpy(), frame["TransactionDT"].to_numpy(), frame["uid_code"].to_numpy()))
    srt = frame.iloc[order]
    by_uid = srt.groupby("uid_code", sort=False)
    count_so_far = by_uid.cumcount() + 1
    mean_so_far = by_uid["TransactionAmt"].cumsum() / count_so_far
    std_so_far = by_uid["TransactionAmt"].expanding().std().reset_index(level=0, drop=True)
    is_new_email = ~srt.duplicated(subset=["uid_code", "P_emaildomain"])
    live = pd.DataFrame(
        {
            "uid_total_count_all": count_so_far,
            "uid_amount_mean_all": mean_so_far,
            "uid_amount_std_all": std_so_far.reindex(srt.index),
            "uid_email_nunique_all": is_new_email.astype(int).groupby(srt["uid_code"], sort=False).cumsum(),
        },
        index=srt.index,
    )
    card_sorted = frame.sort_values(["card1", "TransactionDT"], kind="stable")
    live["card1_total_count_all"] = (card_sorted.groupby("card1").cumcount() + 1).reindex(srt.index)
    return live.sort_index()


def _encode_base(frame: pd.DataFrame) -> pd.DataFrame:
    """Time-of-day, amount transforms, and integer-coded categoricals."""
    out = frame.copy()
    out["day"] = out["TransactionDT"] // SECONDS_PER_DAY
    out["hour"] = (out["TransactionDT"] // 3600) % 24
    out["log_amount"] = np.log1p(out["TransactionAmt"])
    out["amount_cents"] = (out["TransactionAmt"] - np.floor(out["TransactionAmt"])).round(3)
    for col in CATEGORICAL_COLUMNS:
        out[col] = out[col].astype("category").cat.codes.astype("int32")
    out["uid"] = build_cardholder_id(frame)
    out["uid_code"] = out["uid"].astype("category").cat.codes.astype(np.int64)
    return out


def build_fraud_feature_bundle(transactions: pd.DataFrame, model: CrdfxModelConfig) -> FraudFeatureBundle:
    """Assemble base, causal, and leaky feature sets with a chronological split and a one-week label gap."""
    encoded = _encode_base(transactions)
    excluded = {"TransactionID", "isFraud", "TransactionDT", "day", "uid", "uid_code"}
    base = tuple(c for c in encoded.columns if c not in excluded)
    causal = build_causal_sequence_features(encoded, model)
    leaky = build_leaky_aggregates(encoded)
    live = build_live_replay_aggregates(encoded).add_suffix("__live")
    frame = pd.concat([encoded, causal, leaky, live], axis=1)
    day = frame["day"].to_numpy()
    train_idx = np.flatnonzero(day < model.train_end_day)
    valid_idx = np.flatnonzero((day >= model.train_end_day) & (day < model.valid_end_day))
    test_idx = np.flatnonzero(day >= model.test_start_day)
    if min(len(train_idx), len(valid_idx), len(test_idx)) == 0:
        raise CrdfxDataError("A chronological split is empty; check the day boundaries.")
    return FraudFeatureBundle(
        frame=frame,
        base_features=base,
        causal_features=base + tuple(causal.columns),
        leaky_features=base + tuple(causal.columns) + tuple(leaky.columns),
        train_idx=train_idx,
        valid_idx=valid_idx,
        test_idx=test_idx,
        n_cardholders=int(frame["uid_code"].nunique()),
    )
