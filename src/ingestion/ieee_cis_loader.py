"""IEEE-CIS Fraud Detection CSV ingestion: column-pruned transaction table left-joined with identity."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.core.crdfx_config import IDENTITY_COLUMNS, TRANSACTION_COLUMNS, CrdfxPathConfig
from src.core.crdfx_contracts import CrdfxDataError

DOWNLOAD_HINT = "kaggle competitions download -c ieee-fraud-detection -f <file> (then unzip into data/raw/)"


def _read_columns(path: Path, columns: tuple[str, ...]) -> pd.DataFrame:
    """Read the required columns only and downcast floats to keep 590k x 50 in memory comfortably."""
    if not path.exists():
        raise CrdfxDataError(f"Missing {path.name}. Download with: {DOWNLOAD_HINT}")
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in columns if c not in header]
    if missing:
        raise CrdfxDataError(f"{path.name} lacks columns {missing}")
    frame = pd.read_csv(path, usecols=list(columns))
    float_cols = frame.select_dtypes("float64").columns
    frame[float_cols] = frame[float_cols].astype("float32")
    return frame


def load_ieee_cis_transactions(paths: CrdfxPathConfig) -> pd.DataFrame:
    """Transactions with identity attributes (present for about a quarter of rows), sorted by time."""
    transactions = _read_columns(paths.transaction_csv_path, TRANSACTION_COLUMNS)
    identity = _read_columns(paths.identity_csv_path, IDENTITY_COLUMNS)
    if transactions["TransactionID"].duplicated().any():
        raise CrdfxDataError("TransactionID must be unique.")
    merged = transactions.merge(identity, on="TransactionID", how="left", validate="one_to_one")
    return merged.sort_values("TransactionDT", kind="stable").reset_index(drop=True)
