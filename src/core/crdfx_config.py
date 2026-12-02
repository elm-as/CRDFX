"""Frozen configuration dataclasses and fraud-economics constants for CRDFX."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TRANSACTION_COLUMNS: tuple[str, ...] = (
    "TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "dist1",
    "P_emaildomain", "R_emaildomain",
    "C1", "C2", "C5", "C6", "C9", "C11", "C13", "C14",
    "D1", "D2", "D3", "D4", "D10", "D11", "D15",
    "M4", "M5", "M6",
    "V45", "V87", "V258", "V283", "V294", "V307", "V310", "V312", "V317",
)
IDENTITY_COLUMNS: tuple[str, ...] = ("TransactionID", "id_01", "id_02", "id_19", "id_20", "id_31", "DeviceType", "DeviceInfo")
CATEGORICAL_COLUMNS: tuple[str, ...] = (
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", "M4", "M5", "M6", "id_31", "DeviceType", "DeviceInfo",
)


@dataclass(frozen=True)
class CrdfxPathConfig:
    """Filesystem paths for the IEEE-CIS tables, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    transaction_csv_path: Path
    identity_csv_path: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class CrdfxModelConfig:
    """Chronological split, velocity windows, booster, and alert-economics parameters."""

    train_end_day: int = 120
    valid_end_day: int = 145
    test_start_day: int = 152
    velocity_windows_hours: tuple[int, ...] = (1, 24, 168)
    lgbm_learning_rate: float = 0.04
    lgbm_num_leaves: int = 127
    lgbm_max_rounds: int = 2500
    review_cost_usd: float = 4.0
    false_alarm_friction_usd: float = 6.0
    alert_budgets_pct: tuple[float, ...] = (0.5, 1.0, 2.0, 5.0)
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional fraud-operations palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class CrdfxPipelineConfig:
    """Master immutable configuration for CRDFX."""

    paths: CrdfxPathConfig
    model: CrdfxModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> CrdfxPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw = root / "data" / "raw"
        artifacts = root / "artifacts"
        paths = CrdfxPathConfig(
            project_root=root,
            raw_dir=raw,
            artifacts_dir=artifacts,
            images_dir=root / "images",
            transaction_csv_path=raw / "train_transaction.csv",
            identity_csv_path=raw / "train_identity.csv",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=CrdfxModelConfig(), theme=PlotThemeConfig())
