"""Standalone HTML5 Plotly fraud-operations dashboard for CRDFX."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.crdfx_config import PlotThemeConfig
from src.core.crdfx_contracts import CrdfxVisualizationPayload
from src.modeling.fraud_gbdt_models import CAUSAL_MODEL


def generate_crdfx_dashboard(payload: CrdfxVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: daily fraud vs alerts on the test window and the validation savings curve."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame = payload.features.frame.iloc[payload.features.test_idx]
    alerts = payload.scores.test_scores[CAUSAL_MODEL] >= payload.evaluation.cost_optimal_threshold
    daily = pd.DataFrame({"day": frame["day"].to_numpy(), "fraud": frame["isFraud"].to_numpy(), "alert": alerts})
    daily["caught"] = daily["fraud"] & daily["alert"]
    per_day = daily.groupby("day").agg(fraud=("fraud", "sum"), alerts=("alert", "sum"), caught=("caught", "sum"))
    curve = payload.evaluation.cost_curve_df
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Test window: daily frauds, alerts and frauds caught", "Validation net savings vs threshold (USD)"))
    for col, color in (("fraud", theme.crimson), ("alerts", theme.slate), ("caught", theme.teal)):
        fig.add_trace(go.Scatter(x=per_day.index, y=per_day[col], name=col, mode="lines", line={"color": color}), row=1, col=1)
    fig.add_trace(go.Scatter(x=curve["threshold"], y=curve["valid_net_savings_usd"], name="net savings", line={"color": theme.navy}), row=1, col=2)
    fig.update_layout(
        title="CRDFX: IEEE-CIS Card Fraud, Card-Holder Sequences & Cost-Sensitive Alerting",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=560,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
