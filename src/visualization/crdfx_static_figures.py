"""300 DPI static Matplotlib figures for CRDFX detection quality, alert economics, and leakage evidence."""

from __future__ import annotations

from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve

from src.core.crdfx_config import PlotThemeConfig
from src.core.crdfx_contracts import CrdfxVisualizationPayload
from src.modeling.fraud_gbdt_models import CAUSAL_MODEL

FIGURE_FILES: tuple[str, ...] = (
    "crdfx_pr_curves_leakage.png",
    "crdfx_alert_economics.png",
    "crdfx_sequence_feature_gain.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean fraud-operations report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_and_leakage(payload: CrdfxVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Test-window precision-recall curves and offline vs live AUC of every model."""
    target = payload.features.frame["isFraud"].to_numpy()[payload.features.test_idx]
    colors = (theme.slate, theme.teal, theme.amber, theme.crimson)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), facecolor=theme.page_bg)
    for (name, scores), color in zip(payload.scores.test_scores.items(), colors):
        precision, recall, _ = precision_recall_curve(target, scores)
        axes[0].plot(recall, precision, color=color, linewidth=1.8, label=name)
    axes[0].axhline(target.mean(), color="#CBD5E1", linestyle=":", label=f"Base rate {100 * target.mean():.2f}%")
    axes[0].set_xlabel("Recall (fraud count)")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("Out-of-Time Precision-Recall (days 152-182)", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=7.5)
    rows = payload.evaluation.detection_rows
    x_pos = np.arange(len(rows))
    axes[1].bar(x_pos, [r.test_pr_auc for r in rows], color=colors[: len(rows)], width=0.6)
    for idx, row in enumerate(rows):
        axes[1].text(idx, row.test_pr_auc + 0.01, f"PR {row.test_pr_auc:.3f}\nAUC {row.test_roc_auc:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([textwrap.fill(r.model_name, 20) for r in rows], fontsize=7.5)
    axes[1].set_ylim(0, 1.2 * max(r.test_pr_auc for r in rows))
    axes[1].set_ylabel("Test PR-AUC")
    axes[1].set_title("Full-History Aggregates: Offline Score vs Live Replay", fontweight="bold", color=theme.navy)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_alert_economics(payload: CrdfxVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Validation savings curve with the chosen threshold, and test outcome of each alert policy."""
    ev = payload.evaluation
    curve = ev.cost_curve_df
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0), facecolor=theme.page_bg)
    axes[0].plot(curve["threshold"], curve["valid_net_savings_usd"] / 1e3, color=theme.navy, linewidth=2)
    axes[0].axvline(ev.cost_optimal_threshold, color=theme.crimson, linestyle="--", label=f"Cost-optimal threshold {ev.cost_optimal_threshold:.3f}")
    axes[0].set_xlabel("Score threshold")
    axes[0].set_ylabel("Net savings on validation window (USD thousands)")
    axes[0].set_title("Threshold Chosen on Validation Economics", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    rows = ev.policy_rows
    x_pos = np.arange(len(rows))
    axes[1].bar(x_pos - 0.2, [r.fraud_amount_recall_pct for r in rows], width=0.4, color=theme.teal, label="Fraud $ recall (%)")
    axes[1].bar(x_pos + 0.2, [r.precision_pct for r in rows], width=0.4, color=theme.amber, label="Alert precision (%)")
    twin = axes[1].twinx()
    twin.plot(x_pos, [r.net_savings_usd / 1e3 for r in rows], color=theme.navy, marker="o", linewidth=2, label="Net savings (USD k)")
    twin.set_ylabel("Net savings on test window (USD thousands)")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([textwrap.fill(r.policy, 14) for r in rows], fontsize=7.5)
    axes[1].set_title(f"Alert Policies on the Test Window ({CAUSAL_MODEL.split(' + ')[0]} + sequence)", fontweight="bold", color=theme.navy)
    handles = axes[1].get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    axes[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=8)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_feature_gain(payload: CrdfxVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Top-20 gain shares of the causal model, sequence features highlighted."""
    importance = payload.scores.importance_df
    top = importance[importance["model_name"] == CAUSAL_MODEL].head(20).iloc[::-1]
    sequence_cols = set(payload.features.causal_features) - set(payload.features.base_features)
    colors = [theme.crimson if f in sequence_cols else theme.slate for f in top["feature"]]
    fig, ax = plt.subplots(figsize=(9.5, 6.5), facecolor=theme.page_bg)
    ax.barh(top["feature"], top["gain_share_pct"], color=colors)
    ax.set_xlabel("Share of total split gain (%)")
    ax.set_title("Top 20 Features of the Causal Model (red = card-holder sequence)", fontweight="bold", color=theme.navy)
    _style_axis(ax, theme)
    _save(fig, theme, out_path)


def render_crdfx_figures(payload: CrdfxVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all three static CRDFX figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    plotters = (_plot_pr_and_leakage, _plot_alert_economics, _plot_feature_gain)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for plotter, path in zip(plotters, paths):
        plotter(payload, theme, path)
    return paths
