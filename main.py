"""End-to-end CLI orchestrator for CRDFX: Card Fraud Sequences & Cost-Sensitive Alerting (IEEE-CIS)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.crdfx_config import CrdfxPipelineConfig
from src.core.crdfx_contracts import CrdfxVisualizationPayload
from src.evaluation.cost_sensitive_policy import build_crdfx_evaluation_report
from src.features.card_sequence_features import build_fraud_feature_bundle
from src.ingestion.ieee_cis_loader import load_ieee_cis_transactions
from src.modeling.fraud_gbdt_models import BASE_MODEL, CAUSAL_MODEL, build_fraud_model_scores
from src.visualization.crdfx_plotly_dashboard import generate_crdfx_dashboard
from src.visualization.crdfx_static_figures import FIGURE_FILES, render_crdfx_figures


def _serialize_results(payload: CrdfxVisualizationPayload, config: CrdfxPipelineConfig) -> dict:
    """Serialize data audit, detection metrics, alert economics, and leakage KPIs."""
    fb, ev = payload.features, payload.evaluation
    frame = fb.frame
    detection = {r.model_name: r for r in ev.detection_rows}
    optimal = ev.policy_rows[0]
    importance = payload.scores.importance_df
    return {
        "project": "CRDFX",
        "dataset": {
            "source": "IEEE-CIS Fraud Detection (Kaggle, Vesta): train_transaction + train_identity",
            "transactions": int(len(frame)),
            "fraud_rate_pct": round(100 * float(frame["isFraud"].mean()), 3),
            "reconstructed_cardholders": fb.n_cardholders,
            "train_rows_days_0_119": int(len(fb.train_idx)),
            "valid_rows_days_120_144": int(len(fb.valid_idx)),
            "test_rows_days_152_182": int(len(fb.test_idx)),
            "test_fraud_amount_usd": ev.test_fraud_amount_usd,
        },
        "primary_kpis": {
            "base_test_pr_auc": detection[BASE_MODEL].test_pr_auc,
            "causal_test_pr_auc": detection[CAUSAL_MODEL].test_pr_auc,
            "causal_test_roc_auc": detection[CAUSAL_MODEL].test_roc_auc,
            "causal_amount_recall_at_1pct_alerts": detection[CAUSAL_MODEL].amount_recall_at_1pct_alerts,
            "cost_optimal_threshold": ev.cost_optimal_threshold,
            "cost_optimal_alert_rate_pct": optimal.alert_rate_pct,
            "cost_optimal_amount_recall_pct": optimal.fraud_amount_recall_pct,
            "cost_optimal_net_savings_usd": optimal.net_savings_usd,
            "leak_gap_auc_valid": ev.valid_leak_gap_auc,
            "leak_gap_auc_test": ev.test_leak_gap_auc,
        },
        "detection": [asdict(r) for r in ev.detection_rows],
        "alert_policies": [asdict(r) for r in ev.policy_rows],
        "causal_top15_gain": importance[importance["model_name"] == CAUSAL_MODEL].head(15)[["feature", "gain_share_pct"]].round(3).to_dict(orient="records"),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_crdfx_pipeline(config: CrdfxPipelineConfig) -> dict:
    """Run all six CRDFX stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Loading IEEE-CIS transactions & identity (590,540 rows)...")
    transactions = load_ieee_cis_transactions(config.paths)

    print("[2/6] Reconstructing card-holders, past-only velocity features & full-history aggregates...")
    features = build_fraud_feature_bundle(transactions, config.model)

    print("[3/6] Training base / causal-sequence / full-history LightGBM on days 0-119 (early stop on 120-144)...")
    scores = build_fraud_model_scores(features, config.model)

    print("[4/6] Out-of-time evaluation (days 152-182), cost-optimal threshold, alert budgets & leakage gap...")
    evaluation = build_crdfx_evaluation_report(features, scores, config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = CrdfxVisualizationPayload(features=features, scores=scores, evaluation=evaluation)
    render_crdfx_figures(payload, config.theme, config.paths.images_dir)
    generate_crdfx_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for CRDFX."""
    config = CrdfxPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_crdfx_pipeline(config)["primary_kpis"]
    print(
        f"Completed CRDFX | PR-AUC base={kpis['base_test_pr_auc']:.4f} causal={kpis['causal_test_pr_auc']:.4f} "
        f"| Savings=${kpis['cost_optimal_net_savings_usd']:,.0f} | Leak gap AUC={kpis['leak_gap_auc_test']:.4f}"
    )


if __name__ == "__main__":
    main()
