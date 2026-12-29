"""Deterministic end-to-end training, calibration, triage, SHAP, and artifact export pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.data import (
    ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    chronological_split,
    generate_synthetic_transactions,
)
from src.explain import FraudShapExplainer
from src.triage import (
    ClassificationMetrics,
    CostConfig,
    PolicyEvaluation,
    compare_policies,
    compute_calibration_bins,
    route_transactions,
    train_and_calibrate_models,
)

DEFAULT_ARTIFACT_PATH = Path("artifacts/metrics_and_policy.json")


def _r6(value: float) -> float:
    return round(float(value), 6)


def _r2(value: float) -> float:
    return round(float(value), 2)


def _serialize_classification_metrics(metrics: ClassificationMetrics) -> dict[str, Any]:
    return {
        "roc_auc": _r6(metrics.roc_auc),
        "pr_auc": _r6(metrics.pr_auc),
        "brier_score": _r6(metrics.brier_score),
        "log_loss": _r6(metrics.log_loss),
        "confusion_matrix_at_0_5": dict(metrics.confusion_matrix_at_0_5),
    }


def _serialize_policy_evaluation(evaluation: PolicyEvaluation) -> dict[str, Any]:
    return {
        "bucket_counts": dict(evaluation.bucket_counts),
        "total_net_cost": _r2(evaluation.total_net_cost),
        "total_net_margin": _r2(evaluation.total_net_margin),
        "oracle_max_margin": _r2(evaluation.oracle_max_margin),
        "savings_vs_approve_all": _r2(evaluation.savings_vs_approve_all),
        "savings_vs_naive_0_5": _r2(evaluation.savings_vs_naive_0_5),
        "savings_vs_2way": _r2(evaluation.savings_vs_2way),
        "expected_fraud_loss": _r2(evaluation.expected_fraud_loss),
        "expected_false_decline_loss": _r2(evaluation.expected_false_decline_loss),
        "manual_review_spend": _r2(evaluation.manual_review_spend),
    }


def run_pipeline(
    *,
    n_samples: int = 10_000,
    seed: int = 42,
    cost_config: CostConfig | None = None,
    output_path: Path | None = DEFAULT_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Execute the deterministic triage pipeline and optionally write JSON artifact."""
    config = cost_config or CostConfig()

    df, metadata = generate_synthetic_transactions(n_samples=n_samples, seed=seed)
    splits = chronological_split(df, train_frac=0.60, val_frac=0.20, test_frac=0.20)
    artifacts = train_and_calibrate_models(splits, seed=seed)

    test_probs = artifacts.test_probabilities["selected"]
    policy_comparison = compare_policies(splits.test, test_probs, config)
    routed_3way = route_transactions(
        splits.test,
        test_probs,
        config,
        policy="cost_optimal_3way",
    )

    calibration_bins = compute_calibration_bins(
        y_true=splits.test[TARGET_COLUMN].to_numpy(),
        y_prob=test_probs,
        n_bins=10,
    )
    serialized_bins = [
        {
            "bin_lower": float(b["bin_lower"]),
            "bin_upper": float(b["bin_upper"]),
            "count": int(b["count"]),
            "mean_predicted_prob": _r6(float(b["mean_predicted_prob"])),
            "empirical_fraud_rate": _r6(float(b["empirical_fraud_rate"])),
        }
        for b in calibration_bins
    ]

    # Select deterministic sample of flagged orders (up to 3 auto_block + 3 manual_review)
    combined = splits.test.copy()
    combined["assigned_bucket"] = routed_3way["assigned_bucket"].to_numpy()
    combined["calibrated_fraud_prob"] = routed_3way["calibrated_fraud_prob"].to_numpy()

    selected_indices: list[int] = []
    for bucket in ("auto_block", "manual_review"):
        bucket_rows = combined[combined["assigned_bucket"] == bucket].sort_values(
            by=["calibrated_fraud_prob", ID_COLUMN],
            ascending=[False, True],
            kind="mergesort",
        )
        selected_indices.extend(bucket_rows.index[:3].tolist())

    explainer = FraudShapExplainer(artifacts.selected_model)
    sample_df = splits.test.loc[selected_indices].reset_index(drop=True)
    sample_routed = routed_3way.loc[selected_indices].reset_index(drop=True)
    explanations = explainer.explain_transactions(sample_df, sample_routed, top_k=5)

    serialized_explanations: list[dict[str, Any]] = []
    for idx, exp in enumerate(explanations):
        tx_row = sample_df.iloc[idx]
        rt_row = sample_routed.iloc[idx]
        serialized_explanations.append(
            {
                "transaction_id": exp.transaction_id,
                "assigned_bucket": exp.assigned_bucket,
                "actual_is_fraud": int(tx_row[TARGET_COLUMN]),
                "tx_amount": _r2(float(tx_row["tx_amount"])),
                "calibrated_fraud_prob": _r6(exp.calibrated_fraud_prob),
                "expected_costs": {
                    "auto_approve": _r2(float(rt_row["cost_auto_approve"])),
                    "manual_review": _r2(float(rt_row["cost_manual_review"])),
                    "auto_block": _r2(float(rt_row["cost_auto_block"])),
                },
                "top_5_reason_codes": [
                    {
                        "feature": rc.feature,
                        "feature_value": _r6(rc.feature_value),
                        "shap_value": _r6(rc.shap_value),
                        "direction": rc.direction,
                        "reason_code": rc.reason_code,
                    }
                    for rc in exp.top_reason_codes
                ],
            }
        )

    payload: dict[str, Any] = {
        "data_summary": {
            "is_synthetic": metadata.is_synthetic,
            "source_name": metadata.source_name,
            "seed": metadata.seed,
            "n_total": metadata.n_rows,
            "n_train": len(splits.train),
            "n_val": len(splits.val),
            "n_test": len(splits.test),
            "fraud_rate_total": _r6(metadata.fraud_rate),
            "fraud_rate_train": _r6(float(splits.train[TARGET_COLUMN].mean())),
            "fraud_rate_val": _r6(float(splits.val[TARGET_COLUMN].mean())),
            "fraud_rate_test": _r6(float(splits.test[TARGET_COLUMN].mean())),
            "split_boundaries": {
                "train_start": splits.train[TIMESTAMP_COLUMN].min().isoformat(),
                "train_end": splits.train[TIMESTAMP_COLUMN].max().isoformat(),
                "val_start": splits.val[TIMESTAMP_COLUMN].min().isoformat(),
                "val_end": splits.val[TIMESTAMP_COLUMN].max().isoformat(),
                "test_start": splits.test[TIMESTAMP_COLUMN].min().isoformat(),
                "test_end": splits.test[TIMESTAMP_COLUMN].max().isoformat(),
            },
        },
        "cost_parameters": {
            "chargeback_fee": _r2(config.chargeback_fee),
            "review_cost": _r2(config.review_cost),
            "review_accuracy": _r6(config.review_accuracy),
            "ltv_loss_multiplier": _r6(config.ltv_loss_multiplier),
        },
        "model_comparison_val": {
            model_name: {
                "brier_score": _r6(metrics["brier_score"]),
                "log_loss": _r6(metrics["log_loss"]),
            }
            for model_name, metrics in artifacts.val_calibration_metrics.items()
        },
        "selected_model": {
            "model_family": "lightgbm",
            "calibration_method": artifacts.selected_calibration_method,
            "selection_criterion": "lowest_validation_oof_log_loss",
        },
        "model_comparison_test": {
            model_name: _serialize_classification_metrics(metrics)
            for model_name, metrics in artifacts.test_metrics.items()
        },
        "policy_comparison_test": {
            policy_name: _serialize_policy_evaluation(evaluation)
            for policy_name, evaluation in policy_comparison.items()
        },
        "calibration_bins_test": serialized_bins,
        "sample_flagged_explanations": serialized_explanations,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(payload, indent=2) + "\n"
        output_path.write_text(serialized, encoding="utf-8")

    return payload


def main() -> None:
    """CLI entry point for `python -m src.run_pipeline`."""
    payload = run_pipeline(output_path=DEFAULT_ARTIFACT_PATH)
    selected_cal = payload["selected_model"]["calibration_method"]
    p3 = payload["policy_comparison_test"]["cost_optimal_3way"]
    print(f"Wrote deterministic artifact to {DEFAULT_ARTIFACT_PATH}")
    print(f"Selected LightGBM calibration: {selected_cal}")
    print(
        f"3-way triage test net cost: ${p3['total_net_cost']:,.2f} "
        f"(savings vs naive 0.5: ${p3['savings_vs_naive_0_5']:,.2f}, "
        f"savings vs approve_all: ${p3['savings_vs_approve_all']:,.2f})"
    )


if __name__ == "__main__":
    main()
