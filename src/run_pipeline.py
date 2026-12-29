"""Deterministic end-to-end training, calibration, triage, SHAP, and artifact export pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from src.adapters import (
    AdapterName,
    ProxyCostConfig,
    adapt_ieee_cis_df,
    adapt_ulb_creditcard_df,
)
from src.api import DEFAULT_MODEL_BUNDLE_PATH, save_model_bundle
from src.data import (
    ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    DatasetMetadata,
    SchemaValidationError,
    chronological_split,
    generate_synthetic_transactions,
    load_transactions_file,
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


def _load_external_dataset(
    input_csv: Path,
    adapter: AdapterName,
    proxy_config: ProxyCostConfig,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load an external CSV/Parquet dataset using the selected benchmark or generic adapter."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input file not found: {input_csv}")
    if not input_csv.is_file():
        raise ValueError(f"Input path is not a regular file: {input_csv}")

    if adapter == "generic":
        return load_transactions_file(input_csv)

    suffix = input_csv.suffix.lower()
    try:
        if suffix in {".parquet", ".pq"}:
            raw_df = pd.read_parquet(input_csv)
        else:
            raw_df = pd.read_csv(input_csv)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError) as exc:
        raise SchemaValidationError(f"Failed to parse input file '{input_csv}': {exc}") from exc

    if adapter == "ieee_cis":
        return adapt_ieee_cis_df(
            raw_df,
            proxy_config=proxy_config,
            source_name=f"ieee_cis:{input_csv.name}",
        )
    if adapter == "ulb":
        return adapt_ulb_creditcard_df(
            raw_df,
            proxy_config=proxy_config,
            source_name=f"ulb:{input_csv.name}",
        )
    raise ValueError(f"Unsupported adapter: {adapter}")


def run_pipeline(
    *,
    n_samples: int = 10_000,
    seed: int = 42,
    cost_config: CostConfig | None = None,
    output_path: Path | None = DEFAULT_ARTIFACT_PATH,
    input_csv: Path | str | None = None,
    adapter: AdapterName = "generic",
    proxy_config: ProxyCostConfig | None = None,
    model_bundle_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the deterministic triage pipeline and optionally write JSON artifact.

    When `input_csv` is None, runs the canonical deterministic synthetic generator
    (`seed=42`, `is_synthetic=True`) with an unchanged byte-for-byte JSON schema.
    When `input_csv` is supplied, adapts and validates external data (`is_synthetic=False`)
    and records explicit proxy-cost disclosures when benchmark adapters are used.
    """
    config = cost_config or CostConfig()
    resolved_proxy_cfg = proxy_config or ProxyCostConfig()

    if input_csv is None:
        df, metadata = generate_synthetic_transactions(n_samples=n_samples, seed=seed)
    else:
        df, metadata = _load_external_dataset(
            input_csv=Path(input_csv),
            adapter=adapter,
            proxy_config=resolved_proxy_cfg,
        )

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

    data_summary: dict[str, Any] = {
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
    }
    if metadata.cost_assumptions_are_proxies:
        data_summary["adapter"] = adapter
        data_summary["cost_assumptions_are_proxies"] = True
        data_summary["proxy_cost_labels"] = dict(metadata.proxy_cost_labels)

    payload: dict[str, Any] = {
        "data_summary": data_summary,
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

    if model_bundle_path is not None:
        save_model_bundle(
            model=artifacts.selected_model,
            metadata=metadata,
            default_cost_config=config,
            path=model_bundle_path,
        )

    return payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the deterministic Chargeback vs. False-Decline Triage pipeline on the "
            "default synthetic dataset (seed=42) or an external CSV/Parquet dataset."
        )
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=None,
        help="Optional path to an external CSV/Parquet transaction file (sets is_synthetic=False).",
    )
    parser.add_argument(
        "--adapter",
        choices=("ieee_cis", "ulb", "generic"),
        default="generic",
        help="Schema adapter for --input-csv: ieee_cis, ulb, or generic (default: generic).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_PATH,
        help=f"Path to write JSON metrics/policy artifact (default: {DEFAULT_ARTIFACT_PATH}).",
    )
    parser.add_argument(
        "--margin-rate-proxy",
        type=float,
        default=0.30,
        help="Proxy gross margin multiplier for ieee_cis/ulb adapters (default: 0.30).",
    )
    parser.add_argument(
        "--ltv-loss-proxy-multiplier",
        type=float,
        default=0.50,
        help="Proxy LTV loss multiplier on tx_amount for ieee_cis/ulb adapters (default: 0.50).",
    )
    parser.add_argument(
        "--model-bundle-out",
        type=Path,
        default=None,
        help=(
            "Optional path to write serialized joblib model bundle for FastAPI lifespan "
            f"(defaults to {DEFAULT_MODEL_BUNDLE_PATH} on synthetic runs)."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entry point for `python -m src.run_pipeline`."""
    args = _build_arg_parser().parse_args(argv)
    if args.input_csv is None and args.adapter != "generic":
        raise SystemExit("--adapter requires --input-csv to be provided.")

    resolved_bundle_out: Path | None = (
        args.model_bundle_out
        if args.model_bundle_out is not None
        else (DEFAULT_MODEL_BUNDLE_PATH if args.input_csv is None else None)
    )

    try:
        proxy_cfg = ProxyCostConfig(
            margin_rate_proxy=args.margin_rate_proxy,
            ltv_loss_proxy_multiplier=args.ltv_loss_proxy_multiplier,
        )
        payload = run_pipeline(
            output_path=args.output,
            input_csv=args.input_csv,
            adapter=args.adapter,
            proxy_config=proxy_cfg,
            model_bundle_path=resolved_bundle_out,
        )
    except (FileNotFoundError, SchemaValidationError, ValueError) as exc:
        raise SystemExit(f"Pipeline error: {exc}") from exc
    selected_cal = payload["selected_model"]["calibration_method"]
    p3 = payload["policy_comparison_test"]["cost_optimal_3way"]
    mode_label = (
        "SYNTHETIC (is_synthetic=True)"
        if payload["data_summary"]["is_synthetic"]
        else f"EXTERNAL ({args.adapter}, is_synthetic=False)"
    )
    print(f"Wrote deterministic artifact to {args.output} [{mode_label}]")
    print(f"Selected LightGBM calibration: {selected_cal}")
    print(
        f"3-way triage test net cost: ${p3['total_net_cost']:,.2f} "
        f"(savings vs naive 0.5: ${p3['savings_vs_naive_0_5']:,.2f}, "
        f"savings vs approve_all: ${p3['savings_vs_approve_all']:,.2f})"
    )


if __name__ == "__main__":
    main()
