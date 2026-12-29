"""Interactive Streamlit console for Chargeback vs. False-Decline 3-Way Triage."""

from __future__ import annotations

import hashlib
import io
import sys
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure repository root is importable when hosted on Streamlit Community Cloud
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.adapters import (  # noqa: E402
    AdapterName,
    ProxyCostConfig,
    adapt_ieee_cis_df,
    adapt_ulb_creditcard_df,
)
from src.data import (  # noqa: E402
    ID_COLUMN,
    SHIPPING_COST_COLUMN,
    TARGET_COLUMN,
    ChronologicalSplits,
    DatasetMetadata,
    SchemaValidationError,
    chronological_split,
    generate_synthetic_transactions,
    load_transactions_file,
)
from src.explain import FraudShapExplainer  # noqa: E402
from src.triage import (  # noqa: E402
    CostConfig,
    TrainingArtifacts,
    compare_policies,
    compute_calibration_bins,
    compute_expected_costs,
    route_transactions,
    train_and_calibrate_models,
)


@dataclass
class ConsoleBundle:
    """Cached dataset splits, trained calibrated risk model, and TreeSHAP explainer."""

    metadata: DatasetMetadata
    splits: ChronologicalSplits
    artifacts: TrainingArtifacts
    explainer: FraudShapExplainer


@st.cache_resource(show_spinner="Generating synthetic data and fitting calibrated risk model...")
def load_synthetic_bundle(n_samples: int = 10_000, seed: int = 42) -> ConsoleBundle:
    """Build and cache the default synthetic transaction triage bundle."""
    df, metadata = generate_synthetic_transactions(n_samples=n_samples, seed=seed)
    splits = chronological_split(df, train_frac=0.60, val_frac=0.20, test_frac=0.20)
    artifacts = train_and_calibrate_models(splits, seed=seed)
    explainer = FraudShapExplainer(artifacts.selected_model)
    return ConsoleBundle(
        metadata=metadata,
        splits=splits,
        artifacts=artifacts,
        explainer=explainer,
    )


@st.cache_resource(show_spinner="Validating upload and fitting calibrated risk model...")
def load_uploaded_bundle(
    file_bytes: bytes,
    filename: str,
    content_hash: str,
    adapter: AdapterName = "generic",
) -> ConsoleBundle:
    """Validate an uploaded CSV/Parquet dataset and fit a fresh chronological risk model."""
    _ = content_hash  # Included in cache key for explicit content-based invalidation
    if adapter == "generic":
        df, metadata = load_transactions_file(io.BytesIO(file_bytes), filename=filename)
    else:
        raw_df = (
            pd.read_parquet(io.BytesIO(file_bytes))
            if filename.lower().endswith((".parquet", ".pq"))
            else pd.read_csv(io.BytesIO(file_bytes))
        )
        if adapter == "ieee_cis":
            df, metadata = adapt_ieee_cis_df(
                raw_df,
                proxy_config=ProxyCostConfig(),
                source_name=f"ieee_cis:{filename}",
            )
        else:
            df, metadata = adapt_ulb_creditcard_df(
                raw_df,
                proxy_config=ProxyCostConfig(),
                source_name=f"ulb:{filename}",
            )
    splits = chronological_split(df, train_frac=0.60, val_frac=0.20, test_frac=0.20)
    artifacts = train_and_calibrate_models(splits, seed=42)
    explainer = FraudShapExplainer(artifacts.selected_model)
    return ConsoleBundle(
        metadata=metadata,
        splits=splits,
        artifacts=artifacts,
        explainer=explainer,
    )


def _render_calibration_chart(splits: ChronologicalSplits, artifacts: TrainingArtifacts) -> None:
    """Plot held-out test reliability curves comparing calibrated vs uncalibrated LightGBM."""
    y_test = splits.test[TARGET_COLUMN].to_numpy()
    sel_name = f"LightGBM ({artifacts.selected_calibration_method})"
    sel_bins = compute_calibration_bins(y_test, artifacts.test_probabilities["selected"], n_bins=10)
    uncal_bins = compute_calibration_bins(
        y_test, artifacts.test_probabilities["lightgbm_uncalibrated"], n_bins=10
    )

    rows: list[dict[str, object]] = []
    for entry in sel_bins:
        rows.append(
            {
                "Model": sel_name,
                "Mean Predicted Fraud Prob": float(entry["mean_predicted_prob"]),
                "Empirical Fraud Rate": float(entry["empirical_fraud_rate"]),
                "Orders in Bin": int(entry["count"]),
            }
        )
    for entry in uncal_bins:
        rows.append(
            {
                "Model": "LightGBM (uncalibrated)",
                "Mean Predicted Fraud Prob": float(entry["mean_predicted_prob"]),
                "Empirical Fraud Rate": float(entry["empirical_fraud_rate"]),
                "Orders in Bin": int(entry["count"]),
            }
        )

    cal_df = pd.DataFrame(rows)
    diag_df = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})

    diagonal = (
        alt.Chart(diag_df)
        .mark_line(strokeDash=[5, 5], color="#888888")
        .encode(
            x=alt.X(
                "x:Q",
                title="Mean Predicted Fraud Probability",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=alt.Y(
                "y:Q",
                title="Empirical Fraud Rate",
                scale=alt.Scale(domain=[0, 1]),
            ),
        )
    )
    curves = (
        alt.Chart(cal_df)
        .mark_line(point=True)
        .encode(
            x="Mean Predicted Fraud Prob:Q",
            y="Empirical Fraud Rate:Q",
            color="Model:N",
            tooltip=[
                "Model:N",
                alt.Tooltip("Mean Predicted Fraud Prob:Q", format=".3f"),
                alt.Tooltip("Empirical Fraud Rate:Q", format=".3f"),
                "Orders in Bin:Q",
            ],
        )
    )
    chart = (diagonal + curves).properties(height=320, title="Held-Out Test Calibration Curve")
    st.altair_chart(chart, use_container_width=True)


def _render_policy_cost_chart(policy_rows: pd.DataFrame) -> None:
    """Plot total net cost comparison across triage policies."""
    policy_order = [
        "approve_all",
        "naive_threshold_0.5",
        "cost_optimal_2way",
        "cost_optimal_3way",
    ]
    chart = (
        alt.Chart(policy_rows)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Policy:N", sort=policy_order),
            y=alt.Y("Total Net Cost ($):Q"),
            color=alt.Color("Policy:N", legend=None),
            tooltip=[
                "Policy:N",
                alt.Tooltip("Total Net Cost ($):Q", format=",.2f"),
                alt.Tooltip("Total Net Margin ($):Q", format=",.2f"),
                alt.Tooltip("Savings vs Naive 0.5 ($):Q", format=",.2f"),
            ],
        )
        .properties(height=320, title="Held-Out Test Total Net Cost by Policy")
    )
    st.altair_chart(chart, use_container_width=True)


def _render_order_cost_curve(tx_row: pd.Series, prob: float, config: CostConfig) -> None:
    """Plot exact expected-cost curves over p in [0, 1] for the inspected transaction."""
    p_grid = np.linspace(0.0, 1.0, 101)
    shipping = float(tx_row[SHIPPING_COST_COLUMN]) if SHIPPING_COST_COLUMN in tx_row.index else 0.0
    costs = compute_expected_costs(
        fraud_prob=p_grid,
        tx_amount=float(tx_row["tx_amount"]),
        estimated_margin=float(tx_row["estimated_margin"]),
        estimated_ltv_loss=float(tx_row["estimated_ltv_loss"]),
        config=config,
        shipping_cost=shipping,
    )
    curve_df = pd.DataFrame(
        {
            "Fraud Probability (p)": np.concatenate([p_grid, p_grid, p_grid]),
            "Expected Cost ($)": np.concatenate(
                [costs["auto_approve"], costs["manual_review"], costs["auto_block"]]
            ),
            "Action": (
                ["auto_approve"] * len(p_grid)
                + ["manual_review"] * len(p_grid)
                + ["auto_block"] * len(p_grid)
            ),
        }
    )

    lines = (
        alt.Chart(curve_df)
        .mark_line()
        .encode(
            x=alt.X("Fraud Probability (p):Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Expected Cost ($):Q"),
            color="Action:N",
            tooltip=[
                "Action:N",
                alt.Tooltip("Fraud Probability (p):Q", format=".2f"),
                alt.Tooltip("Expected Cost ($):Q", format=",.2f"),
            ],
        )
    )
    marker = (
        alt.Chart(pd.DataFrame({"p": [prob]}))
        .mark_rule(color="#d62728", strokeDash=[4, 4], strokeWidth=2)
        .encode(x="p:Q")
    )
    chart = (lines + marker).properties(
        height=280,
        title="Expected Cost Curves vs. Calibrated Fraud Probability (Red Line = This Order)",
    )
    st.altair_chart(chart, use_container_width=True)


def main() -> None:
    """Render the interactive Chargeback vs. False-Decline Triage Console."""
    st.set_page_config(
        page_title="Chargeback vs. False-Decline Triage Service",
        layout="wide",
    )

    st.title("Chargeback vs. False-Decline Triage Service")
    st.caption(
        "Calibrated payment risk modeling + exact expected-cost 3-way routing "
        "(auto_approve / manual_review / auto_block) with TreeSHAP reason codes."
    )

    # Sidebar: data upload & cost controls
    st.sidebar.header("1. Transaction Data")
    upload_adapter: AdapterName = st.sidebar.selectbox(
        "Upload Schema Adapter",
        options=["generic", "ieee_cis", "ulb"],
        index=0,
        key="upload_adapter",
        help="Use 'generic' for pre-auth schema files, or 'ieee_cis'/'ulb' for benchmark CSVs.",
    )
    uploaded_file = st.sidebar.file_uploader(
        "Upload pre-authorization CSV or Parquet",
        type=["csv", "parquet"],
        help="Must match the selected adapter schema with zero post-auth leakage columns.",
    )

    upload_error: str | None = None
    bundle: ConsoleBundle
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        try:
            bundle = load_uploaded_bundle(
                raw_bytes,
                uploaded_file.name,
                digest,
                adapter=upload_adapter,
            )
        except (SchemaValidationError, ValueError) as exc:
            upload_error = str(exc)
            bundle = load_synthetic_bundle()
    else:
        bundle = load_synthetic_bundle()

    # Prominent data-mode banner
    if upload_error is not None:
        st.error(f"Uploaded file rejected by schema validator: {upload_error}")

    if bundle.metadata.is_synthetic:
        st.warning(
            f"**SYNTHETIC DATA MODE (is_synthetic=True)** — Using deterministic synthetic "
            f"e-commerce transaction logs (seed={bundle.metadata.seed}, "
            f"n={bundle.metadata.n_rows:,}, fraud rate={bundle.metadata.fraud_rate:.2%}). "
            "Upload a valid CSV or Parquet file in the sidebar to evaluate external data."
        )
    else:
        st.success(
            f"**UPLOADED DATA MODE (is_synthetic=False)** — Loaded `{bundle.metadata.source_name}` "
            f"(n={bundle.metadata.n_rows:,}, fraud rate={bundle.metadata.fraud_rate:.2%})."
        )
        if bundle.metadata.cost_assumptions_are_proxies:
            st.info(
                "**PROXY COST ASSUMPTIONS ACTIVE:** `estimated_margin` and "
                "`estimated_ltv_loss` are synthesized proxy multipliers for this benchmark "
                "dataset, not true merchant economics."
            )

    st.sidebar.header("2. Asymmetric Cost Controls")
    chargeback_fee = st.sidebar.slider(
        "Chargeback Fee ($)",
        min_value=0.0,
        max_value=100.0,
        value=15.0,
        step=1.0,
        key="chargeback_fee",
    )
    review_cost = st.sidebar.slider(
        "Manual Review Cost ($)",
        min_value=0.0,
        max_value=40.0,
        value=6.0,
        step=0.5,
        key="review_cost",
    )
    ltv_loss_multiplier = st.sidebar.slider(
        "LTV Loss Multiplier",
        min_value=0.0,
        max_value=3.0,
        value=1.0,
        step=0.1,
        key="ltv_loss_multiplier",
    )
    review_accuracy = st.sidebar.slider(
        "Manual Review Accuracy",
        min_value=0.55,
        max_value=1.00,
        value=0.85,
        step=0.01,
        key="review_accuracy",
    )

    config = CostConfig(
        chargeback_fee=float(chargeback_fee),
        review_cost=float(review_cost),
        review_accuracy=float(review_accuracy),
        ltv_loss_multiplier=float(ltv_loss_multiplier),
    )

    test_df = bundle.splits.test
    test_probs = bundle.artifacts.test_probabilities["selected"]
    policies = compare_policies(test_df, test_probs, config)
    routed_3way = route_transactions(test_df, test_probs, config, policy="cost_optimal_3way")

    p3 = policies["cost_optimal_3way"]
    selected_test_metrics = bundle.artifacts.test_metrics[
        f"lightgbm_{bundle.artifacts.selected_calibration_method}"
    ]

    # Top-level KPI metrics
    kpi_cols = st.columns(5)
    kpi_cols[0].metric("Auto-Approve", f"{p3.bucket_counts['auto_approve']:,}")
    kpi_cols[1].metric("Manual Review", f"{p3.bucket_counts['manual_review']:,}")
    kpi_cols[2].metric("Auto-Block", f"{p3.bucket_counts['auto_block']:,}")
    kpi_cols[3].metric(
        "Savings vs. Naive 0.5",
        f"${p3.savings_vs_naive_0_5:,.2f}",
        delta=f"vs 2-way: ${p3.savings_vs_2way:,.2f}",
    )
    kpi_cols[4].metric(
        "3-Way Net Cost",
        f"${p3.total_net_cost:,.2f}",
        delta=f"Brier: {selected_test_metrics.brier_score:.4f}",
        delta_color="off",
    )

    # Policy Comparison Table & Visuals
    st.subheader("Policy & Calibration Performance (Held-Out Chronological Test Set)")
    policy_table = pd.DataFrame(
        [
            {
                "Policy": name,
                "Auto-Approve": ev.bucket_counts["auto_approve"],
                "Manual Review": ev.bucket_counts["manual_review"],
                "Auto-Block": ev.bucket_counts["auto_block"],
                "Total Net Cost ($)": round(ev.total_net_cost, 2),
                "Total Net Margin ($)": round(ev.total_net_margin, 2),
                "Savings vs Approve All ($)": round(ev.savings_vs_approve_all, 2),
                "Savings vs Naive 0.5 ($)": round(ev.savings_vs_naive_0_5, 2),
                "Savings vs 2-Way ($)": round(ev.savings_vs_2way, 2),
            }
            for name, ev in policies.items()
        ]
    )
    st.dataframe(policy_table, use_container_width=True, hide_index=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        _render_policy_cost_chart(policy_table)
    with chart_col2:
        _render_calibration_chart(bundle.splits, bundle.artifacts)

    # Model Quality Comparison
    with st.expander("Held-Out Model & Calibration Comparison", expanded=False):
        model_rows = [
            {
                "Model": model_name,
                "ROC-AUC": round(m.roc_auc, 4),
                "PR-AUC": round(m.pr_auc, 4),
                "Brier Score": round(m.brier_score, 5),
                "Log-Loss": round(m.log_loss, 5),
                "TP @ 0.5": m.confusion_matrix_at_0_5["tp"],
                "FP @ 0.5": m.confusion_matrix_at_0_5["fp"],
                "FN @ 0.5": m.confusion_matrix_at_0_5["fn"],
                "TN @ 0.5": m.confusion_matrix_at_0_5["tn"],
            }
            for model_name, m in bundle.artifacts.test_metrics.items()
        ]
        st.dataframe(pd.DataFrame(model_rows), use_container_width=True, hide_index=True)

    # Transaction Inspector with SHAP Reason Codes
    st.subheader("Transaction Inspector & SHAP Reason Codes")
    insp_col1, insp_col2 = st.columns([1, 2])
    with insp_col1:
        bucket_filter = st.selectbox(
            "Filter by Assigned Bucket",
            options=[
                "Flagged (Review + Block)",
                "auto_block",
                "manual_review",
                "auto_approve",
                "All",
            ],
            index=0,
            key="bucket_filter",
        )

    if bucket_filter == "Flagged (Review + Block)":
        filtered_routed = routed_3way[
            routed_3way["assigned_bucket"].isin(["manual_review", "auto_block"])
        ]
    elif bucket_filter == "All":
        filtered_routed = routed_3way
    else:
        filtered_routed = routed_3way[routed_3way["assigned_bucket"] == bucket_filter]

    if filtered_routed.empty:
        filtered_routed = routed_3way

    filtered_sorted = filtered_routed.sort_values(
        by=["calibrated_fraud_prob", ID_COLUMN],
        ascending=[False, True],
        kind="mergesort",
    )
    tx_options = filtered_sorted[ID_COLUMN].tolist()

    with insp_col2:
        selected_tx_id = st.selectbox(
            "Inspect Transaction ID (sorted by calibrated risk)",
            options=tx_options,
            index=0,
            key="selected_tx_id",
        )

    tx_idx = int(test_df.index[test_df[ID_COLUMN] == selected_tx_id][0])
    tx_row = test_df.iloc[tx_idx]
    rt_row = routed_3way.iloc[tx_idx]
    tx_prob = float(rt_row["calibrated_fraud_prob"])
    tx_bucket = str(rt_row["assigned_bucket"])

    detail_cols = st.columns(4)
    detail_cols[0].metric("Calibrated Fraud Prob", f"{tx_prob:.2%}")
    detail_cols[1].metric("Assigned Bucket", tx_bucket)
    detail_cols[2].metric("Order Amount", f"${float(tx_row['tx_amount']):,.2f}")
    detail_cols[3].metric(
        "Optimal Expected Cost",
        f"${float(rt_row['chosen_expected_cost']):,.2f}",
    )

    breakdown_col, shap_col = st.columns(2)
    with breakdown_col:
        st.markdown("**Expected Cost Breakdown**")
        cost_breakdown = pd.DataFrame(
            [
                {
                    "Action": "auto_approve",
                    "Expected Cost ($)": round(float(rt_row["cost_auto_approve"]), 2),
                    "Selected": "YES" if tx_bucket == "auto_approve" else "",
                },
                {
                    "Action": "manual_review",
                    "Expected Cost ($)": round(float(rt_row["cost_manual_review"]), 2),
                    "Selected": "YES" if tx_bucket == "manual_review" else "",
                },
                {
                    "Action": "auto_block",
                    "Expected Cost ($)": round(float(rt_row["cost_auto_block"]), 2),
                    "Selected": "YES" if tx_bucket == "auto_block" else "",
                },
            ]
        )
        st.dataframe(cost_breakdown, use_container_width=True, hide_index=True)
        st.caption(
            f"Thresholds for this order: p_low={float(rt_row['p_low_threshold']):.3f}, "
            f"p_2way={float(rt_row['p_2way_threshold']):.3f}, "
            f"p_high={float(rt_row['p_high_threshold']):.3f}"
        )
        _render_order_cost_curve(tx_row, tx_prob, config)

    with shap_col:
        st.markdown("**Top-5 SHAP Reason Codes**")
        explanation = bundle.explainer.explain_single(
            row=tx_row,
            calibrated_fraud_prob=tx_prob,
            assigned_bucket=tx_bucket,
            top_k=5,
        )
        shap_rows = [
            {
                "Feature": rc.feature,
                "Value": round(rc.feature_value, 4),
                "SHAP (log-odds)": round(rc.shap_value, 4),
                "Driver": "Increases Risk" if rc.direction == "increases_risk" else "Reduces Risk",
                "Reason Code": rc.reason_code,
            }
            for rc in explanation.top_reason_codes
        ]
        st.dataframe(pd.DataFrame(shap_rows), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
