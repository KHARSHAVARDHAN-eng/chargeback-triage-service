"""Comprehensive test suite for Chargeback vs. False-Decline Triage Service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.adapters import (
    ProxyCostConfig,
    adapt_ieee_cis_df,
    adapt_ulb_creditcard_df,
)
from src.api import ScoringService, create_app, parse_allowed_origins, save_model_bundle
from src.data import (
    ID_COLUMN,
    PRE_AUTH_FEATURE_COLUMNS,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    LeakageColumnError,
    SchemaValidationError,
    chronological_split,
    generate_synthetic_transactions,
    load_transactions_file,
    validate_transactions_df,
)
from src.explain import FraudShapExplainer
from src.run_pipeline import DEFAULT_ARTIFACT_PATH, main as run_pipeline_main, run_pipeline
from src.triage import (
    CostConfig,
    compare_policies,
    compute_cost_thresholds,
    compute_expected_costs,
    evaluate_policy_realized,
    route_transactions,
    train_and_calibrate_models,
)


@pytest.fixture(scope="module")
def synthetic_dataset() -> tuple[pd.DataFrame, object]:
    """Generate the canonical deterministic 10,000-row synthetic dataset once per module."""
    return generate_synthetic_transactions(n_samples=10_000, seed=42)


@pytest.fixture(scope="module")
def trained_bundle(synthetic_dataset: tuple[pd.DataFrame, object]) -> dict[str, object]:
    """Train and calibrate models once for downstream modeling/policy/SHAP tests."""
    df, _ = synthetic_dataset
    splits = chronological_split(df, train_frac=0.60, val_frac=0.20, test_frac=0.20)
    artifacts = train_and_calibrate_models(splits, seed=42)
    return {"df": df, "splits": splits, "artifacts": artifacts}


# ---------------------------------------------------------------------------
# 1. Schema validation & external CSV / Parquet upload tests
# ---------------------------------------------------------------------------


def test_synthetic_generator_contract_and_imbalance(
    synthetic_dataset: tuple[pd.DataFrame, object],
) -> None:
    df, meta = synthetic_dataset
    assert len(df) == 10_000
    assert getattr(meta, "is_synthetic") is True
    assert getattr(meta, "seed") == 42
    fraud_rate = float(df[TARGET_COLUMN].mean())
    assert 0.02 <= fraud_rate <= 0.045
    for col in PRE_AUTH_FEATURE_COLUMNS:
        assert col in df.columns
        assert np.all(np.isfinite(df[col].to_numpy(dtype=np.float64)))


def test_schema_validation_rejects_missing_column(
    synthetic_dataset: tuple[pd.DataFrame, object],
) -> None:
    df, _ = synthetic_dataset
    bad = df.head(50).drop(columns=["device_reuse_count"])
    with pytest.raises(SchemaValidationError, match="Missing required columns"):
        validate_transactions_df(bad)


def test_schema_validation_rejects_nan_and_inf(
    synthetic_dataset: tuple[pd.DataFrame, object],
) -> None:
    df, _ = synthetic_dataset
    with_nan = df.head(50).copy()
    with_nan.loc[0, "tx_amount"] = np.nan
    with pytest.raises(SchemaValidationError, match="NaN or non-numeric"):
        validate_transactions_df(with_nan)

    with_inf = df.head(50).copy()
    with_inf.loc[1, "amount_vs_avg_ratio"] = np.inf
    with pytest.raises(SchemaValidationError, match="infinite"):
        validate_transactions_df(with_inf)


def test_schema_validation_rejects_negative_dollar_and_out_of_bounds(
    synthetic_dataset: tuple[pd.DataFrame, object],
) -> None:
    df, _ = synthetic_dataset

    neg_dollar = df.head(50).copy()
    neg_dollar.loc[0, "estimated_margin"] = -12.5
    with pytest.raises(SchemaValidationError, match="non-negative"):
        validate_transactions_df(neg_dollar)

    bad_hour = df.head(50).copy()
    bad_hour.loc[0, "tx_hour"] = 25
    with pytest.raises(SchemaValidationError, match="tx_hour"):
        validate_transactions_df(bad_hour)

    bad_risk = df.head(50).copy()
    bad_risk.loc[0, "country_risk_score"] = 1.25
    with pytest.raises(SchemaValidationError, match="country_risk_score"):
        validate_transactions_df(bad_risk)

    bad_target = df.head(50).copy()
    bad_target.loc[0, TARGET_COLUMN] = 2
    with pytest.raises(SchemaValidationError, match="Binary column"):
        validate_transactions_df(bad_target)


def test_load_transactions_file_csv_and_parquet(
    synthetic_dataset: tuple[pd.DataFrame, object],
    tmp_path: Path,
) -> None:
    df, _ = synthetic_dataset
    sample = df.head(200).drop(columns=["shipping_cost"])

    csv_path = tmp_path / "orders.csv"
    sample.to_csv(csv_path, index=False)
    loaded_csv, meta_csv = load_transactions_file(csv_path)
    assert meta_csv.is_synthetic is False
    assert len(loaded_csv) == 200
    assert (loaded_csv["shipping_cost"] == 0.0).all()

    pq_path = tmp_path / "orders.parquet"
    sample.to_parquet(pq_path, index=False)
    loaded_pq, meta_pq = load_transactions_file(pq_path)
    assert meta_pq.is_synthetic is False
    assert len(loaded_pq) == 200


# ---------------------------------------------------------------------------
# 2. Post-authorization leakage rejection tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "leak_col",
    [
        "chargeback_date",
        "chargeback_reason_code",
        "is_chargeback",
        "manual_review_outcome",
        "auth_response_code",
        "cvv_response",
        "avs_response",
        "processor_response_code",
        "post_auth_cvv_result",
        "3ds_post_auth_status",
        "dispute_opened_at",
        "disputed",
        "fraud_confirmed",
        "refund_amount",
        "refunded",
        "settlement_status",
        "settled_at",
    ],
)
def test_leakage_columns_are_strictly_rejected(
    synthetic_dataset: tuple[pd.DataFrame, object],
    leak_col: str,
) -> None:
    df, _ = synthetic_dataset
    leaky = df.head(50).copy()
    leaky[leak_col] = 0
    with pytest.raises(LeakageColumnError, match="leakage"):
        validate_transactions_df(leaky)


# ---------------------------------------------------------------------------
# 3. Chronological split ordering tests
# ---------------------------------------------------------------------------


def test_chronological_split_enforces_strict_time_order_even_when_shuffled(
    synthetic_dataset: tuple[pd.DataFrame, object],
) -> None:
    df, _ = synthetic_dataset
    shuffled = df.sample(frac=1.0, random_state=999).reset_index(drop=True)
    splits = chronological_split(shuffled, train_frac=0.60, val_frac=0.20, test_frac=0.20)

    assert len(splits.train) == 6000
    assert len(splits.val) == 2000
    assert len(splits.test) == 2000

    assert splits.train[TIMESTAMP_COLUMN].is_monotonic_increasing
    assert splits.val[TIMESTAMP_COLUMN].is_monotonic_increasing
    assert splits.test[TIMESTAMP_COLUMN].is_monotonic_increasing

    assert splits.train[TIMESTAMP_COLUMN].max() < splits.val[TIMESTAMP_COLUMN].min()
    assert splits.val[TIMESTAMP_COLUMN].max() < splits.test[TIMESTAMP_COLUMN].min()

    train_ids = set(splits.train[ID_COLUMN])
    val_ids = set(splits.val[ID_COLUMN])
    test_ids = set(splits.test[ID_COLUMN])
    assert train_ids.isdisjoint(val_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(test_ids)


# ---------------------------------------------------------------------------
# 4. Calibration quality & bounds tests
# ---------------------------------------------------------------------------


def test_calibration_bounds_and_improvement_over_uncalibrated(
    trained_bundle: dict[str, object],
) -> None:
    artifacts = trained_bundle["artifacts"]
    test_probs = getattr(artifacts, "test_probabilities")
    test_metrics = getattr(artifacts, "test_metrics")
    selected_method = getattr(artifacts, "selected_calibration_method")

    for probs in test_probs.values():
        assert np.all(np.isfinite(probs))
        assert float(np.min(probs)) > 0.0
        assert float(np.max(probs)) < 1.0

    uncal = test_metrics["lightgbm_uncalibrated"]
    platt = test_metrics["lightgbm_platt_sigmoid"]
    iso = test_metrics["lightgbm_isotonic"]
    lr = test_metrics["logistic_regression"]

    assert selected_method in {"platt_sigmoid", "isotonic"}
    assert platt.brier_score < uncal.brier_score
    assert platt.log_loss < uncal.log_loss
    assert iso.brier_score < uncal.brier_score
    assert iso.log_loss < uncal.log_loss
    assert platt.roc_auc > lr.roc_auc
    assert platt.pr_auc > lr.pr_auc


# ---------------------------------------------------------------------------
# 5. Exact expected-cost 3-way routing math tests
# ---------------------------------------------------------------------------


def test_expected_cost_exact_hand_calculated_math() -> None:
    config = CostConfig(
        chargeback_fee=15.0,
        review_cost=6.0,
        review_accuracy=0.85,
        ltv_loss_multiplier=1.0,
    )
    # C_FN = 250 + 10 + 15 = 275; C_FP = 85 + 115 = 200
    costs = compute_expected_costs(
        fraud_prob=0.40,
        tx_amount=250.0,
        estimated_margin=85.0,
        estimated_ltv_loss=115.0,
        config=config,
        shipping_cost=10.0,
    )
    assert float(costs["auto_approve"]) == pytest.approx(0.40 * 275.0, rel=1e-9)
    assert float(costs["auto_block"]) == pytest.approx(0.60 * 200.0, rel=1e-9)
    expected_review = 6.0 + 0.15 * (0.40 * 275.0 + 0.60 * 200.0)
    assert float(costs["manual_review"]) == pytest.approx(expected_review, rel=1e-9)

    thresholds = compute_cost_thresholds(
        tx_amount=250.0,
        estimated_margin=85.0,
        estimated_ltv_loss=115.0,
        config=config,
        shipping_cost=10.0,
    )
    assert float(thresholds["p_2way"]) == pytest.approx(200.0 / 475.0, rel=1e-9)
    assert float(thresholds["p_low"]) < 0.40 < float(thresholds["p_high"])
    assert bool(thresholds["review_band_active"]) is True


def test_3way_routing_boundary_decisions_and_high_review_cost_degeneration() -> None:
    df = pd.DataFrame(
        {
            ID_COLUMN: ["TX-LOW", "TX-MID", "TX-HIGH"],
            "tx_amount": [250.0, 250.0, 250.0],
            "shipping_cost": [10.0, 10.0, 10.0],
            "estimated_margin": [85.0, 85.0, 85.0],
            "estimated_ltv_loss": [115.0, 115.0, 115.0],
        }
    )
    probs = np.array([0.02, 0.40, 0.92])
    standard_cfg = CostConfig(chargeback_fee=15.0, review_cost=6.0, review_accuracy=0.85)
    routed = route_transactions(df, probs, standard_cfg, policy="cost_optimal_3way")
    assert routed["assigned_bucket"].tolist() == [
        "auto_approve",
        "manual_review",
        "auto_block",
    ]

    # When review_cost is prohibitively high, 3-way policy degenerates cleanly into 2-way policy
    expensive_cfg = CostConfig(chargeback_fee=15.0, review_cost=500.0, review_accuracy=0.85)
    routed_3way_exp = route_transactions(df, probs, expensive_cfg, policy="cost_optimal_3way")
    routed_2way_exp = route_transactions(df, probs, expensive_cfg, policy="cost_optimal_2way")
    assert (
        routed_3way_exp["assigned_bucket"].tolist()
        == routed_2way_exp["assigned_bucket"].tolist()
    )
    assert "manual_review" not in routed_3way_exp["assigned_bucket"].tolist()


def test_policy_accounting_identity_and_3way_dominance_on_test(
    trained_bundle: dict[str, object],
) -> None:
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    test_df = getattr(splits, "test")
    test_probs = getattr(artifacts, "test_probabilities")["selected"]

    config = CostConfig()
    policies = compare_policies(test_df, test_probs, config)

    for ev in policies.values():
        assert ev.total_net_margin == pytest.approx(
            ev.oracle_max_margin - ev.total_net_cost,
            abs=1e-6,
        )
        assert sum(ev.bucket_counts.values()) == len(test_df)

    p3 = policies["cost_optimal_3way"]
    assert p3.bucket_counts["auto_approve"] > 0
    assert p3.bucket_counts["manual_review"] > 0
    assert p3.bucket_counts["auto_block"] > 0
    assert p3.total_net_cost < policies["approve_all"].total_net_cost
    assert p3.total_net_cost < policies["naive_threshold_0.5"].total_net_cost
    assert p3.total_net_cost < policies["cost_optimal_2way"].total_net_cost
    assert p3.savings_vs_naive_0_5 > 0.0


def test_expected_cost_edge_cases_and_closed_form_equivalence() -> None:
    # Verify exact equivalence between expected-cost argmin and analytical [p_low, p_high]
    rng = np.random.default_rng(12345)
    n = 2_000
    probs = rng.uniform(0.0, 1.0, size=n)
    amt = rng.uniform(1.0, 1000.0, size=n)
    ship = rng.uniform(0.0, 30.0, size=n)
    marg = rng.uniform(0.5, 400.0, size=n)
    ltv = rng.uniform(0.0, 500.0, size=n)
    cfg = CostConfig(chargeback_fee=15.0, review_cost=6.0, review_accuracy=0.85)

    costs = compute_expected_costs(probs, amt, marg, ltv, cfg, ship)
    thresholds = compute_cost_thresholds(amt, marg, ltv, cfg, ship)
    argmin_idx = np.argmin(
        np.column_stack([costs["auto_approve"], costs["manual_review"], costs["auto_block"]]),
        axis=1,
    )
    analytic_idx = np.where(
        thresholds["review_band_active"]
        & (probs > thresholds["p_low"])
        & (probs < thresholds["p_high"]),
        1,
        np.where(probs <= thresholds["p_2way"], 0, 2),
    )
    assert int(np.sum(argmin_idx != analytic_idx)) == 0

    # Verify review_accuracy=1.0, review_cost=0.0 interior routes to manual_review
    perf_cfg = CostConfig(chargeback_fee=15.0, review_cost=0.0, review_accuracy=1.0)
    perf_df = pd.DataFrame(
        {
            ID_COLUMN: ["P0", "P1"],
            "tx_amount": [100.0, 100.0],
            "shipping_cost": [0.0, 0.0],
            "estimated_margin": [30.0, 30.0],
            "estimated_ltv_loss": [50.0, 50.0],
            TARGET_COLUMN: [0, 1],
        }
    )
    routed_perf = route_transactions(
        perf_df, np.array([0.0, 0.5]), perf_cfg, policy="cost_optimal_3way"
    )
    assert routed_perf["assigned_bucket"].tolist() == ["auto_approve", "manual_review"]

    # Verify invalid triage action strings raise ValueError in realized evaluation
    with pytest.raises(ValueError, match="Unsupported triage action"):
        evaluate_policy_realized(perf_df, ["auto_approve", "invalid_bucket"], cfg, "bad")


def test_shap_local_additivity_and_platt_sign_alignment(
    trained_bundle: dict[str, object],
) -> None:
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    test_df = getattr(splits, "test")
    selected_model = getattr(artifacts, "selected_model")
    lgbm_base = getattr(artifacts, "lgbm_base")

    explainer = FraudShapExplainer(selected_model)
    sample = test_df.head(100)
    x_mat = sample[list(PRE_AUTH_FEATURE_COLUMNS)]
    raw_margin = np.asarray(lgbm_base.predict(x_mat, raw_score=True), dtype=np.float64)
    shap_mat = explainer.compute_shap_matrix(sample)
    reconstructed = explainer.base_log_odds + shap_mat.sum(axis=1)
    assert np.allclose(reconstructed, raw_margin, atol=1e-6)

    if selected_model.platt_calibrator is not None:
        assert float(selected_model.platt_calibrator.coef_[0, 0]) > 0.0


def test_multi_seed_triage_stability() -> None:
    for seed in (7, 21, 77):
        df_s, _ = generate_synthetic_transactions(n_samples=6_000, seed=seed)
        sp_s = chronological_split(df_s, train_frac=0.60, val_frac=0.20, test_frac=0.20)
        art_s = train_and_calibrate_models(sp_s, seed=seed)
        m_sel = art_s.test_metrics[f"lightgbm_{art_s.selected_calibration_method}"]
        m_unc = art_s.test_metrics["lightgbm_uncalibrated"]
        assert m_sel.brier_score < m_unc.brier_score
        assert m_sel.log_loss < m_unc.log_loss

        pol_s = compare_policies(sp_s.test, art_s.test_probabilities["selected"], CostConfig())
        p3_s = pol_s["cost_optimal_3way"]
        assert p3_s.savings_vs_naive_0_5 > 0.0
        assert p3_s.savings_vs_2way > 0.0


# ---------------------------------------------------------------------------
# 6. SHAP reason code structure tests
# ---------------------------------------------------------------------------


def test_shap_explanations_structure_and_sorting(
    trained_bundle: dict[str, object],
) -> None:
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    test_df = getattr(splits, "test")
    selected_model = getattr(artifacts, "selected_model")
    test_probs = getattr(artifacts, "test_probabilities")["selected"]

    routed = route_transactions(test_df, test_probs, CostConfig(), policy="cost_optimal_3way")
    flagged_mask = routed["assigned_bucket"].isin(["manual_review", "auto_block"])
    sample_df = test_df.loc[flagged_mask].head(5).reset_index(drop=True)
    sample_routed = routed.loc[flagged_mask].head(5).reset_index(drop=True)

    explainer = FraudShapExplainer(selected_model)
    explanations = explainer.explain_transactions(sample_df, sample_routed, top_k=5)
    assert len(explanations) == len(sample_df)

    for exp in explanations:
        assert len(exp.top_reason_codes) == 5
        abs_shaps = [abs(rc.shap_value) for rc in exp.top_reason_codes]
        assert abs_shaps == sorted(abs_shaps, reverse=True)
        for rc in exp.top_reason_codes:
            assert rc.feature in PRE_AUTH_FEATURE_COLUMNS
            assert np.isfinite(rc.feature_value)
            assert np.isfinite(rc.shap_value)
            assert rc.direction == ("increases_risk" if rc.shap_value >= 0.0 else "decreases_risk")
            assert len(rc.reason_code) > 10


# ---------------------------------------------------------------------------
# 7. Byte-for-byte artifact determinism tests
# ---------------------------------------------------------------------------


def test_pipeline_artifact_byte_for_byte_determinism(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"

    run_pipeline(output_path=out1)
    run_pipeline(output_path=out2)

    bytes1 = out1.read_bytes()
    bytes2 = out2.read_bytes()
    assert bytes1 == bytes2

    parsed = json.loads(bytes1.decode("utf-8"))
    # Ensure no machine-specific volatile keys exist in the artifact
    raw_text = bytes1.decode("utf-8")
    assert "generated_at" not in raw_text
    assert "disk_free" not in raw_text
    assert parsed["data_summary"]["is_synthetic"] is True

    if DEFAULT_ARTIFACT_PATH.exists():
        assert DEFAULT_ARTIFACT_PATH.read_bytes() == bytes1


# ---------------------------------------------------------------------------
# 8. Hybrid external benchmark adapters (IEEE-CIS, ULB, generic) tests
# ---------------------------------------------------------------------------


def _make_mock_ieee_cis_df(n_rows: int = 180) -> pd.DataFrame:
    """Build a tiny deterministic in-memory mock IEEE-CIS DataFrame (no network)."""
    rng = np.random.default_rng(101)
    dts = np.cumsum(rng.integers(300, 3600, size=n_rows)).astype(np.float64)
    is_fraud = np.zeros(n_rows, dtype=np.int64)
    # Plant deterministic fraud cases across train, val, and test chronological windows
    fraud_indices = np.arange(5, n_rows, 7)
    is_fraud[fraud_indices] = 1

    amounts = np.where(
        is_fraud == 1,
        rng.uniform(220.0, 650.0, size=n_rows),
        rng.uniform(15.0, 140.0, size=n_rows),
    )
    cards = np.where(
        is_fraud == 1,
        rng.integers(1000, 1005, size=n_rows),
        rng.integers(2000, 2040, size=n_rows),
    )
    products = np.where(is_fraud == 1, "C", "W")
    p_emails = np.full(n_rows, "gmail.com", dtype=object)
    r_emails = np.where(is_fraud == 1, "protonmail.com", "gmail.com")
    devices = np.where(is_fraud == 1, "SHARED-BOT-DEV", [f"DEV-{i % 45}" for i in range(n_rows)])
    d1_days = np.where(
        is_fraud == 1,
        rng.integers(0, 5, size=n_rows),
        rng.integers(30, 400, size=n_rows),
    )
    addr2 = np.where(is_fraud == 1, 60.0, 87.0)

    return pd.DataFrame(
        {
            "TransactionID": [f"IEEE-{i:05d}" for i in range(1, n_rows + 1)],
            "TransactionDT": dts,
            "TransactionAMT": np.round(amounts, 2),
            "isFraud": is_fraud,
            "card1": cards,
            "ProductCD": products,
            "P_emaildomain": p_emails,
            "R_emaildomain": r_emails,
            "DeviceInfo": devices,
            "D1": d1_days,
            "addr2": addr2,
        }
    )


def _make_mock_ulb_df(n_rows: int = 180) -> pd.DataFrame:
    """Build a tiny deterministic in-memory mock ULB Credit Card DataFrame (no network)."""
    rng = np.random.default_rng(202)
    times = np.cumsum(rng.integers(120, 1200, size=n_rows)).astype(np.float64)
    y = np.zeros(n_rows, dtype=np.int64)
    fraud_indices = np.arange(4, n_rows, 7)
    y[fraud_indices] = 1

    amounts = np.where(
        y == 1,
        rng.uniform(180.0, 520.0, size=n_rows),
        rng.uniform(5.0, 95.0, size=n_rows),
    )
    amounts[0] = 0.0  # Include realistic $0 card-verification edge case
    v1 = np.where(y == 1, rng.normal(6.5, 0.8, size=n_rows), rng.normal(0.0, 0.7, size=n_rows))
    v2 = np.where(y == 1, rng.normal(-5.5, 0.8, size=n_rows), rng.normal(0.0, 0.7, size=n_rows))

    return pd.DataFrame(
        {
            "Time": times,
            "Amount": np.round(amounts, 2),
            "V1": np.round(v1, 4),
            "V2": np.round(v2, 4),
            "Class": y,
        }
    )


def test_adapt_ieee_cis_df_mapping_proxies_and_strict_causality() -> None:
    raw = _make_mock_ieee_cis_df(n_rows=40)
    proxy_cfg = ProxyCostConfig(
        margin_rate_proxy=0.35,
        ltv_loss_proxy_multiplier=0.75,
        min_estimated_margin_proxy=2.0,
        min_estimated_ltv_loss_proxy=20.0,
    )
    adapted, meta = adapt_ieee_cis_df(raw, proxy_config=proxy_cfg)

    assert meta.is_synthetic is False
    assert meta.cost_assumptions_are_proxies is True
    assert "PROXY:" in meta.proxy_cost_labels["estimated_margin"]
    assert "PROXY:" in meta.proxy_cost_labels["estimated_ltv_loss"]
    assert adapted.attrs["is_synthetic"] is False
    assert adapted.attrs["cost_assumptions_are_proxies"] is True

    # Verify exact column mapping and proxy cost calculation
    assert adapted[ID_COLUMN].tolist() == raw["TransactionID"].tolist()
    assert adapted[TIMESTAMP_COLUMN].is_monotonic_increasing
    assert np.allclose(adapted["tx_amount"].to_numpy(), raw["TransactionAMT"].to_numpy())
    assert adapted[TARGET_COLUMN].tolist() == raw["isFraud"].tolist()

    row0_amt = float(adapted.loc[0, "tx_amount"])
    assert float(adapted.loc[0, "estimated_margin"]) == pytest.approx(
        round(max(row0_amt * 0.35, 2.0), 2)
    )
    assert float(adapted.loc[0, "estimated_ltv_loss"]) == pytest.approx(
        round(max(row0_amt * 0.75, 20.0), 2)
    )

    # Anti-leakage future-mutation check: changing future rows must NOT alter earlier rows
    mutated = raw.copy()
    mutated.loc[10:, "TransactionAMT"] = 9999.0
    mutated.loc[10:, "DeviceInfo"] = raw.loc[0, "DeviceInfo"]
    mutated.loc[10:, "card1"] = 99999
    adapted_mut, _ = adapt_ieee_cis_df(mutated, proxy_config=proxy_cfg)
    causal_cols = [
        "velocity_1h",
        "velocity_24h",
        "avg_amount_30d",
        "amount_vs_avg_ratio",
        "device_reuse_count",
    ]
    pd.testing.assert_frame_equal(
        adapted.iloc[:10][causal_cols].reset_index(drop=True),
        adapted_mut.iloc[:10][causal_cols].reset_index(drop=True),
    )

    # Minimal 4-column IEEE-CIS DataFrame (TransactionID, TransactionDT, TransactionAMT, isFraud)
    minimal = raw[["TransactionID", "TransactionDT", "TransactionAMT", "isFraud"]]
    adapted_min, meta_min = adapt_ieee_cis_df(minimal, proxy_config=proxy_cfg)
    assert meta_min.is_synthetic is False
    assert len(adapted_min) == len(raw)

    # Leakage column rejection on raw IEEE-CIS input
    leaky = raw.copy()
    leaky["chargeback_date"] = "2018-01-15"
    with pytest.raises(LeakageColumnError, match="leakage"):
        adapt_ieee_cis_df(leaky)


def test_adapt_ulb_creditcard_df_mapping_proxies_and_strict_causality() -> None:
    raw = _make_mock_ulb_df(n_rows=40)
    proxy_cfg = ProxyCostConfig(
        margin_rate_proxy=0.25,
        ltv_loss_proxy_multiplier=0.60,
        min_estimated_margin_proxy=1.5,
        min_estimated_ltv_loss_proxy=18.0,
    )
    adapted, meta = adapt_ulb_creditcard_df(raw, proxy_config=proxy_cfg)

    assert meta.is_synthetic is False
    assert meta.cost_assumptions_are_proxies is True
    assert "PROXY:" in meta.proxy_cost_labels["estimated_margin"]
    assert "PROXY:" in meta.proxy_cost_labels["estimated_ltv_loss"]
    assert adapted[TIMESTAMP_COLUMN].is_monotonic_increasing
    assert adapted[TARGET_COLUMN].tolist() == raw["Class"].tolist()

    # $0.00 card-verification transaction edge case
    assert float(adapted.loc[0, "tx_amount"]) == 0.0
    assert float(adapted.loc[0, "estimated_margin"]) == 0.0
    assert float(adapted.loc[0, "estimated_ltv_loss"]) == 18.0

    # Anti-leakage future-mutation check: mutating rows >= 10 must not alter rows 0..9
    mutated = raw.copy()
    mutated.loc[10:, "Amount"] = 8888.0
    mutated.loc[10:, "V1"] = 50.0
    adapted_mut, _ = adapt_ulb_creditcard_df(mutated, proxy_config=proxy_cfg)
    causal_cols = [
        "velocity_1h",
        "velocity_24h",
        "avg_amount_30d",
        "amount_vs_avg_ratio",
        "country_risk_score",
    ]
    pd.testing.assert_frame_equal(
        adapted.iloc[:10][causal_cols].reset_index(drop=True),
        adapted_mut.iloc[:10][causal_cols].reset_index(drop=True),
    )

    # Minimal 3-column ULB DataFrame (Time, Amount, Class)
    minimal_ulb = raw[["Time", "Amount", "Class"]]
    adapted_min_ulb, meta_min_ulb = adapt_ulb_creditcard_df(minimal_ulb, proxy_config=proxy_cfg)
    assert meta_min_ulb.is_synthetic is False
    assert len(adapted_min_ulb) == len(raw)

    # Leakage column rejection on raw ULB input
    leaky = raw.copy()
    leaky["fraud_confirmed"] = 1
    with pytest.raises(LeakageColumnError, match="leakage"):
        adapt_ulb_creditcard_df(leaky)


def test_run_pipeline_cli_with_mock_adapters(
    synthetic_dataset: tuple[pd.DataFrame, object],
    tmp_path: Path,
) -> None:
    # 1. IEEE-CIS mock CSV via CLI flags
    ieee_csv = tmp_path / "mock_ieee.csv"
    ieee_out = tmp_path / "ieee_metrics.json"
    _make_mock_ieee_cis_df(n_rows=180).to_csv(ieee_csv, index=False)
    run_pipeline_main(
        [
            "--input-csv",
            str(ieee_csv),
            "--adapter",
            "ieee_cis",
            "--margin-rate-proxy",
            "0.32",
            "--ltv-loss-proxy-multiplier",
            "0.65",
            "--output",
            str(ieee_out),
        ]
    )
    ieee_payload = json.loads(ieee_out.read_text(encoding="utf-8"))
    assert ieee_payload["data_summary"]["is_synthetic"] is False
    assert ieee_payload["data_summary"]["adapter"] == "ieee_cis"
    assert ieee_payload["data_summary"]["cost_assumptions_are_proxies"] is True
    assert "0.32" in ieee_payload["data_summary"]["proxy_cost_labels"]["estimated_margin"]
    assert "0.65" in ieee_payload["data_summary"]["proxy_cost_labels"]["estimated_ltv_loss"]

    # 2. ULB mock CSV via CLI flags
    ulb_csv = tmp_path / "mock_ulb.csv"
    ulb_out = tmp_path / "ulb_metrics.json"
    _make_mock_ulb_df(n_rows=180).to_csv(ulb_csv, index=False)
    run_pipeline_main(
        [
            "--input-csv",
            str(ulb_csv),
            "--adapter",
            "ulb",
            "--output",
            str(ulb_out),
        ]
    )
    ulb_payload = json.loads(ulb_out.read_text(encoding="utf-8"))
    assert ulb_payload["data_summary"]["is_synthetic"] is False
    assert ulb_payload["data_summary"]["adapter"] == "ulb"
    assert ulb_payload["data_summary"]["cost_assumptions_are_proxies"] is True

    # 3. Generic pre-auth CSV via CLI flags (accepts `timestamp` alias too)
    syn_df, _ = synthetic_dataset
    generic_csv = tmp_path / "mock_generic.csv"
    generic_out = tmp_path / "generic_metrics.json"
    syn_df.head(600).rename(columns={TIMESTAMP_COLUMN: "timestamp"}).to_csv(
        generic_csv, index=False
    )
    run_pipeline_main(
        [
            "--input-csv",
            str(generic_csv),
            "--adapter",
            "generic",
            "--output",
            str(generic_out),
        ]
    )
    gen_payload = json.loads(generic_out.read_text(encoding="utf-8"))
    assert gen_payload["data_summary"]["is_synthetic"] is False
    assert "cost_assumptions_are_proxies" not in gen_payload["data_summary"]


def test_run_pipeline_cli_error_handling_missing_and_malformed_files(
    tmp_path: Path,
) -> None:
    # 1. Missing CSV path
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(SystemExit, match="Input file not found"):
        run_pipeline_main(
            [
                "--input-csv",
                str(missing_path),
                "--adapter",
                "ieee_cis",
                "--output",
                str(tmp_path / "out.json"),
            ]
        )

    # 2. Empty CSV file
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    for adapter in ("ieee_cis", "ulb", "generic"):
        with pytest.raises(SystemExit, match="Failed to parse"):
            run_pipeline_main(
                [
                    "--input-csv",
                    str(empty_csv),
                    "--adapter",
                    adapter,
                    "--output",
                    str(tmp_path / "out.json"),
                ]
            )

    # 3. Malformed CSV missing required schema columns
    bad_cols_csv = tmp_path / "bad_cols.csv"
    bad_cols_csv.write_text("foo,bar\n1,2\n3,4\n", encoding="utf-8")
    for adapter in ("ieee_cis", "ulb", "generic"):
        with pytest.raises(SystemExit, match="(?i)missing required columns"):
            run_pipeline_main(
                [
                    "--input-csv",
                    str(bad_cols_csv),
                    "--adapter",
                    adapter,
                    "--output",
                    str(tmp_path / "out.json"),
                ]
            )

    # 4. --adapter set without --input-csv
    with pytest.raises(SystemExit, match="--adapter requires --input-csv"):
        run_pipeline_main(["--adapter", "ieee_cis"])


# ---------------------------------------------------------------------------
# 10. Lightweight FastAPI auth-time scoring API (/health, /score) tests
# ---------------------------------------------------------------------------


def test_fastapi_health_and_score_endpoints(
    synthetic_dataset: tuple[pd.DataFrame, object],
    trained_bundle: dict[str, object],
) -> None:
    _, meta = synthetic_dataset
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    selected_model = getattr(artifacts, "selected_model")
    test_df = getattr(splits, "test")

    service = ScoringService(
        model=selected_model,
        explainer=FraudShapExplainer(selected_model),
        metadata=meta,  # type: ignore[arg-type]
    )
    client = TestClient(create_app(service=service))

    # 1. GET /health
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_body = health_resp.json()
    assert health_body["status"] == "ok"
    assert health_body["model_family"] == "lightgbm"
    assert health_body["calibration_method"] == selected_model.method
    assert health_body["is_synthetic_model"] is True

    # 2. POST /score on a low-risk order
    low_risk_payload = {
        "transaction_id": "TX-API-SAFE",
        "tx_amount": 45.0,
        "tx_hour": 14,
        "account_age_days": 540,
        "velocity_1h": 0,
        "velocity_24h": 1,
        "avg_amount_30d": 50.0,
        "amount_vs_avg_ratio": 0.9,
        "shipping_billing_mismatch": 0,
        "device_reuse_count": 0,
        "is_digital_goods": 0,
        "prior_chargebacks": 0,
        "country_risk_score": 0.05,
        "estimated_margin": 15.0,
        "estimated_ltv_loss": 120.0,
        "shipping_cost": 6.0,
    }
    safe_resp = client.post("/score", json=low_risk_payload)
    assert safe_resp.status_code == 200
    safe_body = safe_resp.json()
    assert safe_body["transaction_id"] == "TX-API-SAFE"
    assert safe_body["bucket"] == "auto_approve"
    assert 0.0 < safe_body["calibrated_fraud_prob"] < 0.2
    assert set(safe_body["expected_costs"].keys()) == {
        "auto_approve",
        "manual_review",
        "auto_block",
    }
    assert len(safe_body["top_5_reason_codes"]) == 5

    # 3. POST /score matches exact batch routing on a real held-out auto_block test row
    high_row = test_df.loc[test_df[ID_COLUMN] == "TX-009291"].iloc[0]
    high_payload = {
        "transaction_id": str(high_row[ID_COLUMN]),
        **{col: float(high_row[col]) for col in PRE_AUTH_FEATURE_COLUMNS},
        "tx_hour": int(high_row["tx_hour"]),
        "shipping_billing_mismatch": int(high_row["shipping_billing_mismatch"]),
        "is_digital_goods": int(high_row["is_digital_goods"]),
        "shipping_cost": float(high_row["shipping_cost"]),
    }
    high_resp = client.post("/score", json=high_payload)
    assert high_resp.status_code == 200
    high_body = high_resp.json()
    assert high_body["bucket"] == "auto_block"
    assert high_body["calibrated_fraud_prob"] > 0.8
    assert len(high_body["top_5_reason_codes"]) == 5
    for rc in high_body["top_5_reason_codes"]:
        assert rc["feature"] in PRE_AUTH_FEATURE_COLUMNS
        assert rc["direction"] in {"increases_risk", "decreases_risk"}
        assert len(rc["reason_code"]) > 10

    # 4. POST /score accepts explicit policy cost overrides including chargeback_fee
    override_payload = dict(high_payload)
    override_payload["chargeback_fee"] = 25.0
    override_payload["review_cost"] = 8.0
    override_payload["review_accuracy"] = 0.88
    override_payload["ltv_loss_multiplier"] = 1.2
    override_resp = client.post("/score", json=override_payload)
    assert override_resp.status_code == 200
    assert override_resp.json()["bucket"] in {"auto_approve", "manual_review", "auto_block"}

    # 5. POST /score strictly rejects post-authorization leakage columns with HTTP 422
    leaky_payload = dict(low_risk_payload)
    leaky_payload["chargeback_date"] = "2025-05-01"
    leak_resp = client.post("/score", json=leaky_payload)
    assert leak_resp.status_code == 422
    assert "leakage" in leak_resp.text.lower()

    # 6. POST /score strictly rejects out-of-bounds values with HTTP 422
    bad_payload = dict(low_risk_payload)
    bad_payload["tx_amount"] = -10.0
    bad_resp = client.post("/score", json=bad_payload)
    assert bad_resp.status_code == 422


def test_fastapi_lifespan_preloaded_model_bundle_and_fallback(
    synthetic_dataset: tuple[pd.DataFrame, object],
    trained_bundle: dict[str, object],
    tmp_path: Path,
) -> None:
    _, meta = synthetic_dataset
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    selected_model = getattr(artifacts, "selected_model")
    test_df = getattr(splits, "test")

    bundle_path = tmp_path / "model_bundle.joblib"
    save_model_bundle(
        model=selected_model,
        metadata=meta,  # type: ignore[arg-type]
        default_cost_config=CostConfig(),
        path=bundle_path,
    )
    assert bundle_path.is_file()

    # 1. Startup lifespan loads pre-serialized bundle without refitting on first request
    preloaded_app = create_app(bundle_path=bundle_path)
    with TestClient(preloaded_app) as client:
        assert getattr(preloaded_app.state, "model_source") == "serialized_bundle"
        health = client.get("/health")
        assert health.status_code == 200
        health_json = health.json()
        assert health_json["status"] == "ok"
        assert health_json["model_source"] == "serialized_bundle"

        row = test_df.loc[test_df[ID_COLUMN] == "TX-009291"].iloc[0]
        score_payload = {
            "transaction_id": str(row[ID_COLUMN]),
            **{col: float(row[col]) for col in PRE_AUTH_FEATURE_COLUMNS},
            "tx_hour": int(row["tx_hour"]),
            "shipping_billing_mismatch": int(row["shipping_billing_mismatch"]),
            "is_digital_goods": int(row["is_digital_goods"]),
            "shipping_cost": float(row["shipping_cost"]),
        }
        resp = client.post("/score", json=score_payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["bucket"] == "auto_block"
        assert len(body["top_5_reason_codes"]) == 5

    # 2. Missing bundle cleanly falls back to in-memory deterministic fit at startup
    missing_bundle = tmp_path / "missing_bundle.joblib"
    fallback_app = create_app(bundle_path=missing_bundle)
    with TestClient(fallback_app) as fb_client:
        assert getattr(fallback_app.state, "model_source") == "fallback_in_memory"
        fb_health = fb_client.get("/health")
        assert fb_health.status_code == 200
        assert fb_health.json()["model_source"] == "fallback_in_memory"


def test_fastapi_metrics_and_cors_configuration(
    synthetic_dataset: tuple[pd.DataFrame, object],
    trained_bundle: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, meta = synthetic_dataset
    artifacts = trained_bundle["artifacts"]
    selected_model = getattr(artifacts, "selected_model")
    service = ScoringService(
        model=selected_model,
        explainer=FraudShapExplainer(selected_model),
        metadata=meta,  # type: ignore[arg-type]
    )

    # 1. Default CORS origins include Vite localhost:5173 and GET /metrics returns JSON artifact
    api_app = create_app(service=service, metrics_path=DEFAULT_ARTIFACT_PATH)
    client = TestClient(api_app)
    metrics_resp = client.get("/metrics", headers={"Origin": "http://localhost:5173"})
    assert metrics_resp.status_code == 200
    assert metrics_resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
    metrics_body = metrics_resp.json()
    assert metrics_body["data_summary"]["is_synthetic"] is True
    assert "calibration_bins_test" in metrics_body
    assert "policy_comparison_test" in metrics_body

    preflight = client.options(
        "/score",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"

    # 2. Configurable allowed origins via TRIAGE_ALLOWED_ORIGINS env var
    monkeypatch.setenv(
        "TRIAGE_ALLOWED_ORIGINS",
        "https://triage.example.com, http://localhost:5173",
    )
    assert parse_allowed_origins() == ["https://triage.example.com", "http://localhost:5173"]
    custom_app = create_app(service=service, metrics_path=DEFAULT_ARTIFACT_PATH)
    custom_client = TestClient(custom_app)
    custom_resp = custom_client.get(
        "/metrics", headers={"Origin": "https://triage.example.com"}
    )
    assert custom_resp.status_code == 200
    assert (
        custom_resp.headers.get("access-control-allow-origin")
        == "https://triage.example.com"
    )

    # 3. Missing metrics artifact returns HTTP 404
    missing_metrics_app = create_app(
        service=service, metrics_path=tmp_path / "missing_metrics.json"
    )
    missing_resp = TestClient(missing_metrics_app).get("/metrics")
    assert missing_resp.status_code == 404


def test_fastapi_batch_score_endpoint(
    synthetic_dataset: tuple[pd.DataFrame, object],
    trained_bundle: dict[str, object],
) -> None:
    _, meta = synthetic_dataset
    splits = trained_bundle["splits"]
    artifacts = trained_bundle["artifacts"]
    selected_model = getattr(artifacts, "selected_model")
    test_df = getattr(splits, "test")

    service = ScoringService(
        model=selected_model,
        explainer=FraudShapExplainer(selected_model),
        metadata=meta,  # type: ignore[arg-type]
    )
    client = TestClient(create_app(service=service))

    low_risk = {
        "transaction_id": "TX-BATCH-SAFE",
        "tx_amount": 45.0,
        "tx_hour": 14,
        "account_age_days": 540,
        "velocity_1h": 0,
        "velocity_24h": 1,
        "avg_amount_30d": 50.0,
        "amount_vs_avg_ratio": 0.9,
        "shipping_billing_mismatch": 0,
        "device_reuse_count": 0,
        "is_digital_goods": 0,
        "prior_chargebacks": 0,
        "country_risk_score": 0.05,
        "estimated_margin": 15.0,
        "estimated_ltv_loss": 120.0,
        "shipping_cost": 6.0,
    }
    high_row = test_df.loc[test_df[ID_COLUMN] == "TX-009291"].iloc[0]
    high_risk = {
        "transaction_id": str(high_row[ID_COLUMN]),
        **{col: float(high_row[col]) for col in PRE_AUTH_FEATURE_COLUMNS},
        "tx_hour": int(high_row["tx_hour"]),
        "shipping_billing_mismatch": int(high_row["shipping_billing_mismatch"]),
        "is_digital_goods": int(high_row["is_digital_goods"]),
        "shipping_cost": float(high_row["shipping_cost"]),
    }
    high_override = dict(high_risk)
    high_override["transaction_id"] = "TX-BATCH-OVERRIDE"
    high_override["ltv_loss_multiplier"] = 1.5

    # 1. Valid multi-order batch scoring
    resp = client.post(
        "/score/batch",
        json={"transactions": [low_risk, high_risk, high_override]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["is_synthetic_model"] is True
    assert body["summary"]["total_transactions"] == 3
    counts = body["summary"]["bucket_counts"]
    assert counts["auto_approve"] + counts["manual_review"] + counts["auto_block"] == 3
    assert counts["auto_approve"] >= 1
    assert len(body["results"]) == 3

    # Verify exact parity with single-order /score
    single_high = client.post("/score", json=high_risk).json()
    batch_high = body["results"][1]
    assert batch_high["transaction_id"] == single_high["transaction_id"]
    assert batch_high["calibrated_fraud_prob"] == single_high["calibrated_fraud_prob"]
    assert batch_high["bucket"] == single_high["bucket"]
    assert len(batch_high["top_5_reason_codes"]) == 5

    # Verify summary aggregation math
    mean_prob = sum(r["calibrated_fraud_prob"] for r in body["results"]) / 3.0
    assert body["summary"]["mean_calibrated_fraud_prob"] == pytest.approx(mean_prob, abs=1e-5)
    expected_total = sum(r["expected_costs"][r["bucket"]] for r in body["results"])
    assert body["summary"]["total_expected_cost"] == pytest.approx(expected_total, abs=0.02)

    # 2. Reject empty batch with HTTP 422
    empty_resp = client.post("/score/batch", json={"transactions": []})
    assert empty_resp.status_code == 422

    # 3. Reject batch containing post-authorization leakage column with HTTP 422
    leaky_row = dict(low_risk)
    leaky_row["chargeback_date"] = "2025-05-01"
    leaky_resp = client.post("/score/batch", json={"transactions": [low_risk, leaky_row]})
    assert leaky_resp.status_code == 422
    assert "leakage" in leaky_resp.text.lower()


def test_fastapi_optional_static_frontend_serving(
    synthetic_dataset: tuple[pd.DataFrame, object],
    trained_bundle: dict[str, object],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, meta = synthetic_dataset
    artifacts = trained_bundle["artifacts"]
    selected_model = getattr(artifacts, "selected_model")
    service = ScoringService(
        model=selected_model,
        explainer=FraudShapExplainer(selected_model),
        metadata=meta,  # type: ignore[arg-type]
    )

    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Triage SPA</body></html>", encoding="utf-8")
    (assets_dir / "bundle.js").write_text("console.log('ok');", encoding="utf-8")

    # 1. Disabled by default: GET / returns 404
    monkeypatch.delenv("TRIAGE_SERVE_FRONTEND", raising=False)
    default_client = TestClient(
        create_app(
            service=service,
            metrics_path=DEFAULT_ARTIFACT_PATH,
            frontend_dist_dir=dist_dir,
        )
    )
    assert default_client.get("/").status_code == 404

    # 2. Enabled via TRIAGE_SERVE_FRONTEND=true: serves index.html & /assets while API stays intact
    monkeypatch.setenv("TRIAGE_SERVE_FRONTEND", "true")
    spa_client = TestClient(
        create_app(
            service=service,
            metrics_path=DEFAULT_ARTIFACT_PATH,
            frontend_dist_dir=dist_dir,
        )
    )
    root_resp = spa_client.get("/")
    assert root_resp.status_code == 200
    assert "Triage SPA" in root_resp.text

    asset_resp = spa_client.get("/assets/bundle.js")
    assert asset_resp.status_code == 200
    assert "console.log('ok');" in asset_resp.text

    assert spa_client.get("/health").status_code == 200
    assert spa_client.get("/metrics").status_code == 200
