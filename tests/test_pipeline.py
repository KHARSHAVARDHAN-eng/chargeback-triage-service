"""Comprehensive test suite for Chargeback vs. False-Decline Triage Service."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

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
from src.run_pipeline import DEFAULT_ARTIFACT_PATH, run_pipeline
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
# 8. Streamlit AppTest smoke test
# ---------------------------------------------------------------------------


def test_streamlit_console_smoke_and_slider_interaction() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=45)
    at.run()
    assert not at.exception

    warning_texts = [w.value for w in at.warning]
    assert any("SYNTHETIC DATA MODE (is_synthetic=True)" in txt for txt in warning_texts)

    # Verify sliders exist and live recomputation works when review_cost increases sharply
    review_slider = at.sidebar.slider(key="review_cost")
    review_slider.set_value(40.0).run()
    assert not at.exception

    # Verify KPI metrics rendered
    assert len(at.metric) >= 5
