"""Calibrated risk modeling, baseline evaluation, and exact expected-cost 3-way triage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import (
    ID_COLUMN,
    PRE_AUTH_FEATURE_COLUMNS,
    SHIPPING_COST_COLUMN,
    TARGET_COLUMN,
    ChronologicalSplits,
)

CalibrationMethod = Literal["uncalibrated", "platt_sigmoid", "isotonic"]
TriageBucket = Literal["auto_approve", "manual_review", "auto_block"]
PolicyName = Literal[
    "approve_all",
    "naive_threshold_0.5",
    "cost_optimal_2way",
    "cost_optimal_3way",
]

PROB_EPS: float = 1e-6


@dataclass(frozen=True)
class CostConfig:
    """Asymmetric business cost parameters for payment triage."""

    chargeback_fee: float = 15.0
    review_cost: float = 6.0
    review_accuracy: float = 0.85
    ltv_loss_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.chargeback_fee < 0.0:
            raise ValueError("chargeback_fee must be non-negative.")
        if self.review_cost < 0.0:
            raise ValueError("review_cost must be non-negative.")
        if not (0.5 < self.review_accuracy <= 1.0):
            raise ValueError("review_accuracy must lie in (0.5, 1.0].")
        if self.ltv_loss_multiplier < 0.0:
            raise ValueError("ltv_loss_multiplier must be non-negative.")


@dataclass(frozen=True)
class ClassificationMetrics:
    """Standard probability quality and threshold-0.5 classification metrics."""

    roc_auc: float
    pr_auc: float
    brier_score: float
    log_loss: float
    confusion_matrix_at_0_5: dict[str, int]


@dataclass(frozen=True)
class PolicyEvaluation:
    """Realized economic performance of a triage policy on labeled transactions."""

    policy_name: str
    bucket_counts: dict[str, int]
    total_net_cost: float
    total_net_margin: float
    oracle_max_margin: float
    savings_vs_approve_all: float
    savings_vs_naive_0_5: float
    savings_vs_2way: float
    expected_fraud_loss: float
    expected_false_decline_loss: float
    manual_review_spend: float


@dataclass
class CalibratedRiskModel:
    """Tree risk classifier paired with a monotonic post-hoc probability calibrator."""

    base_model: LGBMClassifier
    method: CalibrationMethod
    feature_columns: tuple[str, ...]
    platt_calibrator: LogisticRegression | None = None
    isotonic_calibrator: IsotonicRegression | None = None

    def predict_raw_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return uncalibrated positive-class probabilities from the base tree model."""
        x_mat = features[list(self.feature_columns)]
        proba_mat = np.asarray(self.base_model.predict_proba(x_mat), dtype=np.float64)
        clipped: np.ndarray = np.clip(proba_mat[:, 1], PROB_EPS, 1.0 - PROB_EPS)
        return clipped

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return calibrated fraud probabilities in (0, 1)."""
        raw = self.predict_raw_proba(features)
        if self.method == "uncalibrated":
            return raw
        if self.method == "platt_sigmoid":
            if self.platt_calibrator is None:
                raise RuntimeError("Platt calibrator has not been fitted.")
            logits = _safe_logit(raw).reshape(-1, 1)
            probs = np.asarray(
                self.platt_calibrator.predict_proba(logits), dtype=np.float64
            )[:, 1]
            clipped_platt: np.ndarray = np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)
            return clipped_platt
        if self.method == "isotonic":
            if self.isotonic_calibrator is None:
                raise RuntimeError("Isotonic calibrator has not been fitted.")
            probs = np.asarray(self.isotonic_calibrator.predict(raw), dtype=np.float64)
            clipped_iso: np.ndarray = np.clip(probs, PROB_EPS, 1.0 - PROB_EPS)
            return clipped_iso
        raise ValueError(f"Unknown calibration method: {self.method}")


@dataclass
class TrainingArtifacts:
    """Trained models, validation calibration comparison, and held-out test metrics."""

    logistic_baseline: Pipeline
    lgbm_base: LGBMClassifier
    calibrated_models: dict[str, CalibratedRiskModel]
    selected_calibration_method: CalibrationMethod
    selected_model: CalibratedRiskModel
    val_calibration_metrics: dict[str, dict[str, float]]
    test_metrics: dict[str, ClassificationMetrics]
    test_probabilities: dict[str, np.ndarray]


def _safe_logit(probs: np.ndarray) -> np.ndarray:
    """Compute clipped log-odds from probabilities."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    result: np.ndarray = np.log(clipped / (1.0 - clipped))
    return result


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> ClassificationMetrics:
    """Compute ROC-AUC, PR-AUC, Brier score, log-loss, and p>=0.5 confusion matrix."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), PROB_EPS, 1.0 - PROB_EPS)
    y_pred = (p_arr >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_arr, p_arr)),
        pr_auc=float(average_precision_score(y_arr, p_arr)),
        brier_score=float(brier_score_loss(y_arr, p_arr)),
        log_loss=float(log_loss(y_arr, p_arr, labels=[0, 1])),
        confusion_matrix_at_0_5={
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    )


def _fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    """Fit Platt sigmoid calibration on raw model log-odds."""
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    cal.fit(_safe_logit(raw_probs).reshape(-1, 1), y_true)
    return cal


def _fit_isotonic_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> IsotonicRegression:
    """Fit clipped monotonic Isotonic regression calibration."""
    cal = IsotonicRegression(y_min=PROB_EPS, y_max=1.0 - PROB_EPS, out_of_bounds="clip")
    cal.fit(raw_probs, y_true)
    return cal


def _evaluate_val_calibration_oof(
    raw_val_probs: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> dict[CalibrationMethod, dict[str, float]]:
    """Evaluate uncalibrated, Platt sigmoid, and Isotonic calibration on validation via OOF CV.

    Using stratified K-fold out-of-fold evaluation strictly inside the validation split prevents
    non-parametric isotonic regression from winning selection due to in-sample overfitting, while
    maintaining zero leakage from the held-out test set.
    """
    n_pos = int(np.sum(y_val == 1))
    n_neg = int(np.sum(y_val == 0))
    n_splits = min(5, n_pos, n_neg)

    uncal_clipped = np.clip(raw_val_probs, PROB_EPS, 1.0 - PROB_EPS)
    results: dict[CalibrationMethod, dict[str, float]] = {
        "uncalibrated": {
            "brier_score": float(brier_score_loss(y_val, uncal_clipped)),
            "log_loss": float(log_loss(y_val, uncal_clipped, labels=[0, 1])),
        }
    }

    if n_splits < 2:
        platt_cal = _fit_platt_calibrator(raw_val_probs, y_val)
        platt_probs = np.clip(
            platt_cal.predict_proba(_safe_logit(raw_val_probs).reshape(-1, 1))[:, 1],
            PROB_EPS,
            1.0 - PROB_EPS,
        )
        iso_cal = _fit_isotonic_calibrator(raw_val_probs, y_val)
        iso_probs = np.clip(iso_cal.predict(raw_val_probs), PROB_EPS, 1.0 - PROB_EPS)
    else:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        platt_probs = np.zeros_like(raw_val_probs, dtype=np.float64)
        iso_probs = np.zeros_like(raw_val_probs, dtype=np.float64)
        for fit_idx, eval_idx in skf.split(raw_val_probs.reshape(-1, 1), y_val):
            platt_fold = _fit_platt_calibrator(raw_val_probs[fit_idx], y_val[fit_idx])
            platt_probs[eval_idx] = np.clip(
                platt_fold.predict_proba(
                    _safe_logit(raw_val_probs[eval_idx]).reshape(-1, 1)
                )[:, 1],
                PROB_EPS,
                1.0 - PROB_EPS,
            )
            iso_fold = _fit_isotonic_calibrator(raw_val_probs[fit_idx], y_val[fit_idx])
            iso_probs[eval_idx] = np.clip(
                iso_fold.predict(raw_val_probs[eval_idx]),
                PROB_EPS,
                1.0 - PROB_EPS,
            )

    results["platt_sigmoid"] = {
        "brier_score": float(brier_score_loss(y_val, platt_probs)),
        "log_loss": float(log_loss(y_val, platt_probs, labels=[0, 1])),
    }
    results["isotonic"] = {
        "brier_score": float(brier_score_loss(y_val, iso_probs)),
        "log_loss": float(log_loss(y_val, iso_probs, labels=[0, 1])),
    }
    return results


def train_and_calibrate_models(
    splits: ChronologicalSplits,
    seed: int = 42,
    feature_columns: tuple[str, ...] = PRE_AUTH_FEATURE_COLUMNS,
) -> TrainingArtifacts:
    """Train LightGBM and Logistic Regression, calibrate on val, and evaluate on test."""
    feature_list = list(feature_columns)
    x_train = splits.train[feature_list]
    y_train = splits.train[TARGET_COLUMN].to_numpy(dtype=np.int64)

    x_val = splits.val[feature_list]
    y_val = splits.val[TARGET_COLUMN].to_numpy(dtype=np.int64)

    x_test = splits.test[feature_list]
    y_test = splits.test[TARGET_COLUMN].to_numpy(dtype=np.int64)

    # 1. Logistic Regression baseline (trained on train split only)
    logistic_baseline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    logistic_baseline.fit(x_train, y_train)
    val_prob_lr = np.clip(
        np.asarray(logistic_baseline.predict_proba(x_val)[:, 1], dtype=np.float64),
        PROB_EPS,
        1.0 - PROB_EPS,
    )

    # 2. LightGBM classifier with class-imbalance handling (deterministic, single-threaded)
    lgbm_base = LGBMClassifier(
        n_estimators=180,
        learning_rate=0.04,
        max_depth=5,
        num_leaves=15,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbose=-1,
    )
    lgbm_base.fit(x_train, y_train)
    raw_val_mat = np.asarray(lgbm_base.predict_proba(x_val), dtype=np.float64)
    raw_val_probs = np.clip(raw_val_mat[:, 1], PROB_EPS, 1.0 - PROB_EPS)

    # 3. Compare uncalibrated vs Platt sigmoid vs Isotonic strictly on validation split
    val_lgbm_oof = _evaluate_val_calibration_oof(raw_val_probs, y_val, seed=seed)
    val_calibration_metrics: dict[str, dict[str, float]] = {
        "logistic_regression": {
            "brier_score": float(brier_score_loss(y_val, val_prob_lr)),
            "log_loss": float(log_loss(y_val, val_prob_lr, labels=[0, 1])),
        },
        "lightgbm_uncalibrated": val_lgbm_oof["uncalibrated"],
        "lightgbm_platt_sigmoid": val_lgbm_oof["platt_sigmoid"],
        "lightgbm_isotonic": val_lgbm_oof["isotonic"],
    }

    # Select best calibration method strictly by validation log-loss (tie-break by Brier score)
    candidate_methods: tuple[CalibrationMethod, ...] = (
        "uncalibrated",
        "platt_sigmoid",
        "isotonic",
    )
    selected_method: CalibrationMethod = min(
        candidate_methods,
        key=lambda m: (val_lgbm_oof[m]["log_loss"], val_lgbm_oof[m]["brier_score"]),
    )

    # Fit final post-hoc calibrators on the full validation split
    platt_cal = _fit_platt_calibrator(raw_val_probs, y_val)
    iso_cal = _fit_isotonic_calibrator(raw_val_probs, y_val)

    calibrated_models: dict[str, CalibratedRiskModel] = {
        "uncalibrated": CalibratedRiskModel(
            base_model=lgbm_base,
            method="uncalibrated",
            feature_columns=feature_columns,
        ),
        "platt_sigmoid": CalibratedRiskModel(
            base_model=lgbm_base,
            method="platt_sigmoid",
            feature_columns=feature_columns,
            platt_calibrator=platt_cal,
        ),
        "isotonic": CalibratedRiskModel(
            base_model=lgbm_base,
            method="isotonic",
            feature_columns=feature_columns,
            isotonic_calibrator=iso_cal,
        ),
    }
    selected_model = calibrated_models[selected_method]

    # 4. Evaluate strictly on held-out chronological test split
    test_prob_lr = np.clip(
        np.asarray(logistic_baseline.predict_proba(x_test)[:, 1], dtype=np.float64),
        PROB_EPS,
        1.0 - PROB_EPS,
    )
    test_prob_uncal = calibrated_models["uncalibrated"].predict_proba(splits.test)
    test_prob_platt = calibrated_models["platt_sigmoid"].predict_proba(splits.test)
    test_prob_iso = calibrated_models["isotonic"].predict_proba(splits.test)

    test_probabilities: dict[str, np.ndarray] = {
        "logistic_regression": test_prob_lr,
        "lightgbm_uncalibrated": test_prob_uncal,
        "lightgbm_platt_sigmoid": test_prob_platt,
        "lightgbm_isotonic": test_prob_iso,
        "selected": calibrated_models[selected_method].predict_proba(splits.test),
    }

    test_metrics: dict[str, ClassificationMetrics] = {
        "logistic_regression": compute_classification_metrics(y_test, test_prob_lr),
        "lightgbm_uncalibrated": compute_classification_metrics(y_test, test_prob_uncal),
        "lightgbm_platt_sigmoid": compute_classification_metrics(y_test, test_prob_platt),
        "lightgbm_isotonic": compute_classification_metrics(y_test, test_prob_iso),
    }

    return TrainingArtifacts(
        logistic_baseline=logistic_baseline,
        lgbm_base=lgbm_base,
        calibrated_models=calibrated_models,
        selected_calibration_method=selected_method,
        selected_model=selected_model,
        val_calibration_metrics=val_calibration_metrics,
        test_metrics=test_metrics,
        test_probabilities=test_probabilities,
    )


def compute_expected_costs(
    fraud_prob: np.ndarray | float,
    tx_amount: np.ndarray | float,
    estimated_margin: np.ndarray | float,
    estimated_ltv_loss: np.ndarray | float,
    config: CostConfig,
    shipping_cost: np.ndarray | float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute exact expected cost for auto_approve, manual_review, and auto_block.

    Definitions:
      C_FN = tx_amount + shipping_cost + chargeback_fee
      C_FP = estimated_margin + estimated_ltv_loss * ltv_loss_multiplier
      E[Cost(auto_approve)]  = p * C_FN
      E[Cost(auto_block)]    = (1 - p) * C_FP
      E[Cost(manual_review)] = review_cost + (1 - review_accuracy) * (p * C_FN + (1 - p) * C_FP)
    """
    p = np.clip(np.asarray(fraud_prob, dtype=np.float64), 0.0, 1.0)
    amount = np.asarray(tx_amount, dtype=np.float64)
    shipping = np.asarray(shipping_cost, dtype=np.float64)
    margin = np.asarray(estimated_margin, dtype=np.float64)
    ltv = np.asarray(estimated_ltv_loss, dtype=np.float64)

    fn_cost = amount + shipping + config.chargeback_fee
    fp_cost = margin + ltv * config.ltv_loss_multiplier

    cost_approve = p * fn_cost
    cost_block = (1.0 - p) * fp_cost
    cost_review = config.review_cost + (1.0 - config.review_accuracy) * (
        cost_approve + cost_block
    )

    return {
        "auto_approve": np.asarray(cost_approve, dtype=np.float64),
        "manual_review": np.asarray(cost_review, dtype=np.float64),
        "auto_block": np.asarray(cost_block, dtype=np.float64),
    }


def compute_cost_thresholds(
    tx_amount: np.ndarray | float,
    estimated_margin: np.ndarray | float,
    estimated_ltv_loss: np.ndarray | float,
    config: CostConfig,
    shipping_cost: np.ndarray | float = 0.0,
) -> dict[str, np.ndarray]:
    """Compute exact closed-form 2-way and 3-way probability thresholds per transaction."""
    amount = np.asarray(tx_amount, dtype=np.float64)
    shipping = np.asarray(shipping_cost, dtype=np.float64)
    margin = np.asarray(estimated_margin, dtype=np.float64)
    ltv = np.asarray(estimated_ltv_loss, dtype=np.float64)

    fn_cost = amount + shipping + config.chargeback_fee
    fp_cost = margin + ltv * config.ltv_loss_multiplier
    alpha = config.review_accuracy

    denom_2way = np.maximum(fp_cost + fn_cost, 1e-12)
    p_2way = fp_cost / denom_2way

    denom_low = np.maximum(alpha * fn_cost + (1.0 - alpha) * fp_cost, 1e-12)
    p_low = (config.review_cost + (1.0 - alpha) * fp_cost) / denom_low

    denom_high = np.maximum(alpha * fp_cost + (1.0 - alpha) * fn_cost, 1e-12)
    p_high = (alpha * fp_cost - config.review_cost) / denom_high

    return {
        "p_2way": np.asarray(np.clip(p_2way, 0.0, 1.0), dtype=np.float64),
        "p_low": np.asarray(np.clip(p_low, 0.0, 1.0), dtype=np.float64),
        "p_high": np.asarray(np.clip(p_high, 0.0, 1.0), dtype=np.float64),
        "review_band_active": np.asarray(p_low < p_high, dtype=bool),
    }


def route_transactions(
    df: pd.DataFrame,
    fraud_prob: np.ndarray,
    config: CostConfig,
    policy: PolicyName = "cost_optimal_3way",
) -> pd.DataFrame:
    """Route every transaction to auto_approve, manual_review, or auto_block under a policy."""
    probs = np.clip(np.asarray(fraud_prob, dtype=np.float64), 0.0, 1.0)
    if len(probs) != len(df):
        raise ValueError("Length of fraud_prob must match number of rows in df.")

    shipping = (
        df[SHIPPING_COST_COLUMN].to_numpy(dtype=np.float64)
        if SHIPPING_COST_COLUMN in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    tx_amount = df["tx_amount"].to_numpy(dtype=np.float64)
    est_margin = df["estimated_margin"].to_numpy(dtype=np.float64)
    est_ltv = df["estimated_ltv_loss"].to_numpy(dtype=np.float64)

    costs = compute_expected_costs(
        fraud_prob=probs,
        tx_amount=tx_amount,
        estimated_margin=est_margin,
        estimated_ltv_loss=est_ltv,
        config=config,
        shipping_cost=shipping,
    )
    thresholds = compute_cost_thresholds(
        tx_amount=tx_amount,
        estimated_margin=est_margin,
        estimated_ltv_loss=est_ltv,
        config=config,
        shipping_cost=shipping,
    )

    if policy == "approve_all":
        buckets = np.full(len(df), "auto_approve", dtype=object)
        chosen_expected_cost = costs["auto_approve"]
    elif policy == "naive_threshold_0.5":
        buckets = np.where(probs >= 0.5, "auto_block", "auto_approve")
        chosen_expected_cost = np.where(
            probs >= 0.5, costs["auto_block"], costs["auto_approve"]
        )
    elif policy == "cost_optimal_2way":
        # Deterministic tie-break: prefer auto_approve when equal
        approve_better = costs["auto_approve"] <= costs["auto_block"]
        buckets = np.where(approve_better, "auto_approve", "auto_block")
        chosen_expected_cost = np.minimum(costs["auto_approve"], costs["auto_block"])
    elif policy == "cost_optimal_3way":
        # Stack order encodes deterministic tie-breaking: auto_approve < manual_review < auto_block
        cost_matrix = np.column_stack(
            [costs["auto_approve"], costs["manual_review"], costs["auto_block"]]
        )
        labels = np.array(["auto_approve", "manual_review", "auto_block"], dtype=object)
        best_idx = np.argmin(cost_matrix, axis=1)
        buckets = labels[best_idx]
        chosen_expected_cost = cost_matrix[np.arange(len(df)), best_idx]
    else:
        raise ValueError(f"Unsupported policy: {policy}")

    tx_ids = (
        df[ID_COLUMN].astype(str).to_numpy()
        if ID_COLUMN in df.columns
        else np.array([f"TX-{i:06d}" for i in range(1, len(df) + 1)], dtype=object)
    )

    return pd.DataFrame(
        {
            ID_COLUMN: tx_ids,
            "calibrated_fraud_prob": probs,
            "cost_auto_approve": costs["auto_approve"],
            "cost_manual_review": costs["manual_review"],
            "cost_auto_block": costs["auto_block"],
            "chosen_expected_cost": chosen_expected_cost,
            "assigned_bucket": buckets.astype(str),
            "p_2way_threshold": thresholds["p_2way"],
            "p_low_threshold": thresholds["p_low"],
            "p_high_threshold": thresholds["p_high"],
        }
    )


def evaluate_policy_realized(
    df: pd.DataFrame,
    actions: Sequence[str] | np.ndarray,
    config: CostConfig,
    policy_name: str,
) -> dict[str, float | int | str | dict[str, int]]:
    """Compute exact deterministic realized cost and net margin given true labels.

    Accounting identity satisfied for every transaction and policy:
        total_net_margin == oracle_max_margin - total_net_cost
    where oracle_max_margin = sum(estimated_margin for legitimate orders).
    """
    y_true = df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    tx_amount = df["tx_amount"].to_numpy(dtype=np.float64)
    shipping = (
        df[SHIPPING_COST_COLUMN].to_numpy(dtype=np.float64)
        if SHIPPING_COST_COLUMN in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    margin = df["estimated_margin"].to_numpy(dtype=np.float64)
    ltv = df["estimated_ltv_loss"].to_numpy(dtype=np.float64) * config.ltv_loss_multiplier

    action_arr = np.asarray(actions, dtype=object)
    if len(action_arr) != len(df):
        raise ValueError("Length of actions must match number of rows in df.")

    valid_actions = {"auto_approve", "manual_review", "auto_block"}
    unknown_actions = set(action_arr.tolist()) - valid_actions
    if unknown_actions:
        raise ValueError(
            f"Unsupported triage action(s): {sorted(str(a) for a in unknown_actions)}. "
            f"Expected subset of {sorted(valid_actions)}."
        )

    fn_cost = tx_amount + shipping + config.chargeback_fee
    fp_cost = margin + ltv
    alpha = config.review_accuracy

    is_fraud = y_true == 1
    is_legit = y_true == 0

    is_approve = action_arr == "auto_approve"
    is_review = action_arr == "manual_review"
    is_block = action_arr == "auto_block"

    # Expected fraud loss (false negatives)
    fraud_loss_vec = (
        np.where(is_approve & is_fraud, fn_cost, 0.0)
        + np.where(is_review & is_fraud, (1.0 - alpha) * fn_cost, 0.0)
    )
    # Expected false-decline loss (false positives: lost margin + lost LTV)
    false_decline_loss_vec = (
        np.where(is_block & is_legit, fp_cost, 0.0)
        + np.where(is_review & is_legit, (1.0 - alpha) * fp_cost, 0.0)
    )
    # Manual review operational spend
    review_spend_vec = np.where(is_review, config.review_cost, 0.0)

    total_fraud_loss = float(np.sum(fraud_loss_vec))
    total_false_decline_loss = float(np.sum(false_decline_loss_vec))
    total_review_spend = float(np.sum(review_spend_vec))
    total_net_cost = total_fraud_loss + total_false_decline_loss + total_review_spend

    oracle_max_margin = float(np.sum(np.where(is_legit, margin, 0.0)))

    # Direct net margin verification (equals oracle_max_margin - total_net_cost)
    review_legit_margin = alpha * margin - (1.0 - alpha) * ltv - config.review_cost
    review_fraud_margin = -(1.0 - alpha) * fn_cost - config.review_cost
    realized_margin_vec = (
        np.where(is_approve & is_legit, margin, 0.0)
        + np.where(is_approve & is_fraud, -fn_cost, 0.0)
        + np.where(is_block & is_legit, -ltv, 0.0)
        + np.where(is_review & is_legit, review_legit_margin, 0.0)
        + np.where(is_review & is_fraud, review_fraud_margin, 0.0)
    )
    total_net_margin = float(np.sum(realized_margin_vec))

    return {
        "policy_name": policy_name,
        "bucket_counts": {
            "auto_approve": int(np.sum(is_approve)),
            "manual_review": int(np.sum(is_review)),
            "auto_block": int(np.sum(is_block)),
        },
        "total_net_cost": total_net_cost,
        "total_net_margin": total_net_margin,
        "oracle_max_margin": oracle_max_margin,
        "expected_fraud_loss": total_fraud_loss,
        "expected_false_decline_loss": total_false_decline_loss,
        "manual_review_spend": total_review_spend,
    }


def compare_policies(
    df: pd.DataFrame,
    fraud_prob: np.ndarray,
    config: CostConfig,
) -> dict[str, PolicyEvaluation]:
    """Compare approve_all, naive_threshold_0.5, cost_optimal_2way, and cost_optimal_3way."""
    policies: tuple[PolicyName, ...] = (
        "approve_all",
        "naive_threshold_0.5",
        "cost_optimal_2way",
        "cost_optimal_3way",
    )
    raw_evals: dict[str, dict[str, float | int | str | dict[str, int]]] = {}
    for policy in policies:
        routed = route_transactions(df, fraud_prob, config, policy=policy)
        raw_evals[policy] = evaluate_policy_realized(
            df=df,
            actions=routed["assigned_bucket"].to_numpy(),
            config=config,
            policy_name=policy,
        )

    cost_approve_all = float(raw_evals["approve_all"]["total_net_cost"])  # type: ignore[arg-type]
    cost_naive = float(raw_evals["naive_threshold_0.5"]["total_net_cost"])  # type: ignore[arg-type]
    cost_2way = float(raw_evals["cost_optimal_2way"]["total_net_cost"])  # type: ignore[arg-type]

    evaluations: dict[str, PolicyEvaluation] = {}
    for policy in policies:
        entry = raw_evals[policy]
        net_cost = float(entry["total_net_cost"])  # type: ignore[arg-type]
        bucket_counts = entry["bucket_counts"]
        assert isinstance(bucket_counts, dict)
        evaluations[policy] = PolicyEvaluation(
            policy_name=policy,
            bucket_counts={k: int(v) for k, v in bucket_counts.items()},
            total_net_cost=net_cost,
            total_net_margin=float(entry["total_net_margin"]),  # type: ignore[arg-type]
            oracle_max_margin=float(entry["oracle_max_margin"]),  # type: ignore[arg-type]
            savings_vs_approve_all=cost_approve_all - net_cost,
            savings_vs_naive_0_5=cost_naive - net_cost,
            savings_vs_2way=cost_2way - net_cost,
            expected_fraud_loss=float(entry["expected_fraud_loss"]),  # type: ignore[arg-type]
            expected_false_decline_loss=float(
                entry["expected_false_decline_loss"]  # type: ignore[arg-type]
            ),
            manual_review_spend=float(entry["manual_review_spend"]),  # type: ignore[arg-type]
        )

    return evaluations


def compute_calibration_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, float | int]]:
    """Compute uniform reliability diagram bins over [0, 1]."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bins: list[dict[str, float | int]] = []
    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx < n_bins - 1:
            mask = (p_arr >= low) & (p_arr < high)
        else:
            mask = (p_arr >= low) & (p_arr <= high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bins.append(
            {
                "bin_lower": round(low, 2),
                "bin_upper": round(high, 2),
                "count": count,
                "mean_predicted_prob": float(np.mean(p_arr[mask])),
                "empirical_fraud_rate": float(np.mean(y_arr[mask])),
            }
        )
    return bins
