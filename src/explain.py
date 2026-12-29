"""Local SHAP explanations and plain-English reason codes for flagged transactions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import warnings

import numpy as np
import pandas as pd
import shap

from src.data import ID_COLUMN
from src.triage import CalibratedRiskModel

DriverDirection = Literal["increases_risk", "decreases_risk"]


@dataclass(frozen=True)
class ReasonCode:
    """Single human-readable SHAP feature attribution for a transaction."""

    feature: str
    feature_value: float
    shap_value: float
    direction: DriverDirection
    reason_code: str


@dataclass(frozen=True)
class TransactionExplanation:
    """Complete local explanation for a single transaction."""

    transaction_id: str
    assigned_bucket: str
    calibrated_fraud_prob: float
    base_log_odds: float
    top_reason_codes: list[ReasonCode]


def format_reason_code(feature: str, value: float, shap_value: float) -> str:
    """Translate a feature value and TreeSHAP log-odds contribution into plain English."""
    impact = "increases risk" if shap_value >= 0.0 else "reduces risk"

    if feature == "prior_chargebacks":
        cnt = int(round(value))
        if cnt > 0:
            return f"Account has {cnt} prior chargeback(s) ({impact})"
        return f"No prior chargeback history ({impact})"

    if feature == "device_reuse_count":
        cnt = int(round(value))
        if cnt > 0:
            return f"Device fingerprint reused across {cnt} other account(s) ({impact})"
        return f"Single-account device with 0 prior reuses ({impact})"

    if feature == "shipping_billing_mismatch":
        if int(round(value)) == 1:
            return f"Shipping and billing addresses do not match ({impact})"
        return f"Shipping and billing addresses match ({impact})"

    if feature == "velocity_1h":
        cnt = int(round(value))
        return f"Short-term velocity of {cnt} order(s) in the last 1h ({impact})"

    if feature == "velocity_24h":
        cnt = int(round(value))
        return f"24-hour checkout velocity of {cnt} order(s) ({impact})"

    if feature == "amount_vs_avg_ratio":
        return f"Order amount is {value:.2f}x the customer 30-day average ({impact})"

    if feature == "tx_amount":
        return f"Transaction amount is ${value:,.2f} ({impact})"

    if feature == "avg_amount_30d":
        return f"Customer 30-day average order value is ${value:,.2f} ({impact})"

    if feature == "account_age_days":
        days = int(round(value))
        if days < 14:
            return f"Newly created account ({days} day(s) old) ({impact})"
        if days < 60:
            return f"Young account ({days} day(s) old) ({impact})"
        return f"Established account age of {days} day(s) ({impact})"

    if feature == "country_risk_score":
        return f"Billing country risk score is {value:.2f} ({impact})"

    if feature == "is_digital_goods":
        if int(round(value)) == 1:
            return f"Digital goods order with instant fulfillment ({impact})"
        return f"Physical goods shipment ({impact})"

    if feature == "tx_hour":
        hour = int(round(value))
        return f"Transaction placed at {hour:02d}:00 UTC ({impact})"

    if feature == "estimated_margin":
        return f"Estimated order gross margin is ${value:,.2f} ({impact})"

    if feature == "estimated_ltv_loss":
        return f"Estimated false-decline LTV exposure is ${value:,.2f} ({impact})"

    return f"{feature} = {value:.3f} ({impact})"


def _extract_positive_class_shap(raw_shap: Any) -> np.ndarray:
    """Normalize SHAP outputs across SHAP versions into a 2D (n_samples, n_features) array."""
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=np.float64)
    else:
        arr = np.asarray(raw_shap, dtype=np.float64)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, 2): take positive class index 1
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _extract_positive_expected_value(expected_value: Any) -> float:
    """Normalize TreeExplainer expected_value into a scalar float for the positive class."""
    arr = np.asarray(expected_value, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if arr.size > 1:
        return float(arr[1])
    return float(arr[0])


class FraudShapExplainer:
    """TreeSHAP explainer attached to a calibrated LightGBM risk model.

    Because post-hoc calibration (Platt sigmoid or Isotonic) is monotonically non-decreasing,
    the sign and relative attribution rank of TreeSHAP log-odds contributions directly explain
    each transaction's calibrated fraud risk drivers.
    """

    def __init__(self, calibrated_model: CalibratedRiskModel) -> None:
        self.calibrated_model = calibrated_model
        self.feature_columns = calibrated_model.feature_columns
        fitted_features = getattr(calibrated_model.base_model, "feature_name_", None)
        if fitted_features is not None and list(fitted_features) != list(self.feature_columns):
            raise ValueError(
                "Feature column mismatch between calibrated_model.feature_columns "
                "and base_model.feature_name_."
            )
        if (
            calibrated_model.method == "platt_sigmoid"
            and calibrated_model.platt_calibrator is not None
        ):
            slope = float(calibrated_model.platt_calibrator.coef_[0, 0])
            if slope <= 0.0:
                raise ValueError(
                    f"Non-monotonic Platt calibrator slope ({slope:.6f}) violates "
                    "TreeSHAP sign alignment with calibrated fraud probability."
                )
        self._explainer = shap.TreeExplainer(calibrated_model.base_model)
        self.base_log_odds = _extract_positive_expected_value(self._explainer.expected_value)

    def compute_shap_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Compute exact positive-class TreeSHAP matrix of shape (n_rows, n_features)."""
        x_mat = df[list(self.feature_columns)]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output.*",
                category=UserWarning,
            )
            raw_shap = self._explainer.shap_values(x_mat)
        return _extract_positive_class_shap(raw_shap)

    def explain_transactions(
        self,
        df: pd.DataFrame,
        routed_df: pd.DataFrame,
        top_k: int = 5,
    ) -> list[TransactionExplanation]:
        """Return top-k plain-English SHAP reason codes for each transaction in df."""
        if len(df) != len(routed_df):
            raise ValueError("df and routed_df must have the same length.")
        if top_k < 1 or top_k > len(self.feature_columns):
            raise ValueError(f"top_k must lie in [1, {len(self.feature_columns)}].")
        if df.empty:
            return []

        shap_matrix = self.compute_shap_matrix(df)
        explanations: list[TransactionExplanation] = []

        for row_idx in range(len(df)):
            row = df.iloc[row_idx]
            routed_row = routed_df.iloc[row_idx]
            row_shap = shap_matrix[row_idx]

            # Deterministic sort by descending absolute impact, tie-breaking by feature name
            ranked_indices = sorted(
                range(len(self.feature_columns)),
                key=lambda i: (-abs(float(row_shap[i])), self.feature_columns[i]),
            )[:top_k]

            reasons: list[ReasonCode] = []
            for feat_idx in ranked_indices:
                feat_name = self.feature_columns[feat_idx]
                feat_val = float(row[feat_name])
                shap_val = float(row_shap[feat_idx])
                direction: DriverDirection = (
                    "increases_risk" if shap_val >= 0.0 else "decreases_risk"
                )
                reasons.append(
                    ReasonCode(
                        feature=feat_name,
                        feature_value=feat_val,
                        shap_value=shap_val,
                        direction=direction,
                        reason_code=format_reason_code(feat_name, feat_val, shap_val),
                    )
                )

            explanations.append(
                TransactionExplanation(
                    transaction_id=str(routed_row[ID_COLUMN]),
                    assigned_bucket=str(routed_row["assigned_bucket"]),
                    calibrated_fraud_prob=float(routed_row["calibrated_fraud_prob"]),
                    base_log_odds=self.base_log_odds,
                    top_reason_codes=reasons,
                )
            )

        return explanations

    def explain_single(
        self,
        row: pd.Series,
        calibrated_fraud_prob: float,
        assigned_bucket: str,
        top_k: int = 5,
    ) -> TransactionExplanation:
        """Compute top-k SHAP reason codes for a single transaction row."""
        single_df = pd.DataFrame([row])
        tx_id = str(row[ID_COLUMN]) if ID_COLUMN in row.index else "TX-SINGLE"
        routed_single = pd.DataFrame(
            [
                {
                    ID_COLUMN: tx_id,
                    "assigned_bucket": assigned_bucket,
                    "calibrated_fraud_prob": calibrated_fraud_prob,
                }
            ]
        )
        return self.explain_transactions(single_df, routed_single, top_k=top_k)[0]
