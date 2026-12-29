"""Benchmark dataset adapters (IEEE-CIS, ULB Credit Card) with explicit proxy cost labeling.

All rolling/historical features computed by these adapters are strictly causal (past-only
after chronological sorting) so future transactions never leak into earlier rows.
Because public fraud benchmarks do not include merchant gross margin or customer false-decline
LTV loss, `estimated_margin` and `estimated_ltv_loss` are synthesized via configurable proxy
multipliers and explicitly labeled as proxies in both metadata and DataFrame attributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from src.data import (
    ID_COLUMN,
    SHIPPING_COST_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    DatasetMetadata,
    LeakageColumnError,
    SchemaValidationError,
    detect_leakage_columns,
    validate_transactions_df,
)

AdapterName = Literal["ieee_cis", "ulb", "generic"]


@dataclass(frozen=True)
class ProxyCostConfig:
    """Configurable proxy multipliers for external datasets lacking merchant economics.

    All outputs generated from these multipliers are explicitly labeled as proxies,
    not true merchant margin or measured customer LTV loss.
    """

    margin_rate_proxy: float = 0.30
    ltv_loss_proxy_multiplier: float = 0.50
    min_estimated_margin_proxy: float = 1.0
    min_estimated_ltv_loss_proxy: float = 15.0
    shipping_cost_proxy: float = 0.0

    def __post_init__(self) -> None:
        if self.margin_rate_proxy < 0.0:
            raise ValueError("margin_rate_proxy must be non-negative.")
        if self.ltv_loss_proxy_multiplier < 0.0:
            raise ValueError("ltv_loss_proxy_multiplier must be non-negative.")
        if self.min_estimated_margin_proxy < 0.0:
            raise ValueError("min_estimated_margin_proxy must be non-negative.")
        if self.min_estimated_ltv_loss_proxy < 0.0:
            raise ValueError("min_estimated_ltv_loss_proxy must be non-negative.")
        if self.shipping_cost_proxy < 0.0:
            raise ValueError("shipping_cost_proxy must be non-negative.")

    def proxy_labels(self) -> dict[str, str]:
        """Return explicit human-readable proxy disclosures for cost columns."""
        return {
            "estimated_margin": (
                f"PROXY: max(tx_amount * {self.margin_rate_proxy:.2f}, "
                f"${self.min_estimated_margin_proxy:.2f}) for tx_amount > 0 else $0.00"
            ),
            "estimated_ltv_loss": (
                f"PROXY: max(tx_amount * {self.ltv_loss_proxy_multiplier:.2f}, "
                f"${self.min_estimated_ltv_loss_proxy:.2f})"
            ),
            "shipping_cost": f"PROXY: ${self.shipping_cost_proxy:.2f} flat proxy",
        }


def _find_column_case_insensitive(
    df: pd.DataFrame,
    candidates: tuple[str, ...],
) -> str | None:
    """Return the actual DataFrame column name matching any candidate case-insensitively."""
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}
    for cand in candidates:
        hit = lower_map.get(cand.lower())
        if hit is not None:
            return hit
    return None


def _compute_proxy_economics(
    tx_amount: np.ndarray,
    is_digital_goods: np.ndarray,
    proxy_config: ProxyCostConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute explicitly labeled proxy margin, LTV loss, and shipping cost arrays."""
    est_margin = np.round(
        np.where(
            tx_amount > 0.0,
            np.maximum(
                tx_amount * proxy_config.margin_rate_proxy,
                proxy_config.min_estimated_margin_proxy,
            ),
            0.0,
        ),
        2,
    )
    est_ltv_loss = np.round(
        np.maximum(
            tx_amount * proxy_config.ltv_loss_proxy_multiplier,
            proxy_config.min_estimated_ltv_loss_proxy,
        ),
        2,
    )
    shipping_cost = np.round(
        np.where(is_digital_goods == 1, 0.0, proxy_config.shipping_cost_proxy),
        2,
    )
    return est_margin, est_ltv_loss, shipping_cost


def _causal_stream_velocity_and_avg(
    times_sec: np.ndarray,
    amounts: np.ndarray,
    group_keys: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly past-only 1h velocity, 24h velocity, and 30d mean amount.

    Inputs MUST already be sorted non-decreasing by `times_sec`.
    Row `i` only inspects strictly earlier indices `j < i` with `t_i - window <= t_j <= t_i`,
    guaranteeing zero future lookahead leakage.
    """
    n = len(times_sec)
    vel_1h = np.zeros(n, dtype=np.int64)
    vel_24h = np.zeros(n, dtype=np.int64)
    avg_30d = np.zeros(n, dtype=np.float64)

    def _fill_slice(indices: np.ndarray) -> None:
        t = times_sec[indices]
        a = amounts[indices]
        m = len(indices)
        # Prefix sums allow O(1) strictly past-only window sums over [left, pos)
        prefix_amt = np.zeros(m + 1, dtype=np.float64)
        prefix_amt[1:] = np.cumsum(a)

        left_1h = np.searchsorted(t, t - 3600.0, side="left")
        left_24h = np.searchsorted(t, t - 86400.0, side="left")
        left_30d = np.searchsorted(t, t - 30.0 * 86400.0, side="left")

        pos = np.arange(m, dtype=np.int64)
        v1 = pos - left_1h
        v24 = pos - left_24h
        cnt_30d = pos - left_30d
        sum_30d = prefix_amt[pos] - prefix_amt[left_30d]

        # When no prior transactions exist in the 30d window, fall back to current amount
        # so amount_vs_avg_ratio == 1.0 without using any future rows.
        mean_30d = np.where(cnt_30d > 0, sum_30d / np.maximum(cnt_30d, 1), a)

        vel_1h[indices] = v1
        vel_24h[indices] = v24
        avg_30d[indices] = np.round(mean_30d, 2)

    if group_keys is None:
        _fill_slice(np.arange(n, dtype=np.int64))
    else:
        buckets: dict[str, list[int]] = {}
        for idx, key in enumerate(group_keys):
            buckets.setdefault(str(key), []).append(idx)
        for idx_list in buckets.values():
            _fill_slice(np.asarray(idx_list, dtype=np.int64))

    return vel_1h, vel_24h, avg_30d


def _causal_device_reuse_count(
    device_keys: np.ndarray,
    entity_keys: np.ndarray,
) -> np.ndarray:
    """Count distinct prior entities seen on each device strictly before the current row."""
    n = len(device_keys)
    reuse = np.zeros(n, dtype=np.int64)
    seen_entities: dict[str, set[str]] = {}
    for idx in range(n):
        dev = str(device_keys[idx])
        if not dev or dev in {"nan", "None", ""}:
            continue
        ent = str(entity_keys[idx])
        prior_set = seen_entities.setdefault(dev, set())
        # Count prior distinct entities other than the current entity
        reuse[idx] = len(prior_set - {ent})
        prior_set.add(ent)
    return reuse


def adapt_ieee_cis_df(
    df: pd.DataFrame,
    *,
    proxy_config: ProxyCostConfig | None = None,
    reference_start: str = "2017-12-01 00:00:00",
    require_target: bool = True,
    source_name: str = "ieee_cis_adapted",
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Adapt an IEEE-CIS Fraud Detection DataFrame into the canonical pre-auth schema.

    Core column mapping:
      - `TransactionID` -> `transaction_id`
      - `TransactionDT` (elapsed seconds) -> `tx_timestamp` (plus `tx_hour`)
      - `TransactionAMT` / `TransactionAmt` -> `tx_amount`
      - `isFraud` -> `is_fraud`

    Missing merchant economics (`estimated_margin`, `estimated_ltv_loss`, `shipping_cost`)
    are derived using `proxy_config` multipliers and explicitly labeled as proxies.
    Returns `(validated_df, metadata)` with `metadata.is_synthetic = False`.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise SchemaValidationError("IEEE-CIS input must be a non-empty pandas DataFrame.")

    leakage_cols = detect_leakage_columns(df.columns)
    if leakage_cols:
        raise LeakageColumnError(
            f"Post-authorization leakage columns detected in IEEE-CIS input: {leakage_cols}"
        )

    cfg = proxy_config or ProxyCostConfig()

    id_col = _find_column_case_insensitive(df, ("TransactionID",))
    dt_col = _find_column_case_insensitive(df, ("TransactionDT",))
    amt_col = _find_column_case_insensitive(df, ("TransactionAMT", "TransactionAmt"))
    target_col = _find_column_case_insensitive(df, ("isFraud",))

    missing: list[str] = []
    if id_col is None:
        missing.append("TransactionID")
    if dt_col is None:
        missing.append("TransactionDT")
    if amt_col is None:
        missing.append("TransactionAMT")
    if require_target and target_col is None:
        missing.append("isFraud")
    if missing:
        raise SchemaValidationError(f"IEEE-CIS input missing required columns: {missing}")

    assert id_col is not None and dt_col is not None and amt_col is not None

    work = df.copy()
    if work[id_col].isna().any():
        raise SchemaValidationError(f"Column '{id_col}' contains missing values.")
    dt_series = pd.to_numeric(work[dt_col], errors="coerce")
    if dt_series.isna().any() or not np.all(np.isfinite(dt_series.to_numpy(dtype=np.float64))):
        raise SchemaValidationError(f"Column '{dt_col}' contains NaN or non-finite values.")
    if (dt_series < 0.0).any():
        raise SchemaValidationError(f"Column '{dt_col}' must be non-negative elapsed seconds.")

    work["_sort_dt"] = dt_series.to_numpy(dtype=np.float64)
    work["_sort_id"] = work[id_col].astype(str)
    work = work.sort_values(
        by=["_sort_dt", "_sort_id"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    times_sec = work["_sort_dt"].to_numpy(dtype=np.float64)
    tx_amount_series = pd.to_numeric(work[amt_col], errors="coerce")
    if tx_amount_series.isna().any() or not np.all(
        np.isfinite(tx_amount_series.to_numpy(dtype=np.float64))
    ):
        raise SchemaValidationError(f"Column '{amt_col}' contains NaN or non-finite values.")
    tx_amount = np.round(tx_amount_series.to_numpy(dtype=np.float64), 2)
    if np.any(tx_amount < 0.0):
        raise SchemaValidationError(f"Column '{amt_col}' must be non-negative.")

    base_ts = pd.Timestamp(reference_start)
    timestamps = base_ts + pd.to_timedelta(times_sec, unit="s")
    tx_hour = timestamps.hour.to_numpy(dtype=np.int64)

    # Optional pre-auth entity & product signals (strictly causal)
    card_col = _find_column_case_insensitive(work, ("card1",))
    group_keys = work[card_col].fillna("UNKNOWN").astype(str).to_numpy() if card_col else None
    vel_1h, vel_24h, avg_amount_30d = _causal_stream_velocity_and_avg(
        times_sec=times_sec,
        amounts=tx_amount,
        group_keys=group_keys,
    )
    amount_vs_avg_ratio = np.round(tx_amount / np.maximum(avg_amount_30d, 1.0), 4)

    # Account age from D1 (days since card first seen) if present, else causal first-seen elapsed
    d1_col = _find_column_case_insensitive(work, ("D1",))
    if d1_col is not None:
        d1_vals = (
            pd.to_numeric(work[d1_col], errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        account_age_days = np.maximum(np.round(d1_vals), 0.0).astype(np.int64)
    elif group_keys is not None:
        first_seen: dict[str, float] = {}
        age_list = np.zeros(len(work), dtype=np.int64)
        for idx in range(len(work)):
            key = str(group_keys[idx])
            t_cur = float(times_sec[idx])
            t_first = first_seen.setdefault(key, t_cur)
            age_list[idx] = int(max(0.0, (t_cur - t_first) / 86400.0))
        account_age_days = age_list
    else:
        account_age_days = np.zeros(len(work), dtype=np.int64)

    # ProductCD digital goods indicator ('W' is physical; C/H/R/S are digital/service)
    prod_col = _find_column_case_insensitive(work, ("ProductCD",))
    if prod_col is not None:
        prod_vals = work[prod_col].fillna("W").astype(str).str.upper()
        is_digital_goods = prod_vals.isin({"C", "H", "R", "S"}).astype(np.int64).to_numpy()
    else:
        is_digital_goods = np.zeros(len(work), dtype=np.int64)

    # Shipping/billing mismatch proxy from purchaser vs recipient email domain if both exist
    p_email = _find_column_case_insensitive(work, ("P_emaildomain",))
    r_email = _find_column_case_insensitive(work, ("R_emaildomain",))
    if p_email is not None and r_email is not None:
        p_str = work[p_email].fillna("").astype(str).str.strip().str.lower()
        r_str = work[r_email].fillna("").astype(str).str.strip().str.lower()
        mismatch = ((p_str != "") & (r_str != "") & (p_str != r_str)).astype(np.int64).to_numpy()
    else:
        mismatch = np.zeros(len(work), dtype=np.int64)

    # Strictly causal device reuse count when DeviceInfo or id_31 exists
    dev_col = _find_column_case_insensitive(work, ("DeviceInfo", "id_31"))
    if dev_col is not None:
        ent_keys = (
            group_keys
            if group_keys is not None
            else work["_sort_id"].to_numpy(dtype=object)
        )
        device_reuse_count = _causal_device_reuse_count(
            device_keys=work[dev_col].fillna("").astype(str).to_numpy(),
            entity_keys=ent_keys,
        )
    else:
        device_reuse_count = np.zeros(len(work), dtype=np.int64)

    # Prior chargebacks kept at 0 (IEEE-CIS lacks non-leaky historical chargeback counts)
    prior_chargebacks = np.zeros(len(work), dtype=np.int64)

    # Row-local non-leaky country risk proxy from addr2 (87 = US domestic baseline in IEEE-CIS)
    addr2_col = _find_column_case_insensitive(work, ("addr2",))
    if addr2_col is not None:
        addr2_num = pd.to_numeric(work[addr2_col], errors="coerce")
        country_risk_score = np.where(
            addr2_num.isna(),
            0.25,
            np.where(addr2_num == 87.0, 0.10, 0.35),
        ).astype(np.float64)
    else:
        country_risk_score = np.full(len(work), 0.15, dtype=np.float64)

    est_margin, est_ltv_loss, shipping_cost = _compute_proxy_economics(
        tx_amount=tx_amount,
        is_digital_goods=is_digital_goods,
        proxy_config=cfg,
    )

    adapted_dict: dict[str, object] = {
        ID_COLUMN: work["_sort_id"].to_numpy(),
        TIMESTAMP_COLUMN: timestamps,
        "tx_amount": tx_amount,
        "tx_hour": tx_hour,
        "account_age_days": account_age_days,
        "velocity_1h": vel_1h,
        "velocity_24h": vel_24h,
        "avg_amount_30d": avg_amount_30d,
        "amount_vs_avg_ratio": amount_vs_avg_ratio,
        "shipping_billing_mismatch": mismatch,
        "device_reuse_count": device_reuse_count,
        "is_digital_goods": is_digital_goods,
        "prior_chargebacks": prior_chargebacks,
        "country_risk_score": country_risk_score,
        "estimated_margin": est_margin,
        "estimated_ltv_loss": est_ltv_loss,
        SHIPPING_COST_COLUMN: shipping_cost,
    }
    if target_col is not None:
        adapted_dict[TARGET_COLUMN] = work[target_col].to_numpy()

    adapted_raw = pd.DataFrame(adapted_dict)
    validated = validate_transactions_df(adapted_raw, require_target=require_target)
    proxy_labels = cfg.proxy_labels()
    validated.attrs["is_synthetic"] = False
    validated.attrs["adapter"] = "ieee_cis"
    validated.attrs["cost_assumptions_are_proxies"] = True
    validated.attrs["proxy_cost_labels"] = proxy_labels

    fraud_rate = (
        float(validated[TARGET_COLUMN].mean())
        if TARGET_COLUMN in validated.columns
        else 0.0
    )
    metadata = DatasetMetadata(
        is_synthetic=False,
        source_name=source_name,
        seed=None,
        n_rows=len(validated),
        fraud_rate=fraud_rate,
        cost_assumptions_are_proxies=True,
        proxy_cost_labels=proxy_labels,
    )
    return validated, metadata


def adapt_ulb_creditcard_df(
    df: pd.DataFrame,
    *,
    proxy_config: ProxyCostConfig | None = None,
    reference_start: str = "2013-09-01 00:00:00",
    require_target: bool = True,
    source_name: str = "ulb_creditcard_adapted",
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Adapt a ULB Credit Card Fraud DataFrame (`Time`, `Amount`, `Class`) to pre-auth schema.

    All rolling stream features (`velocity_1h`, `velocity_24h`, `avg_amount_30d`) are computed
    strictly causally (past-only). Optional PCA features `V1..V28` produce only a row-local
    bounded magnitude proxy in `[0, 1]` for `country_risk_score` (zero cross-row leakage).
    Merchant economics (`estimated_margin`, `estimated_ltv_loss`, `shipping_cost`) are computed
    from configurable proxy multipliers and explicitly labeled as proxies.
    Returns `(validated_df, metadata)` with `metadata.is_synthetic = False`.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise SchemaValidationError("ULB Credit Card input must be a non-empty pandas DataFrame.")

    leakage_cols = detect_leakage_columns(df.columns)
    if leakage_cols:
        raise LeakageColumnError(
            f"Post-authorization leakage columns detected in ULB input: {leakage_cols}"
        )

    cfg = proxy_config or ProxyCostConfig()

    time_col = _find_column_case_insensitive(df, ("Time",))
    amt_col = _find_column_case_insensitive(df, ("Amount",))
    class_col = _find_column_case_insensitive(df, ("Class",))

    missing: list[str] = []
    if time_col is None:
        missing.append("Time")
    if amt_col is None:
        missing.append("Amount")
    if require_target and class_col is None:
        missing.append("Class")
    if missing:
        raise SchemaValidationError(f"ULB Credit Card input missing required columns: {missing}")

    assert time_col is not None and amt_col is not None

    work = df.copy()
    time_series = pd.to_numeric(work[time_col], errors="coerce")
    if time_series.isna().any() or not np.all(np.isfinite(time_series.to_numpy(dtype=np.float64))):
        raise SchemaValidationError(f"Column '{time_col}' contains NaN or non-finite values.")
    if (time_series < 0.0).any():
        raise SchemaValidationError(f"Column '{time_col}' must be non-negative elapsed seconds.")

    work["_orig_idx"] = np.arange(len(work), dtype=np.int64)
    work["_sort_time"] = time_series.to_numpy(dtype=np.float64)
    work = work.sort_values(
        by=["_sort_time", "_orig_idx"],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    times_sec = work["_sort_time"].to_numpy(dtype=np.float64)
    amt_series = pd.to_numeric(work[amt_col], errors="coerce")
    if amt_series.isna().any() or not np.all(np.isfinite(amt_series.to_numpy(dtype=np.float64))):
        raise SchemaValidationError(f"Column '{amt_col}' contains NaN or non-finite values.")
    tx_amount = np.round(amt_series.to_numpy(dtype=np.float64), 2)
    if np.any(tx_amount < 0.0):
        raise SchemaValidationError(f"Column '{amt_col}' must be non-negative.")

    base_ts = pd.Timestamp(reference_start)
    timestamps = base_ts + pd.to_timedelta(times_sec, unit="s")
    tx_hour = timestamps.hour.to_numpy(dtype=np.int64)

    vel_1h, vel_24h, avg_amount_30d = _causal_stream_velocity_and_avg(
        times_sec=times_sec,
        amounts=tx_amount,
        group_keys=None,
    )
    amount_vs_avg_ratio = np.round(tx_amount / np.maximum(avg_amount_30d, 1.0), 4)

    # Optional row-local PCA anomaly magnitude proxy when V1..V28 columns are present
    v_cols = [c for c in work.columns if str(c).startswith("V") and str(c)[1:].isdigit()]
    if v_cols:
        v_mat = work[v_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(v_mat)):
            raise SchemaValidationError(
                "ULB PCA feature columns V* contain NaN or infinite values."
            )
        rms = np.sqrt(np.mean(v_mat * v_mat, axis=1))
        country_risk_score = np.round(1.0 / (1.0 + np.exp(-0.5 * (rms - 2.0))), 4)
    else:
        country_risk_score = np.full(len(work), 0.15, dtype=np.float64)

    zeros_int = np.zeros(len(work), dtype=np.int64)
    est_margin, est_ltv_loss, shipping_cost = _compute_proxy_economics(
        tx_amount=tx_amount,
        is_digital_goods=zeros_int,
        proxy_config=cfg,
    )

    tx_ids = [f"ULB-{int(i) + 1:06d}" for i in work["_orig_idx"].to_numpy()]
    adapted_dict: dict[str, object] = {
        ID_COLUMN: tx_ids,
        TIMESTAMP_COLUMN: timestamps,
        "tx_amount": tx_amount,
        "tx_hour": tx_hour,
        "account_age_days": zeros_int,
        "velocity_1h": vel_1h,
        "velocity_24h": vel_24h,
        "avg_amount_30d": avg_amount_30d,
        "amount_vs_avg_ratio": amount_vs_avg_ratio,
        "shipping_billing_mismatch": zeros_int,
        "device_reuse_count": zeros_int,
        "is_digital_goods": zeros_int,
        "prior_chargebacks": zeros_int,
        "country_risk_score": country_risk_score,
        "estimated_margin": est_margin,
        "estimated_ltv_loss": est_ltv_loss,
        SHIPPING_COST_COLUMN: shipping_cost,
    }
    if class_col is not None:
        adapted_dict[TARGET_COLUMN] = work[class_col].to_numpy()

    adapted_raw = pd.DataFrame(adapted_dict)
    validated = validate_transactions_df(adapted_raw, require_target=require_target)
    proxy_labels = cfg.proxy_labels()
    validated.attrs["is_synthetic"] = False
    validated.attrs["adapter"] = "ulb"
    validated.attrs["cost_assumptions_are_proxies"] = True
    validated.attrs["proxy_cost_labels"] = proxy_labels

    fraud_rate = (
        float(validated[TARGET_COLUMN].mean())
        if TARGET_COLUMN in validated.columns
        else 0.0
    )
    metadata = DatasetMetadata(
        is_synthetic=False,
        source_name=source_name,
        seed=None,
        n_rows=len(validated),
        fraud_rate=fraud_rate,
        cost_assumptions_are_proxies=True,
        proxy_cost_labels=proxy_labels,
    )
    return validated, metadata
