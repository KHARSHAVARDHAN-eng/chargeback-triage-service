"""Data contract, leakage checks, chronological splitting, and synthetic generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Iterable, Union

import numpy as np
import pandas as pd

PRE_AUTH_FEATURE_COLUMNS: tuple[str, ...] = (
    "tx_amount",
    "tx_hour",
    "account_age_days",
    "velocity_1h",
    "velocity_24h",
    "avg_amount_30d",
    "amount_vs_avg_ratio",
    "shipping_billing_mismatch",
    "device_reuse_count",
    "is_digital_goods",
    "prior_chargebacks",
    "country_risk_score",
    "estimated_margin",
    "estimated_ltv_loss",
)

TARGET_COLUMN: str = "is_fraud"
TIMESTAMP_COLUMN: str = "tx_timestamp"
ID_COLUMN: str = "transaction_id"
SHIPPING_COST_COLUMN: str = "shipping_cost"

DOLLAR_COLUMNS: tuple[str, ...] = (
    "tx_amount",
    "avg_amount_30d",
    "estimated_margin",
    "estimated_ltv_loss",
    "shipping_cost",
)

NON_NEGATIVE_COLUMNS: tuple[str, ...] = (
    "tx_amount",
    "account_age_days",
    "velocity_1h",
    "velocity_24h",
    "avg_amount_30d",
    "amount_vs_avg_ratio",
    "device_reuse_count",
    "prior_chargebacks",
    "estimated_margin",
    "estimated_ltv_loss",
    "shipping_cost",
)

BINARY_FEATURE_COLUMNS: tuple[str, ...] = (
    "shipping_billing_mismatch",
    "is_digital_goods",
)

FORBIDDEN_LEAKAGE_EXACT: frozenset[str] = frozenset(
    {
        "chargeback_date",
        "chargeback_received",
        "chargeback_reason_code",
        "chargeback_amount",
        "chargeback_status",
        "dispute_id",
        "dispute_status",
        "dispute_opened_at",
        "dispute_reason",
        "settlement_status",
        "settlement_date",
        "settled_amount",
        "refund_amount",
        "refund_status",
        "refund_date",
        "auth_response_code",
        "processor_decline_reason",
        "avs_post_auth_result",
        "gateway_response_code",
        "manual_review_outcome",
        "analyst_decision",
        "fraud_confirmed_at",
        "post_auth_risk_score",
        "post_auth_status",
        "issuer_response_code",
        "final_decision",
    }
)

FORBIDDEN_LEAKAGE_PREFIXES: tuple[str, ...] = (
    "post_auth_",
    "chargeback_",
    "dispute_",
    "refund_",
    "settlement_",
    "auth_response_",
)

FORBIDDEN_LEAKAGE_SUBSTRINGS: tuple[str, ...] = (
    "post_auth",
    "chargeback",
    "dispute",
    "refund",
    "settle",
    "fraud_confirm",
    "review_outcome",
    "analyst_decision",
    "auth_response",
    "processor_response",
    "gateway_response",
    "issuer_response",
    "cvv_response",
    "avs_response",
    "decline_reason",
    "final_decision",
)

ALLOWED_PRE_AUTH_COLUMNS: frozenset[str] = frozenset(
    {
        ID_COLUMN,
        TIMESTAMP_COLUMN,
        "timestamp",
        *PRE_AUTH_FEATURE_COLUMNS,
        SHIPPING_COST_COLUMN,
        TARGET_COLUMN,
    }
)


class SchemaValidationError(ValueError):
    """Raised when an input transaction table violates the pre-authorization schema."""


class LeakageColumnError(SchemaValidationError):
    """Raised when post-authorization or outcome-leakage columns are present."""


@dataclass(frozen=True)
class DatasetMetadata:
    """Metadata describing the loaded or generated transaction dataset."""

    is_synthetic: bool
    source_name: str
    seed: int | None
    n_rows: int
    fraud_rate: float
    cost_assumptions_are_proxies: bool = False
    proxy_cost_labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ChronologicalSplits:
    """Strictly time-ordered train, validation, and test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def detect_leakage_columns(columns: Iterable[str]) -> list[str]:
    """Return sorted column names that represent post-authorization leakage."""
    flagged: list[str] = []
    for col in columns:
        lower = str(col).strip().lower()
        if lower in ALLOWED_PRE_AUTH_COLUMNS:
            continue
        if (
            lower in FORBIDDEN_LEAKAGE_EXACT
            or any(lower.startswith(prefix) for prefix in FORBIDDEN_LEAKAGE_PREFIXES)
            or any(token in lower for token in FORBIDDEN_LEAKAGE_SUBSTRINGS)
        ):
            flagged.append(str(col))
    return sorted(flagged)


def validate_transactions_df(
    df: pd.DataFrame,
    *,
    require_target: bool = True,
) -> pd.DataFrame:
    """Validate and normalize a transaction log DataFrame against the strict contract.

    Checks:
    - Non-empty DataFrame
    - Zero post-authorization leakage columns
    - All required pre-authorization features, timestamp, and optional target present
    - Valid non-null timestamps
    - Zero NaNs or infinite values in numeric fields
    - Finite non-negative dollar and count columns
    - Strict domain bounds for tx_hour, country_risk_score, and binary columns
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaValidationError("Input must be a pandas DataFrame.")
    if df.empty:
        raise SchemaValidationError("Transaction dataset must not be empty.")

    leakage_cols = detect_leakage_columns(df.columns)
    if leakage_cols:
        raise LeakageColumnError(
            f"Post-authorization leakage columns detected and rejected: {leakage_cols}"
        )

    out = df.copy()
    if TIMESTAMP_COLUMN not in out.columns and "timestamp" in out.columns:
        out = out.rename(columns={"timestamp": TIMESTAMP_COLUMN})

    required_cols: list[str] = [TIMESTAMP_COLUMN, *PRE_AUTH_FEATURE_COLUMNS]
    if require_target:
        required_cols.append(TARGET_COLUMN)

    missing_cols = [col for col in required_cols if col not in out.columns]
    if missing_cols:
        raise SchemaValidationError(f"Missing required columns: {missing_cols}")

    # Parse and normalize timestamps (naive UTC-equivalent timestamps for consistent comparison)
    parsed_ts = pd.to_datetime(out[TIMESTAMP_COLUMN], errors="coerce", utc=True)
    if parsed_ts.isna().any():
        bad_count = int(parsed_ts.isna().sum())
        raise SchemaValidationError(
            f"Column '{TIMESTAMP_COLUMN}' contains {bad_count} invalid or missing timestamp(s)."
        )
    out[TIMESTAMP_COLUMN] = parsed_ts.dt.tz_convert(None)

    # Transaction ID handling
    if ID_COLUMN not in out.columns:
        out[ID_COLUMN] = [f"TX-{idx:06d}" for idx in range(1, len(out) + 1)]
    else:
        if out[ID_COLUMN].isna().any():
            raise SchemaValidationError(f"Column '{ID_COLUMN}' contains missing values.")
        out[ID_COLUMN] = out[ID_COLUMN].astype(str)
        if out[ID_COLUMN].duplicated().any():
            raise SchemaValidationError(f"Column '{ID_COLUMN}' must contain unique identifiers.")

    # Optional shipping cost column defaults to 0.0 when omitted in external uploads
    if SHIPPING_COST_COLUMN not in out.columns:
        out[SHIPPING_COST_COLUMN] = 0.0

    numeric_cols: list[str] = [*PRE_AUTH_FEATURE_COLUMNS, SHIPPING_COST_COLUMN]
    if require_target or TARGET_COLUMN in out.columns:
        numeric_cols.append(TARGET_COLUMN)

    for col in numeric_cols:
        series = pd.to_numeric(out[col], errors="coerce")
        if series.isna().any():
            raise SchemaValidationError(
                f"Column '{col}' contains NaN or non-numeric values."
            )
        values = series.to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise SchemaValidationError(f"Column '{col}' contains infinite values.")
        out[col] = series

    # Enforce finite non-negative constraints on dollar and count columns
    for col in NON_NEGATIVE_COLUMNS:
        if (out[col] < 0.0).any():
            min_val = float(out[col].min())
            raise SchemaValidationError(
                f"Column '{col}' must be non-negative (found minimum {min_val:.4f})."
            )

    # Enforce hour bounds [0, 23]
    if ((out["tx_hour"] < 0) | (out["tx_hour"] > 23)).any():
        raise SchemaValidationError("Column 'tx_hour' must lie within [0, 23].")

    # Enforce country_risk_score bounds [0, 1]
    if ((out["country_risk_score"] < 0.0) | (out["country_risk_score"] > 1.0)).any():
        raise SchemaValidationError(
            "Column 'country_risk_score' must lie within [0.0, 1.0]."
        )

    # Enforce binary columns in {0, 1}
    binary_cols: list[str] = list(BINARY_FEATURE_COLUMNS)
    if require_target or TARGET_COLUMN in out.columns:
        binary_cols.append(TARGET_COLUMN)

    for col in binary_cols:
        unique_vals = set(out[col].unique().tolist())
        if not unique_vals.issubset({0, 1, 0.0, 1.0}):
            raise SchemaValidationError(
                f"Binary column '{col}' must only contain values in {{0, 1}} "
                f"(found {sorted(unique_vals)})."
            )
        out[col] = out[col].astype(np.int64)

    ordered_cols: list[str] = [
        ID_COLUMN,
        TIMESTAMP_COLUMN,
        *PRE_AUTH_FEATURE_COLUMNS,
        SHIPPING_COST_COLUMN,
    ]
    if TARGET_COLUMN in out.columns:
        ordered_cols.append(TARGET_COLUMN)

    return out[ordered_cols].reset_index(drop=True)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    clipped = np.clip(x, -30.0, 30.0)
    result: np.ndarray = 1.0 / (1.0 + np.exp(-clipped))
    return result


def generate_synthetic_transactions(
    n_samples: int = 10_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Generate deterministic synthetic pre-authorization e-commerce transactions.

    Produces realistic class imbalance (~2-4% fraud), strictly increasing timestamps,
    non-linear behavioral fraud interactions, and realistic order economics.
    """
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100 for reliable train/val/test splits.")

    rng = np.random.default_rng(seed)

    # Strictly increasing timestamps across 90 days starting 2025-01-01 00:00:00 UTC
    total_seconds = 90 * 24 * 3600
    raw_gaps = rng.exponential(scale=1.0, size=n_samples) + 0.05
    cum_seconds = np.cumsum(raw_gaps)
    scaled_seconds = np.round((cum_seconds / cum_seconds[-1]) * total_seconds).astype(np.int64)
    # Guarantee strictly increasing second-level timestamps
    for idx in range(1, n_samples):
        if scaled_seconds[idx] <= scaled_seconds[idx - 1]:
            scaled_seconds[idx] = scaled_seconds[idx - 1] + 1

    start_ts = pd.Timestamp("2025-01-01 00:00:00")
    timestamps = start_ts + pd.to_timedelta(scaled_seconds, unit="s")
    tx_hour = timestamps.hour.to_numpy(dtype=np.int64)

    # Customer tenure: mix of brand-new accounts and established shoppers
    is_new_account = rng.random(n_samples) < 0.24
    new_ages = rng.integers(0, 21, size=n_samples)
    mature_ages = np.clip(np.round(rng.gamma(shape=2.2, scale=140.0, size=n_samples)), 15, 1800)
    account_age_days = np.where(is_new_account, new_ages, mature_ages).astype(np.int64)

    # Basket type and historical order baseline
    is_digital_goods = (rng.random(n_samples) < 0.22).astype(np.int64)
    avg_amount_30d = np.round(
        np.clip(np.exp(rng.normal(loc=4.35, scale=0.55, size=n_samples)), 12.0, 1200.0),
        2,
    )

    # Order size ratio with occasional sharp spending spikes
    base_ratio = np.exp(rng.normal(loc=0.0, scale=0.40, size=n_samples))
    spike_mask = rng.random(n_samples) < 0.075
    spike_ratio = rng.uniform(2.6, 6.5, size=n_samples)
    raw_ratio = np.where(spike_mask, spike_ratio, base_ratio)
    tx_amount = np.round(np.clip(avg_amount_30d * raw_ratio, 10.0, 2500.0), 2)
    amount_vs_avg_ratio = np.round(tx_amount / np.maximum(avg_amount_30d, 1.0), 4)

    # Velocity signals
    burst_1h = rng.random(n_samples) < 0.045
    velocity_1h = rng.poisson(lam=0.35, size=n_samples) + np.where(
        burst_1h, rng.integers(2, 6, size=n_samples), 0
    )
    burst_24h = rng.random(n_samples) < 0.055
    velocity_24h = (
        velocity_1h
        + rng.poisson(lam=1.1, size=n_samples)
        + np.where(burst_24h, rng.integers(2, 9, size=n_samples), 0)
    )

    # Identity, device, geography, and dispute history signals
    shipping_billing_mismatch = (rng.random(n_samples) < 0.11).astype(np.int64)
    device_reuse_mask = rng.random(n_samples) < 0.15
    device_reuse_count = np.where(
        device_reuse_mask, rng.integers(1, 6, size=n_samples), 0
    ).astype(np.int64)
    prior_cb_mask = rng.random(n_samples) < 0.04
    prior_chargebacks = np.where(
        prior_cb_mask, rng.integers(1, 4, size=n_samples), 0
    ).astype(np.int64)
    country_risk_score = np.round(rng.beta(a=1.15, b=6.2, size=n_samples), 4)

    # Pre-authorization economics
    shipping_cost = np.where(
        is_digital_goods == 1,
        0.0,
        np.round(4.95 + 0.025 * np.minimum(tx_amount, 400.0), 2),
    )
    digital_margin_rate = rng.uniform(0.48, 0.65, size=n_samples)
    physical_margin_rate = rng.uniform(0.24, 0.38, size=n_samples)
    margin_rate = np.where(is_digital_goods == 1, digital_margin_rate, physical_margin_rate)
    estimated_margin = np.round(np.maximum(tx_amount * margin_rate, 2.0), 2)

    estimated_ltv_loss = np.round(
        np.clip(
            18.0
            + 0.32 * avg_amount_30d
            + 13.5 * np.log1p(account_age_days)
            + rng.normal(loc=0.0, scale=10.0, size=n_samples),
            15.0,
            420.0,
        ),
        2,
    )

    # Non-linear fraud data-generating process calibrated to ~3.2% base fraud rate,
    # featuring realistic safe shoppers, ambiguous gray-zone orders, and high-certainty fraud rings.
    off_hours = ((tx_hour <= 5) | (tx_hour >= 23)).astype(np.float64)
    young_account = (account_age_days < 14).astype(np.float64)

    # Non-linear fraud-ring and behavioral interaction regimes
    int_new_digital_spike = (
        (account_age_days < 14) & (amount_vs_avg_ratio > 2.0) & (is_digital_goods == 1)
    ).astype(np.float64)
    int_ring_mismatch = (
        (device_reuse_count >= 2) & (shipping_billing_mismatch == 1)
    ).astype(np.float64)
    int_geo_velocity = (
        (country_risk_score > 0.35) & (velocity_1h >= 2)
    ).astype(np.float64)
    int_repeat_high_val = (
        (prior_chargebacks >= 1) & (tx_amount > 120.0)
    ).astype(np.float64)
    int_card_testing_burst = (
        (velocity_1h >= 3) & (device_reuse_count >= 1)
    ).astype(np.float64)
    int_late_mismatch_spike = (
        (off_hours > 0.5) & (shipping_billing_mismatch == 1) & (amount_vs_avg_ratio > 1.7)
    ).astype(np.float64)
    int_high_risk_combo = (
        (device_reuse_count >= 3) & (country_risk_score > 0.25) & (account_age_days < 60)
    ).astype(np.float64)
    int_extreme_fraud_ring = (
        (prior_chargebacks >= 2) & (device_reuse_count >= 1)
    ).astype(np.float64)
    int_loyal_safe = (
        (account_age_days > 150) & (prior_chargebacks == 0) & (device_reuse_count == 0)
    ).astype(np.float64)

    # Non-linear threshold effects (hard for linear models, natural for boosted trees)
    spike_excess = np.where(
        amount_vs_avg_ratio > 2.2,
        np.minimum(amount_vs_avg_ratio - 2.0, 4.0),
        0.0,
    )
    high_geo = np.where(country_risk_score > 0.38, (country_risk_score - 0.35) * 8.0, 0.0)

    logits = (
        -6.40
        + 0.55 * prior_chargebacks
        + 0.30 * device_reuse_count
        + 0.45 * shipping_billing_mismatch
        + 0.30 * velocity_1h
        + 0.07 * velocity_24h
        + 0.70 * spike_excess
        + high_geo
        + 0.35 * is_digital_goods
        + 0.40 * young_account
        + 0.35 * off_hours
        + 5.20 * int_new_digital_spike
        + 4.90 * int_ring_mismatch
        + 4.60 * int_geo_velocity
        + 4.40 * int_repeat_high_val
        + 4.80 * int_card_testing_burst
        + 3.60 * int_late_mismatch_spike
        + 5.50 * int_high_risk_combo
        + 6.50 * int_extreme_fraud_ring
        - 1.50 * int_loyal_safe
    )
    true_prob = _sigmoid(logits)
    is_fraud = (rng.random(n_samples) < true_prob).astype(np.int64)

    raw_df = pd.DataFrame(
        {
            ID_COLUMN: [f"TX-{idx:06d}" for idx in range(1, n_samples + 1)],
            TIMESTAMP_COLUMN: timestamps,
            "tx_amount": tx_amount,
            "tx_hour": tx_hour,
            "account_age_days": account_age_days,
            "velocity_1h": velocity_1h.astype(np.int64),
            "velocity_24h": velocity_24h.astype(np.int64),
            "avg_amount_30d": avg_amount_30d,
            "amount_vs_avg_ratio": amount_vs_avg_ratio,
            "shipping_billing_mismatch": shipping_billing_mismatch,
            "device_reuse_count": device_reuse_count,
            "is_digital_goods": is_digital_goods,
            "prior_chargebacks": prior_chargebacks,
            "country_risk_score": country_risk_score,
            "estimated_margin": estimated_margin,
            "estimated_ltv_loss": estimated_ltv_loss,
            SHIPPING_COST_COLUMN: shipping_cost,
            TARGET_COLUMN: is_fraud,
        }
    )

    validated = validate_transactions_df(raw_df, require_target=True)
    metadata = DatasetMetadata(
        is_synthetic=True,
        source_name="synthetic_ecommerce_transactions_v1",
        seed=seed,
        n_rows=len(validated),
        fraud_rate=float(validated[TARGET_COLUMN].mean()),
    )
    return validated, metadata


def chronological_split(
    df: pd.DataFrame,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
) -> ChronologicalSplits:
    """Split transactions strictly chronologically into train, validation, and test sets.

    Never shuffles randomly so future transactions cannot leak into training or calibration.
    """
    if train_frac <= 0 or val_frac <= 0 or test_frac <= 0:
        raise ValueError("Split fractions must all be strictly positive.")
    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("Split fractions must sum to 1.0.")

    validated = validate_transactions_df(df, require_target=True)
    ordered = validated.sort_values(
        by=[TIMESTAMP_COLUMN, ID_COLUMN],
        ascending=[True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    n_total = len(ordered)
    n_train = int(round(n_total * train_frac))
    n_val = int(round(n_total * val_frac))
    n_test = n_total - n_train - n_val

    if min(n_train, n_val, n_test) < 10:
        raise SchemaValidationError(
            f"Dataset too small ({n_total} rows) for 60/20/20 chronological split."
        )

    train_df = ordered.iloc[:n_train].reset_index(drop=True)
    val_end = n_train + n_val
    val_df = ordered.iloc[n_train:val_end].reset_index(drop=True)
    test_df = ordered.iloc[val_end:].reset_index(drop=True)

    # Strict chronological ordering assertions
    if train_df[TIMESTAMP_COLUMN].max() > val_df[TIMESTAMP_COLUMN].min():
        raise SchemaValidationError("Chronological split violation between train and validation.")
    if val_df[TIMESTAMP_COLUMN].max() > test_df[TIMESTAMP_COLUMN].min():
        raise SchemaValidationError("Chronological split violation between validation and test.")

    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        classes = set(split_df[TARGET_COLUMN].unique().tolist())
        if classes != {0, 1}:
            raise SchemaValidationError(
                f"Chronological '{split_name}' split must contain both fraud and non-fraud rows "
                f"(found classes {sorted(classes)})."
            )

    return ChronologicalSplits(train=train_df, val=val_df, test=test_df)


def load_transactions_file(
    source: Union[str, Path, BinaryIO],
    filename: str | None = None,
) -> tuple[pd.DataFrame, DatasetMetadata]:
    """Load and strictly validate an external CSV or Parquet transaction log."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        resolved_name = filename or path.name
        suffix = path.suffix.lower()
        try:
            if suffix == ".csv":
                raw_df = pd.read_csv(path)
            elif suffix in {".parquet", ".pq"}:
                raw_df = pd.read_parquet(path)
            else:
                raise SchemaValidationError(
                    f"Unsupported file format '{suffix}'. Expected .csv or .parquet."
                )
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError) as exc:
            if isinstance(exc, SchemaValidationError):
                raise
            raise SchemaValidationError(f"Failed to parse input file '{path}': {exc}") from exc
    else:
        resolved_name = filename or getattr(source, "name", "uploaded_file.csv")
        suffix = Path(resolved_name).suffix.lower()
        try:
            if suffix == ".csv":
                raw_df = pd.read_csv(source)
            elif suffix in {".parquet", ".pq"}:
                raw_df = pd.read_parquet(source)
            else:
                raise SchemaValidationError(
                    f"Unsupported uploaded file format '{suffix}'. Expected .csv or .parquet."
                )
        except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError, ValueError) as exc:
            if isinstance(exc, SchemaValidationError):
                raise
            raise SchemaValidationError(
                f"Failed to parse uploaded file '{resolved_name}': {exc}"
            ) from exc

    validated = validate_transactions_df(raw_df, require_target=True)
    metadata = DatasetMetadata(
        is_synthetic=False,
        source_name=resolved_name,
        seed=None,
        n_rows=len(validated),
        fraud_rate=float(validated[TARGET_COLUMN].mean()),
    )
    return validated, metadata
