"""Lightweight FastAPI pre-authorization scoring API (/health, /metrics, /score, /score/batch)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.data import (
    ID_COLUMN,
    PRE_AUTH_FEATURE_COLUMNS,
    SHIPPING_COST_COLUMN,
    DatasetMetadata,
    chronological_split,
    detect_leakage_columns,
    generate_synthetic_transactions,
)
from src.explain import FraudShapExplainer
from src.triage import (
    CalibratedRiskModel,
    CostConfig,
    route_transactions,
    train_and_calibrate_models,
)

DEFAULT_MODEL_BUNDLE_PATH = Path("artifacts/model_bundle.joblib")
DEFAULT_METRICS_ARTIFACT_PATH = Path("artifacts/metrics_and_policy.json")
DEFAULT_FRONTEND_DIST_DIR = Path("frontend/dist")
DEFAULT_ALLOWED_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
ALLOWED_ORIGINS_ENV_VAR = "TRIAGE_ALLOWED_ORIGINS"
SERVE_FRONTEND_ENV_VAR = "TRIAGE_SERVE_FRONTEND"
FRONTEND_DIST_ENV_VAR = "TRIAGE_FRONTEND_DIST_DIR"
MAX_BATCH_SCORE_SIZE = 500
ALLOWED_COST_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "chargeback_fee",
        "review_cost",
        "review_accuracy",
        "ltv_loss_multiplier",
    }
)
ModelSource = Literal["serialized_bundle", "fallback_in_memory", "injected"]


def parse_allowed_origins(raw_origins: str | None = None) -> list[str]:
    """Resolve CORS allowed origins from explicit string, env var, or local Vite defaults."""
    raw = raw_origins if raw_origins is not None else os.environ.get(ALLOWED_ORIGINS_ENV_VAR, "")
    parsed = [origin.strip() for origin in raw.split(",") if origin.strip()]
    return parsed if parsed else list(DEFAULT_ALLOWED_ORIGINS)


def should_serve_frontend(explicit: bool | None = None) -> bool:
    """Return True when FastAPI should serve the built static React bundle."""
    if explicit is not None:
        return explicit
    raw = os.environ.get(SERVE_FRONTEND_ENV_VAR, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def resolve_frontend_dist_dir(explicit: Path | None = None) -> Path:
    """Resolve path to built Vite static assets directory."""
    if explicit is not None:
        return explicit
    raw = os.environ.get(FRONTEND_DIST_ENV_VAR, "").strip()
    return Path(raw) if raw else DEFAULT_FRONTEND_DIST_DIR


class ScoreRequest(BaseModel):
    """Strict pre-authorization scoring payload; rejects post-auth leakage & extra fields."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str = Field(default="TX-LIVE-000001", min_length=1)
    tx_amount: float = Field(..., ge=0.0)
    tx_hour: int = Field(..., ge=0, le=23)
    account_age_days: float = Field(..., ge=0.0)
    velocity_1h: float = Field(..., ge=0.0)
    velocity_24h: float = Field(..., ge=0.0)
    avg_amount_30d: float = Field(..., ge=0.0)
    amount_vs_avg_ratio: float = Field(..., ge=0.0)
    shipping_billing_mismatch: Literal[0, 1]
    device_reuse_count: float = Field(..., ge=0.0)
    is_digital_goods: Literal[0, 1]
    prior_chargebacks: float = Field(..., ge=0.0)
    country_risk_score: float = Field(..., ge=0.0, le=1.0)
    estimated_margin: float = Field(..., ge=0.0)
    estimated_ltv_loss: float = Field(..., ge=0.0)
    shipping_cost: float = Field(default=0.0, ge=0.0)

    # Optional per-request asymmetric cost parameter overrides
    chargeback_fee: float | None = Field(default=None, ge=0.0)
    review_cost: float | None = Field(default=None, ge=0.0)
    review_accuracy: float | None = Field(default=None, gt=0.5, le=1.0)
    ltv_loss_multiplier: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="before")
    @classmethod
    def _reject_leakage_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            non_override_keys = [
                str(k)
                for k in data.keys()
                if str(k).strip().lower() not in ALLOWED_COST_OVERRIDE_KEYS
            ]
            leaks = detect_leakage_columns(non_override_keys)
            if leaks:
                raise ValueError(
                    f"Post-authorization leakage columns rejected at scoring time: {leaks}"
                )
        return data

    @field_validator(
        "tx_amount",
        "account_age_days",
        "velocity_1h",
        "velocity_24h",
        "avg_amount_30d",
        "amount_vs_avg_ratio",
        "device_reuse_count",
        "prior_chargebacks",
        "country_risk_score",
        "estimated_margin",
        "estimated_ltv_loss",
        "shipping_cost",
    )
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric pre-authorization features must be finite.")
        return value


class ExpectedCostsOut(BaseModel):
    """Expected dollar costs for each triage action."""

    auto_approve: float
    manual_review: float
    auto_block: float


class ThresholdsOut(BaseModel):
    """Order-specific exact analytical routing thresholds."""

    p_low: float
    p_2way: float
    p_high: float


class ReasonCodeOut(BaseModel):
    """Single TreeSHAP plain-English reason code."""

    feature: str
    feature_value: float
    shap_value: float
    direction: Literal["increases_risk", "decreases_risk"]
    reason_code: str


class ScoreResponse(BaseModel):
    """Real-time auth-time scoring response with routing decision and TreeSHAP reason codes."""

    transaction_id: str
    calibrated_fraud_prob: float
    bucket: Literal["auto_approve", "manual_review", "auto_block"]
    expected_costs: ExpectedCostsOut
    thresholds: ThresholdsOut
    top_5_reason_codes: list[ReasonCodeOut]
    is_synthetic_model: bool


class BatchScoreRequest(BaseModel):
    """Batch pre-authorization scoring payload (1 to 500 transactions)."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[ScoreRequest] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SCORE_SIZE,
    )


class BucketCountsOut(BaseModel):
    """Per-bucket routing counts for a scored transaction batch."""

    auto_approve: int
    manual_review: int
    auto_block: int


class BatchSummaryOut(BaseModel):
    """Aggregate routing and expected-cost summary for a scored batch."""

    total_transactions: int
    bucket_counts: BucketCountsOut
    mean_calibrated_fraud_prob: float
    total_expected_cost: float


class BatchScoreResponse(BaseModel):
    """Real-time batch scoring response with summary and per-order routing + SHAP."""

    summary: BatchSummaryOut
    results: list[ScoreResponse]
    is_synthetic_model: bool


def _chosen_expected_cost(res: ScoreResponse) -> float:
    """Return the expected dollar cost of the action chosen for a scored order."""
    if res.bucket == "auto_approve":
        return res.expected_costs.auto_approve
    if res.bucket == "manual_review":
        return res.expected_costs.manual_review
    return res.expected_costs.auto_block


class HealthResponse(BaseModel):
    """Service liveness and model metadata."""

    status: Literal["ok"]
    model_family: str
    calibration_method: str
    is_synthetic_model: bool
    model_source: ModelSource


@dataclass
class ScoringService:
    """In-memory calibrated LightGBM risk scorer + TreeSHAP explainer."""

    model: CalibratedRiskModel
    explainer: FraudShapExplainer
    metadata: DatasetMetadata
    default_cost_config: CostConfig = CostConfig()

    def score_transaction(self, request: ScoreRequest) -> ScoreResponse:
        """Score a single pre-authorization transaction and return 3-way routing + SHAP."""
        cfg = CostConfig(
            chargeback_fee=(
                request.chargeback_fee
                if request.chargeback_fee is not None
                else self.default_cost_config.chargeback_fee
            ),
            review_cost=(
                request.review_cost
                if request.review_cost is not None
                else self.default_cost_config.review_cost
            ),
            review_accuracy=(
                request.review_accuracy
                if request.review_accuracy is not None
                else self.default_cost_config.review_accuracy
            ),
            ltv_loss_multiplier=(
                request.ltv_loss_multiplier
                if request.ltv_loss_multiplier is not None
                else self.default_cost_config.ltv_loss_multiplier
            ),
        )

        row_dict: dict[str, object] = {
            ID_COLUMN: request.transaction_id,
            SHIPPING_COST_COLUMN: request.shipping_cost,
        }
        for col in PRE_AUTH_FEATURE_COLUMNS:
            row_dict[col] = getattr(request, col)

        single_df = pd.DataFrame([row_dict])
        prob = float(self.model.predict_proba(single_df)[0])
        routed = route_transactions(
            single_df,
            np.array([prob], dtype=np.float64),
            cfg,
            policy="cost_optimal_3way",
        )
        rt = routed.iloc[0]
        bucket_str = str(rt["assigned_bucket"])
        bucket: Literal["auto_approve", "manual_review", "auto_block"]
        if bucket_str == "auto_approve":
            bucket = "auto_approve"
        elif bucket_str == "manual_review":
            bucket = "manual_review"
        elif bucket_str == "auto_block":
            bucket = "auto_block"
        else:
            raise RuntimeError(f"Unexpected bucket assigned: {bucket_str}")

        explanation = self.explainer.explain_single(
            row=single_df.iloc[0],
            calibrated_fraud_prob=prob,
            assigned_bucket=bucket,
            top_k=5,
        )

        return ScoreResponse(
            transaction_id=request.transaction_id,
            calibrated_fraud_prob=round(prob, 6),
            bucket=bucket,
            expected_costs=ExpectedCostsOut(
                auto_approve=round(float(rt["cost_auto_approve"]), 2),
                manual_review=round(float(rt["cost_manual_review"]), 2),
                auto_block=round(float(rt["cost_auto_block"]), 2),
            ),
            thresholds=ThresholdsOut(
                p_low=round(float(rt["p_low_threshold"]), 6),
                p_2way=round(float(rt["p_2way_threshold"]), 6),
                p_high=round(float(rt["p_high_threshold"]), 6),
            ),
            top_5_reason_codes=[
                ReasonCodeOut(
                    feature=rc.feature,
                    feature_value=round(rc.feature_value, 6),
                    shap_value=round(rc.shap_value, 6),
                    direction=rc.direction,
                    reason_code=rc.reason_code,
                )
                for rc in explanation.top_reason_codes
            ],
            is_synthetic_model=self.metadata.is_synthetic,
        )

    def score_batch(self, request: BatchScoreRequest) -> BatchScoreResponse:
        """Score a batch of pre-authorization orders with summary and per-order SHAP."""
        results = [self.score_transaction(tx) for tx in request.transactions]
        n_approve = sum(1 for r in results if r.bucket == "auto_approve")
        n_review = sum(1 for r in results if r.bucket == "manual_review")
        n_block = sum(1 for r in results if r.bucket == "auto_block")
        mean_prob = sum(r.calibrated_fraud_prob for r in results) / len(results)
        total_cost = sum(_chosen_expected_cost(r) for r in results)
        return BatchScoreResponse(
            summary=BatchSummaryOut(
                total_transactions=len(results),
                bucket_counts=BucketCountsOut(
                    auto_approve=n_approve,
                    manual_review=n_review,
                    auto_block=n_block,
                ),
                mean_calibrated_fraud_prob=round(mean_prob, 6),
                total_expected_cost=round(total_cost, 2),
            ),
            results=results,
            is_synthetic_model=self.metadata.is_synthetic,
        )


def save_model_bundle(
    model: CalibratedRiskModel,
    metadata: DatasetMetadata,
    default_cost_config: CostConfig = CostConfig(),
    path: Path = DEFAULT_MODEL_BUNDLE_PATH,
) -> Path:
    """Serialize fitted calibrated model, dataset metadata, and cost defaults to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle_payload = {
        "model": model,
        "metadata": metadata,
        "default_cost_config": default_cost_config,
    }
    joblib.dump(bundle_payload, path, compress=3)
    return path


def load_model_bundle(path: Path = DEFAULT_MODEL_BUNDLE_PATH) -> ScoringService:
    """Load a pre-serialized calibrated model bundle and initialize TreeSHAP explainer."""
    if not path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {path}")
    loaded = joblib.load(path)
    if not isinstance(loaded, dict) or not {"model", "metadata", "default_cost_config"}.issubset(
        loaded.keys()
    ):
        raise ValueError(f"Malformed model bundle at {path}")

    model = loaded["model"]
    metadata = loaded["metadata"]
    default_cost_config = loaded["default_cost_config"]
    if not isinstance(model, CalibratedRiskModel):
        raise ValueError("Bundle 'model' must be a CalibratedRiskModel instance.")
    if not isinstance(metadata, DatasetMetadata):
        raise ValueError("Bundle 'metadata' must be a DatasetMetadata instance.")
    if not isinstance(default_cost_config, CostConfig):
        raise ValueError("Bundle 'default_cost_config' must be a CostConfig instance.")

    explainer = FraudShapExplainer(model)
    return ScoringService(
        model=model,
        explainer=explainer,
        metadata=metadata,
        default_cost_config=default_cost_config,
    )


@lru_cache(maxsize=1)
def get_default_scoring_service() -> ScoringService:
    """Fallback builder that fits and caches the deterministic synthetic scoring service."""
    df, metadata = generate_synthetic_transactions(n_samples=10_000, seed=42)
    splits = chronological_split(df, train_frac=0.60, val_frac=0.20, test_frac=0.20)
    artifacts = train_and_calibrate_models(splits, seed=42)
    explainer = FraudShapExplainer(artifacts.selected_model)
    return ScoringService(
        model=artifacts.selected_model,
        explainer=explainer,
        metadata=metadata,
    )


def load_or_build_scoring_service(
    bundle_path: Path = DEFAULT_MODEL_BUNDLE_PATH,
) -> tuple[ScoringService, ModelSource]:
    """Load pre-serialized model bundle if present; otherwise fall back to in-memory fit."""
    if bundle_path.is_file():
        return load_model_bundle(bundle_path), "serialized_bundle"
    return get_default_scoring_service(), "fallback_in_memory"


def create_app(
    service: ScoringService | None = None,
    bundle_path: Path | None = None,
    metrics_path: Path | None = None,
    allowed_origins: list[str] | None = None,
    serve_frontend: bool | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI app with CORS, lifespan preloading, scoring routes, and optional SPA."""
    resolved_bundle_path = bundle_path if bundle_path is not None else DEFAULT_MODEL_BUNDLE_PATH
    resolved_metrics_path = (
        metrics_path if metrics_path is not None else DEFAULT_METRICS_ARTIFACT_PATH
    )
    cors_origins = (
        list(allowed_origins) if allowed_origins is not None else parse_allowed_origins()
    )
    resolved_serve_frontend = should_serve_frontend(serve_frontend)
    resolved_frontend_dir = resolve_frontend_dist_dir(frontend_dist_dir)

    @asynccontextmanager
    async def lifespan(api_app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            api_app.state.scoring_service = service
            api_app.state.model_source = "injected"
        else:
            loaded_svc, source = load_or_build_scoring_service(resolved_bundle_path)
            api_app.state.scoring_service = loaded_svc
            api_app.state.model_source = source
        yield

    api = FastAPI(
        title="Chargeback vs. False-Decline Triage API",
        version="0.1.0",
        description=(
            "Pre-authorization calibrated fraud probability scoring, exact expected-cost "
            "3-way triage routing, policy metrics, and local TreeSHAP reason codes."
        ),
        lifespan=lifespan,
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    def _resolve_service() -> tuple[ScoringService, ModelSource]:
        existing = getattr(api.state, "scoring_service", None)
        existing_source = getattr(api.state, "model_source", None)
        if isinstance(existing, ScoringService) and existing_source in (
            "serialized_bundle",
            "fallback_in_memory",
            "injected",
        ):
            src_typed: ModelSource = existing_source
            return existing, src_typed

        if service is not None:
            api.state.scoring_service = service
            api.state.model_source = "injected"
            return service, "injected"

        loaded_svc, source = load_or_build_scoring_service(resolved_bundle_path)
        api.state.scoring_service = loaded_svc
        api.state.model_source = source
        return loaded_svc, source

    @api.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        svc, source = _resolve_service()
        return HealthResponse(
            status="ok",
            model_family="lightgbm",
            calibration_method=svc.model.method,
            is_synthetic_model=svc.metadata.is_synthetic,
            model_source=source,
        )

    @api.get("/metrics")
    def metrics() -> dict[str, Any]:
        if not resolved_metrics_path.is_file():
            raise HTTPException(
                status_code=404,
                detail=f"Metrics artifact not found at {resolved_metrics_path}",
            )
        payload = json.loads(resolved_metrics_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise HTTPException(status_code=500, detail="Malformed metrics artifact JSON.")
        return payload

    @api.post("/score", response_model=ScoreResponse)
    def score(payload: ScoreRequest) -> ScoreResponse:
        svc, _ = _resolve_service()
        return svc.score_transaction(payload)

    @api.post("/score/batch", response_model=BatchScoreResponse)
    def score_batch(payload: BatchScoreRequest) -> BatchScoreResponse:
        svc, _ = _resolve_service()
        return svc.score_batch(payload)

    if resolved_serve_frontend:
        index_html = resolved_frontend_dir / "index.html"
        assets_dir = resolved_frontend_dir / "assets"
        if index_html.is_file():
            if assets_dir.is_dir():
                api.mount(
                    "/assets",
                    StaticFiles(directory=str(assets_dir)),
                    name="frontend-assets",
                )

            @api.get("/", include_in_schema=False)
            def serve_frontend_index() -> FileResponse:
                return FileResponse(index_html)

    return api


app = create_app()
