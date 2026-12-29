export type TriageBucket = "auto_approve" | "manual_review" | "auto_block";

export interface HealthResponse {
  status: "ok";
  model_family: string;
  calibration_method: string;
  is_synthetic_model: boolean;
  model_source: "serialized_bundle" | "fallback_in_memory" | "injected";
}

export interface ConfusionMatrix {
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ModelTestMetrics {
  roc_auc: number;
  pr_auc: number;
  brier_score: number;
  log_loss: number;
  confusion_matrix_at_0_5: ConfusionMatrix;
}

export interface PolicyMetrics {
  bucket_counts: Record<TriageBucket, number>;
  total_net_cost: number;
  total_net_margin: number;
  oracle_max_margin: number;
  savings_vs_approve_all: number;
  savings_vs_naive_0_5: number;
  savings_vs_2way: number;
  expected_fraud_loss: number;
  expected_false_decline_loss: number;
  manual_review_spend: number;
}

export interface CalibrationBin {
  bin_lower: number;
  bin_upper: number;
  count: number;
  mean_predicted_prob: number;
  empirical_fraud_rate: number;
}

export interface ReasonCode {
  feature: string;
  feature_value: number;
  shap_value: number;
  direction: "increases_risk" | "decreases_risk";
  reason_code: string;
}

export interface SampleFlaggedExplanation {
  transaction_id: string;
  assigned_bucket: TriageBucket;
  actual_is_fraud: number;
  tx_amount: number;
  calibrated_fraud_prob: number;
  expected_costs: Record<TriageBucket, number>;
  top_5_reason_codes: ReasonCode[];
}

export interface MetricsArtifact {
  data_summary: {
    is_synthetic: boolean;
    source_name: string;
    seed: number | null;
    n_total: number;
    n_train: number;
    n_val: number;
    n_test: number;
    fraud_rate_total: number;
    fraud_rate_train: number;
    fraud_rate_val: number;
    fraud_rate_test: number;
    split_boundaries: {
      train_start: string;
      train_end: string;
      val_start: string;
      val_end: string;
      test_start: string;
      test_end: string;
    };
    adapter?: string;
    cost_assumptions_are_proxies?: boolean;
    proxy_cost_labels?: Record<string, string>;
  };
  cost_parameters: {
    chargeback_fee: number;
    review_cost: number;
    review_accuracy: number;
    ltv_loss_multiplier: number;
  };
  model_comparison_val: Record<string, { brier_score: number; log_loss: number }>;
  selected_model: {
    model_family: string;
    calibration_method: string;
    selection_criterion: string;
  };
  model_comparison_test: Record<string, ModelTestMetrics>;
  policy_comparison_test: Record<string, PolicyMetrics>;
  calibration_bins_test: CalibrationBin[];
  sample_flagged_explanations: SampleFlaggedExplanation[];
}

export interface ScoreRequest {
  transaction_id: string;
  tx_amount: number;
  tx_hour: number;
  account_age_days: number;
  velocity_1h: number;
  velocity_24h: number;
  avg_amount_30d: number;
  amount_vs_avg_ratio: number;
  shipping_billing_mismatch: 0 | 1;
  device_reuse_count: number;
  is_digital_goods: 0 | 1;
  prior_chargebacks: number;
  country_risk_score: number;
  estimated_margin: number;
  estimated_ltv_loss: number;
  shipping_cost: number;
  chargeback_fee?: number;
  review_cost?: number;
  review_accuracy?: number;
  ltv_loss_multiplier?: number;
}

export interface ScoreResponse {
  transaction_id: string;
  calibrated_fraud_prob: number;
  bucket: TriageBucket;
  expected_costs: Record<TriageBucket, number>;
  thresholds: {
    p_low: number;
    p_2way: number;
    p_high: number;
  };
  top_5_reason_codes: ReasonCode[];
  is_synthetic_model: boolean;
}

export interface BatchScoreRequest {
  transactions: ScoreRequest[];
}

export interface BucketCounts {
  auto_approve: number;
  manual_review: number;
  auto_block: number;
}

export interface BatchSummary {
  total_transactions: number;
  bucket_counts: BucketCounts;
  mean_calibrated_fraud_prob: number;
  total_expected_cost: number;
}

export interface BatchScoreResponse {
  summary: BatchSummary;
  results: ScoreResponse[];
  is_synthetic_model: boolean;
}
