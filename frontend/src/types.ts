export interface User {
  id: number;
  email: string;
  full_name: string;
  role: "admin" | "analyst" | "viewer";
  is_active: boolean;
  created_at: string;
}

export interface TokenResponse {
  access_token: string;
  token_type: string;
  expires_in_minutes: number;
  user: User;
}

export interface FraudTrendPoint {
  date: string;
  total_transactions: number;
  flagged_transactions: number;
  total_amount: number;
  avg_risk_score: number;
  avg_fraud_probability?: number;
}

export interface OverviewResponse {
  total_transactions: number;
  fraudulent_transactions: number;
  genuine_transactions: number;
  fraud_amount: number;
  genuine_amount: number;
  fraud_detection_rate: number;
  average_risk_score: number;
  open_alerts_count: number;
  simulated_blocked_count: number;
  risk_distribution: Record<string, number>;
  fraud_trends: FraudTrendPoint[];
  payment_method_breakdown: Array<{
    payment_method: string;
    total_count: number;
    flagged_count: number;
    flagged_rate: number;
    total_amount: number;
  }>;
  data_is_empty: boolean;
}

export interface TransactionSummary {
  transaction_id: string;
  customer_id: string;
  amount: number;
  timestamp: string;
  merchant_id: string;
  merchant_category: string;
  payment_method: string;
  device_info: string | null;
  location: string | null;
  ip_address: string | null;
  status: string;
  is_synthetic_demo: boolean;
  fraud_probability: number | null;
  risk_score: number | null;
  risk_category: string | null;
  is_fraud_predicted: boolean | null;
  prediction_confidence: number | null;
  explanation_summary: string | null;
}

export interface SHAPContribution {
  feature: string;
  label: string;
  value: unknown;
  shap_value: number;
  abs_shap: number;
  direction: "risk_increasing" | "risk_decreasing";
}

export interface TransactionAnalysis {
  transaction_id: string;
  customer_id: string;
  amount: number;
  timestamp: string;
  merchant_id: string;
  payment_method: string;
  device_info: string | null;
  location: string | null;
  ip_address: string | null;
  status: string;
  is_synthetic_demo: boolean;
  fraud_probability: number;
  is_probability_calibrated: boolean;
  calibration_method: string | null;
  anomaly_score: number;
  risk_score: number;
  risk_category: "Low Risk" | "Medium Risk" | "High Risk";
  risk_score_is_calibrated_probability: boolean;
  risk_score_note: string;
  prediction_result: "Fraud" | "Suspicious" | "Genuine";
  is_fraud_predicted: boolean;
  decision_threshold: number;
  prediction_confidence: number;
  confidence_band: string | null;
  recommended_action: string | null;
  model_name: string;
  model_version: string;
  risk_factors: string[];
  explanation_summary: string;
  shap_explanation: {
    base_value: number;
    shap_sum: number;
    attribution_space: string;
    top_risk_factors: SHAPContribution[];
    positive_contributions: SHAPContribution[];
    negative_contributions: SHAPContribution[];
    all_contributions: SHAPContribution[];
    risk_reason_labels: string[];
    explanation_summary: string;
  };
  behavioural_analysis: {
    behavioural_analysis_available: boolean;
    status: string;
    history_status: string;
    insufficient_history: boolean;
    baseline_reliable: boolean;
    message: string;
    behavioural_risk_score: number;
    baseline: Record<string, unknown>;
    current_signals: Record<string, unknown>;
    risk_indicators: Record<string, { status?: string; triggered?: boolean; severity?: string; reason?: string }>;
    detected_deviations: string[];
  };
  model_disagreement?: {
    available?: boolean;
    shadow_model_name?: string;
    champion_probability?: number;
    shadow_probability?: number;
    absolute_difference?: number;
    level?: string;
  } | null;
  uncertainty?: {
    method?: string;
    lower_bound?: number;
    upper_bound?: number;
    half_width?: number;
    note?: string;
  } | null;
  counterfactuals?: {
    available?: boolean;
    hypothetical?: boolean;
    disclaimer?: string;
    base_probability?: number;
    decision_threshold?: number;
    already_below_threshold?: boolean;
    scenarios?: Array<{
      change_summary: string;
      hypothetical_fields?: string[];
      original_probability: number;
      hypothetical_probability: number;
      risk_reduction: number;
      crosses_below_threshold: boolean;
      hypothetical: boolean;
    }>;
  } | null;
  alert_created: boolean;
  alert_id: number | null;
  analyzed_at: string;
}

export interface FraudAlertItem {
  id: number;
  transaction_id: string;
  customer_id: string;
  amount: number | null;
  merchant_id: string | null;
  location: string | null;
  risk_score: number;
  risk_category: string;
  fraud_probability: number | null;
  status: string;
  requires_human_approval: boolean;
  risk_factors: string[];
  explanation_summary: string | null;
  review_notes: string | null;
  reviewed_at: string | null;
  created_at: string;
}

export interface CustomerBehaviour {
  customer_id: string;
  behavioural_analysis_available: boolean;
  history_status: string;
  insufficient_history: boolean;
  baseline_reliable: boolean;
  message: string;
  tx_count: number;
  avg_amount: number | null;
  max_amount: number | null;
  min_amount: number | null;
  std_amount: number | null;
  tx_frequency_per_day: number | null;
  typical_hour_utc: number | null;
  common_devices: string[];
  common_locations: string[];
  common_ip_prefixes: string[];
  risk_trend: Array<{ timestamp: string; risk_score: number; fraud_probability?: number; transaction_id?: string }>;
  last_transaction_at: string | null;
  recent_transactions: TransactionSummary[];
}

export interface GraphReport {
  customer_id: string;
  graph_risk_score: number;
  connected_component_size: number;
  shared_device_customers: string[];
  shared_ip_customers: string[];
  indicators: string[];
  ego_subgraph?: {
    nodes: Array<{
      id: string;
      entity_type: string;
      label: string;
      x: number;
      y: number;
      is_target?: boolean;
      tx_count: number;
      flagged_tx_count: number;
    }>;
    edges: Array<{ source: string; target: string }>;
  };
}

export interface AssistantBrief {
  transaction_id: string;
  summary_markdown: string;
  matched_policies: Array<{
    title: string;
    source_file: string;
    relevance_score: number;
    excerpt: string;
  }>;
  auto_block_executed: boolean;
}

export interface HealthResponse {
  status: "healthy" | "degraded";
  app_name: string;
  version: string;
  environment: string;
  demo_mode: boolean;
  database: { connected: boolean; dialect?: string };
  redis: { connected: boolean; mode?: string };
  ml_engine: { loaded: boolean; model_name?: string; model_version?: string };
  mlflow: { store_ready: boolean; mode?: string };
  timestamp: string;
}

export interface ModelRow {
  id: number;
  model_name: string;
  model_version: string;
  algorithm: string;
  model_family: string;
  imbalance_strategy: string;
  mlflow_run_id?: string | null;
  dataset_name: string;
  is_synthetic_data: boolean;
  is_calibrated: boolean;
  calibration_method: string | null;
  decision_threshold: number;
  approval_status: string;
  approved_by?: string | null;
  test_metrics: {
    precision: number;
    recall: number;
    f1_score: number;
    roc_auc: number;
    pr_auc: number;
    false_positive_rate: number;
    brier_score?: number;
    ece?: number;
    confusion_matrix?: { tn: number; fp: number; fn: number; tp: number };
    curves?: {
      pr?: { recall: number[]; precision: number[] };
      roc?: { fpr: number[]; tpr: number[] };
    };
  } | null;
}

export interface ModelsPerformanceResponse {
  active_model: ModelRow | null;
  models: ModelRow[];
  smote_cv_benchmark: Record<string, Record<string, number>>;
  dataset_metadata: Record<string, unknown>;
  global_shap_importance: Array<{
    feature: string;
    label: string;
    mean_abs_shap: number;
    mean_signed_shap: number;
  }>;
  eda_summary: Record<string, unknown>;
}

export interface RiskPolicy {
  very_low_max: number;
  low_max: number;
  medium_max: number;
  high_max: number;
  currency_symbol: "USD" | "INR";
  human_approval_required_for_block: boolean;
}

export interface BreakdownBucket {
  name: string;
  total: number;
  fraud: number;
  fraud_rate_pct: number;
  amount: number;
}

export interface AnalyticsBreakdown {
  rows_analyzed: number;
  by_location: BreakdownBucket[];
  by_payment_method: BreakdownBucket[];
  by_device: BreakdownBucket[];
  by_amount_bucket: Array<{ bucket: string; total: number; fraud: number }>;
  monthly_trends: Array<{ period: string; total: number; fraud: number; amount: number }>;
  high_risk_customers: Array<{
    customer_id: string;
    transactions: number;
    flagged: number;
    avg_risk_score: number;
    total_amount: number;
  }>;
  false_positive_analysis: {
    status: "AVAILABLE" | "AWAITING_LABELS";
    labeled_count: number;
    tp: number;
    fp: number;
    tn: number;
    fn: number;
    false_positive_rate_pct: number | null;
  };
}

export interface AssistantChatResponse {
  reply: string;
  intent: string;
  anchor_transaction_id?: string;
  citations: string[];
  matched_policies?: Array<{
    title: string;
    source_file: string;
    relevance_score: number;
    excerpt: string;
  }>;
  matches: Array<Record<string, any>>;
  auto_block_executed: boolean;
  generated_at: string;
}

export interface StreamStatus {
  enabled: boolean;
  running: boolean;
  paused: boolean;
  cap_reached: boolean;
  interval_seconds: number;
  generated_count: number;
  flagged_count: number;
  max_events: number;
  latest_tx: Record<string, any> | null;
  last_error: string | null;
}
