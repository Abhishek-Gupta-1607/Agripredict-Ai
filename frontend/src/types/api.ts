export interface User {
  id: string;
  full_name: string;
  email: string;
  preferred_language: string;
  role: string;
  created_at: string;
}

export interface AuthResponse {
  access_token: string;
  token_type: string;
  user: User;
}

export interface LocationItem {
  id: string;
  state: string;
  district: string;
  latitude?: number | null;
  longitude?: number | null;
}

export interface Farm {
  id: string;
  user_id: string;
  name: string;
  area_hectares: number;
  irrigation_type: string;
  soil_type?: string | null;
  location: LocationItem;
  created_at: string;
}

export interface CropInfo {
  id: string;
  name: string;
  yield_model_supported: boolean;
  recommendation_supported: boolean;
  typical_season: string;
}

export interface ShapContribution {
  feature: string;
  label: string;
  value: string | number | null;
  shap_value: number;
  abs_shap_value: number;
  direction: 'increased' | 'reduced';
  explanation: string;
}

export interface YieldPredictionResult {
  crop: string;
  state: string;
  district: string;
  season: string;
  area_hectares: number;
  prediction_year: number;
  predicted_yield_t_ha: number;
  estimated_production_tonnes: number;
  regional_crop_average_t_ha?: number | null;
  national_crop_average_t_ha?: number | null;
  historical_trend: Array<{ year: number; yield_t_ha: number }>;
  uncertainty_mae_t_ha?: number | null;
  uncertainty_rmse_t_ha?: number | null;
  prediction_interval_t_ha: [number, number];
  model_version: string;
  strategy_used: string;
  limitations: string[];
}

export interface YieldPredictionApiResponse {
  prediction_id: string;
  created_at: string;
  yield_prediction: YieldPredictionResult;
  shap_explanation: {
    predicted_yield_t_ha: number;
    baseline_yield_t_ha: number;
    top_3_contributors: ShapContribution[];
    all_contributions: ShapContribution[];
    disclaimer: string;
  };
}

export interface CropSuggestion {
  rank: number;
  crop: string;
  probability: number;
  confidence_pct: number;
  yield_model_supported: boolean;
  engine_a_crop_name?: string | null;
}

export interface CropRecommendationApiResponse {
  prediction_id: string;
  top_3_crops: CropSuggestion[];
  confidence_status: string;
  uncertainty_warnings: string[];
  out_of_range_features: string[];
  location_season_disclaimer: string;
  limitations: string[];
  model_version: string;
}

export interface WeatherAlert {
  alert_type: string;
  severity: string;
  crop: string;
  message: string;
  threshold_used: string;
  data_nature: string;
  source_reference: string;
}

export interface AdvisoryApiResponse {
  advisory_id: string;
  created_at: string;
  weather_alerts: WeatherAlert[];
  advisory: {
    situation_summary: string;
    identified_concern: string[];
    recommended_action: string[];
    explanation: string;
    supporting_source: string[];
    confidence_or_evidence_status: string;
    limitations: string[];
    provider: string;
  };
  rules_triggered: Record<string, Array<{
    rule_id: string;
    severity: string;
    growth_stage: string;
    recommendation: string;
    source: string;
    limitations: string;
    expert_review_status: string;
  }>>;
  rag_citations: Array<{
    document_id: string;
    document_title: string;
    source_institution: string;
    page_number: number;
    crop: string;
    topic: string;
    similarity_score: number;
    excerpt: string;
  }>;
  yield_prediction?: YieldPredictionResult | null;
  shap_explanation?: YieldPredictionApiResponse['shap_explanation'] | null;
}

export interface PredictionHistoryItem {
  id: string;
  farm_id?: string | null;
  prediction_type: string;
  input_payload: Record<string, unknown>;
  predicted_yield_t_ha?: number | null;
  estimated_production_tonnes?: number | null;
  model_version_tag: string;
  created_at: string;
}
