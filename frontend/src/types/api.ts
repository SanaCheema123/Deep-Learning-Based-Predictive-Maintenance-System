export type Dataset = 'FD001' | 'FD002';
export interface ModelInfo { dataset:string; model:string; available:boolean; checkpoint?:string; checkpoint_sha256?:string; input_features:number; sequence_length:number; kind:string; config:Record<string,unknown> }
export interface Health { status:string; service:string }
export interface SystemStatus { status:string; loaded_model_count:number; models:ModelInfo[]; preprocessors:Record<string,boolean>; frozen_calibration_available:boolean; errors:Record<string,string> }
export interface Prediction { prediction_id:string; dataset:string; model:string; predicted_rul:number; metadata:Record<string,unknown> }
export interface HistoryRecord { prediction_id:string; timestamp_utc:string; dataset:string; model:string; predicted_rul:number; uncertainty?:Record<string,unknown>|null; input_metadata:Record<string,unknown> }
export interface HistoryResponse { items:HistoryRecord[]; limit:number; offset:number }
export interface CompareResponse {dataset:string;predictions:{prediction_id:string;model:string;predicted_rul:number}[];shared_input_metadata:Record<string,unknown>;comparable_input:boolean}
export interface ExplainResponse {dataset:string;model:string;predicted_rul:number;method:string;baseline_prediction:number;positive_contribution_interpretation:string;causal_claim:boolean;feature_importance:Record<string,unknown>[];input_metadata:Record<string,unknown>;[key:string]:unknown}
export interface SensorResponse {dataset:string;metadata:Record<string,unknown>;rows:number;features:Record<string,unknown>[];interpretation:string}
