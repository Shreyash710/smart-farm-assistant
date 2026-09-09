// Types matching the real FastAPI backend response shapes.

export type Crop = string;

export type Language = 'en' | 'hi';

export type SensorMode = 'manual' | 'simulator' | 'live';

export interface SensorReading {
  soil_moisture_pct: number;
  air_temperature_c: number;
  relative_humidity_pct: number;
  soil_temperature_c: number;
  soil_ph: number;
  soil_ec_ms_cm: number;
}

export function emptySensorReading(): SensorReading {
  return {
    soil_moisture_pct: 0,
    air_temperature_c: 0,
    relative_humidity_pct: 0,
    soil_temperature_c: 0,
    soil_ph: 0,
    soil_ec_ms_cm: 0,
  };
}

export interface ImageQuality {
  acceptable: boolean;
  brightness: number;
  contrast: number;
  sharpness_proxy: number;
  problems: string[];
}

export interface VisionPrediction {
  class: string;
  confidence: number;
}

export interface DiseaseVision {
  available: boolean;
  class: string;
  confidence: number;
  status: string;
  top_predictions: VisionPrediction[];
}

export interface NutrientVision {
  available: boolean;
  class: string;
  confidence: number;
  status: string;
  top_predictions: VisionPrediction[];
}

export interface PestDetection {
  class: string;
  confidence: number;
  bbox: [number, number, number, number]; // x, y, w, h
  source: string;
}

export interface VisionResult {
  disease: DiseaseVision;
  nutrient: NutrientVision;
  pests: PestDetection[];
  pest_count: number;
}

export interface EnvironmentalRisk {
  water_stress: number;
  heat_stress: number;
  waterlogging: number;
  overall_risk: number;
  fungal_environment: string;
}

export interface IrrigationAdvisory {
  status: string;
  score: number;
  reason: string;
  irrigate: boolean;
  avoid_irrigation: boolean;
}

export interface DiagnosticAttention {
  disease: number;
  nutrient: number;
  pest: number;
  combined: number;
}

export interface OverallRisk {
  score: number;
  level: string; // LOW | MODERATE | HIGH | CRITICAL
}

export interface ScanResponse {
  schema_version?: string;
  scan_id?: string;
  timestamp?: string;
  crop: Crop;
  image: string;
  image_quality: ImageQuality;
  vision: VisionResult;
  sensors: SensorReading;
  environmental_risk: EnvironmentalRisk;
  irrigation_advisory: IrrigationAdvisory;
  diagnostic_attention: DiagnosticAttention;
  overall_risk: OverallRisk;
  warnings: string[];
  recommendation: string;
  findings?: Array<{
    category: string;
    name: string;
    confidence?: number | null;
    status?: string | null;
    details?: Record<string, unknown>;
  }>;
  evidence?: Array<Record<string, unknown>>;
  model_metadata?: Array<Record<string, unknown>>;
  risk?: Record<string, unknown>;
  recommendations?: string[];
  diagnostics?: Record<string, unknown>;
}

export interface AdvisoryRecommendation {
  [key: string]: unknown;
}

export interface AdvisoryResponse {
  recommendation: AdvisoryRecommendation;
  chatbot_reply: string;
  answer?: string;
  confidence?: string;
  evidence?: Array<{
    source_type: string;
    source_id: string;
    label: string;
    detail: string;
  }>;
  warnings?: string[];
  limitations?: string[];
  recommendations?: string[];
  context_timestamp?: string;
  field_id?: string | null;
  scan_ids?: string[];
  risk_rule_version?: string | null;
}

export interface CropInfo {
  id: Crop;
  label: string;
  labelHi: string;
}

export const CROPS: CropInfo[] = [
  { id: 'apple', label: 'Apple', labelHi: 'सेब' },
  { id: 'banana', label: 'Banana', labelHi: 'केला' },
  { id: 'bell_pepper', label: 'Bell Pepper', labelHi: 'शिमला मिर्च' },
  { id: 'cherry', label: 'Cherry', labelHi: 'चेरी' },
  { id: 'citrus', label: 'Citrus', labelHi: 'सिट्रस' },
  { id: 'corn', label: 'Corn', labelHi: 'मक्का' },
  { id: 'grape', label: 'Grape', labelHi: 'अंगूर' },
  { id: 'mango', label: 'Mango', labelHi: 'आम' },
  { id: 'peach', label: 'Peach', labelHi: 'आड़ू' },
  { id: 'potato', label: 'Potato', labelHi: 'आलू' },
  { id: 'rice', label: 'Rice', labelHi: 'चावल' },
  { id: 'strawberry', label: 'Strawberry', labelHi: 'स्ट्रॉबेरी' },
  { id: 'tomato', label: 'Tomato', labelHi: 'टमाटर' },
];

export function cropLabel(id: Crop, lang: Language): string {
  const c = CROPS.find((x) => x.id === id);
  if (!c) return id;
  return lang === 'hi' ? c.labelHi : c.label;
}

export function riskTone(level: string): 'success' | 'warning' | 'destructive' | 'muted' {
  const l = level?.toUpperCase();
  if (l === 'LOW') return 'success';
  if (l === 'MODERATE' || l === 'MEDIUM') return 'warning';
  if (l === 'HIGH' || l === 'CRITICAL') return 'destructive';
  return 'muted';
}

export function irrigationTone(status: string): 'success' | 'warning' | 'destructive' | 'muted' {
  const s = status?.toUpperCase();
  if (s === 'IRRIGATE') return 'success';
  if (s === 'MONITOR') return 'warning';
  if (s === 'AVOID' || s === 'CRITICAL') return 'destructive';
  return 'muted';
}
