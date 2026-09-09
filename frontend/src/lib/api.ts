import type {
  AdvisoryResponse,
  Crop,
  ScanResponse,
  SensorReading,
} from '@/lib/types';

/*
 * IMPORTANT
 *
 * The browser talks only to the Vite development server:
 *
 *   http://localhost:5173/api/...
 *
 * Vite then proxies /api/* to:
 *
 *   http://127.0.0.1:8000/*
 *
 * This avoids browser CORS/origin issues during development.
 */
const API_BASE_URL = '/api';

export { API_BASE_URL };

export interface HealthStatus {
  ok: boolean;
  detail?: string;
  status?: string;
  service?: string;
  version?: string;
}

export async function checkHealth(): Promise<HealthStatus> {
  try {
    const response = await fetch(`${API_BASE_URL}/health`, {
      method: 'GET',
      headers: {
        Accept: 'application/json',
      },

      // Do not use a cached health result.
      cache: 'no-store',
    });

    if (!response.ok) {
      return {
        ok: false,
        detail: `HTTP ${response.status}`,
      };
    }

    const data = (await response.json()) as {
      status?: string;
      service?: string;
      version?: string;
    };

    return {
      ok: true,
      status: data.status,
      service: data.service,
      version: data.version,
    };
  } catch (error) {
    return {
      ok: false,
      detail:
        error instanceof Error
          ? error.message
          : 'Unable to connect to backend',
    };
  }
}

export async function fetchCrops(): Promise<Crop[]> {
  const response = await fetch(`${API_BASE_URL}/crops`, {
    method: 'GET',
    headers: {
      Accept: 'application/json',
    },
    cache: 'no-store',
  });

  if (!response.ok) {
    const text = await response.text().catch(() => '');
    throw new Error(
      `Failed to fetch crops: ${response.status} ${text}`,
    );
  }

  const data = await response.json();

  /*
   * Backend may return:
   *
   * ["mango", "tomato"]
   *
   * OR:
   *
   * [{ "id": "mango" }, { "id": "tomato" }]
   *
   * OR:
   *
   * [{ "crop": "mango" }, ...]
   */

  if (!Array.isArray(data)) {
    return [];
  }

  if (data.length === 0) {
    return [];
  }

  if (typeof data[0] === 'string') {
    return data as Crop[];
  }

  if (typeof data[0] === 'object' && data[0] !== null) {
    return (data as Array<{ id?: string; crop?: string }>)
      .map((item) => item.id ?? item.crop ?? '')
      .filter(Boolean) as Crop[];
  }

  return [];
}

export interface ScanParams {
  crop: Crop;
  image: File;
  sensors: SensorReading;
  mode?: string;
  fieldId?: string | null;
}

export async function runScan(
  params: ScanParams,
): Promise<ScanResponse> {
  const form = new FormData();

  form.append('crop', params.crop);
  form.append('image', params.image);

  form.append(
    'soil_moisture_pct',
    String(params.sensors.soil_moisture_pct),
  );

  form.append(
    'air_temperature_c',
    String(params.sensors.air_temperature_c),
  );

  form.append(
    'relative_humidity_pct',
    String(params.sensors.relative_humidity_pct),
  );

  form.append(
    'soil_temperature_c',
    String(params.sensors.soil_temperature_c),
  );

  form.append(
    'soil_ph',
    String(params.sensors.soil_ph),
  );

  form.append(
    'soil_ec_ms_cm',
    String(params.sensors.soil_ec_ms_cm),
  );

  if (params.mode) {
    form.append('mode', params.mode);
  }

  if (params.fieldId) {
    form.append('field_id', params.fieldId);
  }

  const response = await fetch(`${API_BASE_URL}/scan`, {
    method: 'POST',
    body: form,
  });

  if (!response.ok) {
    const text = await response.text().catch(() => '');

    throw new Error(
      `Scan failed: ${response.status} ${text}`,
    );
  }

  return (await response.json()) as ScanResponse;
}

export async function askGroundedAdvisory(params: {
  question: string;
  fieldId?: string | null;
}): Promise<import('@/lib/types').AdvisoryResponse> {
  const response = await fetch(`${API_BASE_URL}/agrogpt/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({
      question: params.question,
      field_id: params.fieldId ?? null,
    }),
  });
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    throw new Error(`AgroGPT query failed: ${response.status} ${text}`);
  }
  const result = await response.json();
  return {
    recommendation: {},
    chatbot_reply: result.answer,
    ...result,
  };
}

export interface HistoryRecord {
  id: number;
  timestamp: string;
  scan_id?: string;
  schema_version?: string;
  scan: ScanResponse;
  observations: Array<Record<string, unknown>>;
}

export interface FieldRecord {
  field_id: string;
  farm_id: string;
  name: string;
  crop: string;
  area?: number | null;
  location?: string | null;
  created_at: string;
}

export interface RiskAssessment {
  field_id: string;
  risk_score: number;
  risk_level: string;
  factors: Array<{
    name: string;
    contribution: number;
    reason: string;
    evidence: string[];
  }>;
  warnings: string[];
  rule_version: string;
  sensor_readings?: SensorContextReading[];
}

export interface SensorContextReading {
  schema_version: string;
  sensor_id?: string | null;
  field_id: string;
  sensor_type: string;
  value: number | null;
  unit: string;
  recorded_at: string | null;
  quality: string;
  freshness: string;
  source: string;
}

export async function fetchFields(): Promise<FieldRecord[]> {
  const response = await fetch(`${API_BASE_URL}/fields`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!response.ok) throw new Error(`Failed to fetch fields: ${response.status}`);
  const data = (await response.json()) as { fields?: FieldRecord[] };
  return data.fields ?? [];
}

export async function fetchFieldRisk(fieldId: string): Promise<RiskAssessment> {
  const response = await fetch(`${API_BASE_URL}/fields/${fieldId}/risk`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!response.ok) throw new Error(`Failed to fetch field risk: ${response.status}`);
  return (await response.json()) as RiskAssessment;
}

export async function fetchFieldSensors(
  fieldId: string,
): Promise<SensorContextReading[]> {
  const response = await fetch(`${API_BASE_URL}/fields/${fieldId}/sensors/latest`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!response.ok) throw new Error(`Failed to fetch field sensors: ${response.status}`);
  return (await response.json()) as SensorContextReading[];
}

export async function fetchHistory(
  crop?: Crop,
  limit = 50,
): Promise<HistoryRecord[]> {
  const params = new URLSearchParams({ limit: String(limit) });
  if (crop) params.set('crop', crop);
  const response = await fetch(`${API_BASE_URL}/history?${params}`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!response.ok) {
    throw new Error(`Failed to fetch history: ${response.status}`);
  }
  const data = (await response.json()) as { records?: HistoryRecord[] };
  return data.records ?? [];
}

export async function compareHistoryScans(
  previousScanId: string,
  currentScanId: string,
): Promise<Record<string, unknown>> {
  const params = new URLSearchParams({
    previous_scan_id: previousScanId,
    current_scan_id: currentScanId,
  });
  const response = await fetch(`${API_BASE_URL}/history/compare?${params}`, {
    headers: { Accept: 'application/json' },
    cache: 'no-store',
  });
  if (!response.ok) throw new Error(`Failed to compare scans: ${response.status}`);
  return (await response.json()) as Record<string, unknown>;
}

export interface AdvisoryParams {
  crop: Crop;
  disease?: string;
  sensors?: SensorReading;
  language?: string;
  question: string;
}

export async function askAdvisory(
  params: AdvisoryParams,
): Promise<AdvisoryResponse> {
  const body: Record<string, unknown> = {
    crop: params.crop,
    question: params.question,
    language: params.language ?? 'en',
  };

  if (params.disease) {
    body.disease = params.disease;
  }

  if (params.sensors) {
    body.sensors = params.sensors;
  }

  const response = await fetch(`${API_BASE_URL}/advisory`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    const text = await response.text().catch(() => '');

    throw new Error(
      `Advisory failed: ${response.status} ${text}`,
    );
  }

  return (await response.json()) as AdvisoryResponse;
}