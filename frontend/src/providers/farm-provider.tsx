import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';

import {
  askAdvisory,
  askGroundedAdvisory,
  checkHealth,
  fetchCrops,
  fetchHistory,
  fetchFields,
  fetchFieldRisk,
  fetchFieldSensors,
  type FieldRecord,
  type RiskAssessment,
  type SensorContextReading,
  runScan,
  type HealthStatus,
} from '@/lib/api';

import {
  type AdvisoryResponse,
  type Crop,
  type Language,
  type ScanResponse,
  type SensorMode,
  type SensorReading,
  emptySensorReading,
} from '@/lib/types';

import {
  translate,
  type TranslationKey,
} from '@/lib/i18n';

export interface ScanHistoryEntry {
  id: string;
  timestamp: number;
  scan: ScanResponse;
}

export interface AdvisoryTurn {
  id: string;
  timestamp: number;
  question: string;
  reply: string;
  recommendation?: Record<string, unknown>;
  language: Language;
  grounded?: AdvisoryResponse;
}

interface FarmContextValue {
  // Language
  lang: Language;
  setLang: (l: Language) => void;
  toggleLang: () => void;
  t: (k: TranslationKey) => string;

  // Crops
  crops: Crop[];
  selectedCrop: Crop;
  setSelectedCrop: (c: Crop) => void;

  // Sensor mode
  sensorMode: SensorMode;
  setSensorMode: (m: SensorMode) => void;

  // Sensors
  sensors: SensorReading;
  setSensor: (
    key: keyof SensorReading,
    value: number,
  ) => void;
  setSensors: (s: SensorReading) => void;
  generateSimulatedSensors: () => void;

  // Scan
  scan: ScanResponse | null;
  scanLoading: boolean;
  scanError: string | null;

  scanImagePreview: string | null;
  scanImageFile: File | null;

  setScanImage: (file: File | null) => void;

  executeScan: () => Promise<void>;
  clearScan: () => void;

  // Advisory
  advisory: AdvisoryTurn | null;
  advisoryLoading: boolean;
  advisoryError: string | null;

  askQuestion: (question: string) => Promise<void>;
  clearAdvisory: () => void;

  // History
  history: ScanHistoryEntry[];
  fields: FieldRecord[];
  selectedFieldId: string | null;
  setSelectedFieldId: (fieldId: string | null) => void;
  fieldRisk: RiskAssessment | null;
  fieldSensors: SensorContextReading[];

  // Backend health
  health: HealthStatus | null;
  healthLoading: boolean;
  refreshHealth: () => Promise<void>;
}

const FarmContext =
  createContext<FarmContextValue | null>(null);

const STORAGE_KEY = 'sfa-state-v1';

interface PersistedState {
  lang: Language;
  selectedCrop: Crop;
  sensorMode: SensorMode;
  sensors: SensorReading;
  history: ScanHistoryEntry[];
}

function loadPersisted(): Partial<PersistedState> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);

    if (!raw) {
      return {};
    }

    return JSON.parse(raw) as Partial<PersistedState>;
  } catch {
    return {};
  }
}

function uid(): string {
  return (
    Math.random().toString(36).slice(2) +
    Date.now().toString(36)
  );
}

export function FarmProvider({
  children,
}: {
  children: ReactNode;
}) {
  const persisted =
    useRef<Partial<PersistedState>>(
      loadPersisted(),
    );

  const [lang, setLangState] =
    useState<Language>(
      persisted.current.lang ?? 'en',
    );

  const [crops, setCrops] = useState<Crop[]>([]);

  const [selectedCrop, setSelectedCrop] =
    useState<Crop>(
      persisted.current.selectedCrop ?? 'mango',
    );

  const changeCrop = useCallback((crop: Crop) => {
    setSelectedCrop(crop);

    // A different crop means a fresh advisory context.
    setAdvisory(null);
    setAdvisoryError(null);
  }, []);

  const [sensorMode, setSensorMode] =
    useState<SensorMode>(
      persisted.current.sensorMode ?? 'manual',
    );

  const [sensors, setSensorsState] =
    useState<SensorReading>(
      persisted.current.sensors ??
        emptySensorReading(),
    );

  const [scan, setScan] =
    useState<ScanResponse | null>(null);

  const [scanLoading, setScanLoading] =
    useState(false);

  const [scanError, setScanError] =
    useState<string | null>(null);

  const [scanImagePreview, setScanImagePreview] =
    useState<string | null>(null);

  const [scanImageFile, setScanImageFile] =
    useState<File | null>(null);

  const [advisory, setAdvisory] =
    useState<AdvisoryTurn | null>(null);

  const [advisoryLoading, setAdvisoryLoading] =
    useState(false);

  const [advisoryError, setAdvisoryError] =
    useState<string | null>(null);

  const [history, setHistory] =
    useState<ScanHistoryEntry[]>(
      persisted.current.history ?? [],
    );
  const [fields, setFields] = useState<FieldRecord[]>([]);
  const [selectedFieldId, setSelectedFieldId] = useState<string | null>(null);
  const [fieldRisk, setFieldRisk] = useState<RiskAssessment | null>(null);
  const [fieldSensors, setFieldSensors] = useState<SensorContextReading[]>([]);

  const [health, setHealth] =
    useState<HealthStatus | null>(null);

  const [healthLoading, setHealthLoading] =
    useState(false);

  /*
   * -------------------------------------------------------
   * Persist frontend state
   * -------------------------------------------------------
   */

  useEffect(() => {
    const state: PersistedState = {
      lang,
      selectedCrop,
      sensorMode,
      sensors,
      history,
    };

    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify(state),
      );
    } catch {
      // Ignore localStorage quota errors.
    }
  }, [
    lang,
    selectedCrop,
    sensorMode,
    sensors,
    history,
  ]);

  /*
   * -------------------------------------------------------
   * Translation
   * -------------------------------------------------------
   */

  const t = useCallback(
    (key: TranslationKey) =>
      translate(lang, key),
    [lang],
  );

  const setLang = useCallback(
    (language: Language) => {
      setLangState(language);
    },
    [],
  );

  const toggleLang = useCallback(() => {
    setLangState((previous) =>
      previous === 'en' ? 'hi' : 'en',
    );
  }, []);

  /*
   * -------------------------------------------------------
   * Sensors
   * -------------------------------------------------------
   */

  const setSensor = useCallback(
    (
      key: keyof SensorReading,
      value: number,
    ) => {
      setSensorsState((previous) => ({
        ...previous,
        [key]: value,
      }));
    },
    [],
  );

  const setSensors = useCallback(
    (value: SensorReading) => {
      setSensorsState(value);
    },
    [],
  );

  const generateSimulatedSensors =
    useCallback(() => {
      setSensorsState({
        soil_moisture_pct: Math.round(
          20 + Math.random() * 50,
        ),

        air_temperature_c:
          Math.round(
            (20 + Math.random() * 15) * 10,
          ) / 10,

        relative_humidity_pct:
          Math.round(
            40 + Math.random() * 40,
          ),

        soil_temperature_c:
          Math.round(
            (18 + Math.random() * 12) * 10,
          ) / 10,

        soil_ph:
          Math.round(
            (5.5 + Math.random() * 2) * 10,
          ) / 10,

        soil_ec_ms_cm:
          Math.round(
            (0.3 + Math.random() * 1.2) * 100,
          ) / 100,
      });
    }, []);

  /*
   * -------------------------------------------------------
   * Image upload
   * -------------------------------------------------------
   */

  const setScanImage = useCallback(
    (file: File | null) => {
      setScanImageFile(file);

      if (!file) {
        setScanImagePreview(null);
        return;
      }

      const reader = new FileReader();

      reader.onload = () => {
        if (
          typeof reader.result === 'string'
        ) {
          setScanImagePreview(
            reader.result,
          );
        }
      };

      reader.readAsDataURL(file);
    },
    [],
  );

  /*
   * -------------------------------------------------------
   * Scan
   * -------------------------------------------------------
   */

  const executeScan = useCallback(
    async () => {
      // Every new field scan starts a fresh AgroGPT context.
      setAdvisory(null);
      setAdvisoryError(null);

      if (!scanImageFile) {
        setScanError(
          'Please upload a plant image first.',
        );
        return;
      }

      setScanLoading(true);
      setScanError(null);

      try {
        const result = await runScan({
          crop: selectedCrop,
          image: scanImageFile,
          sensors,
          mode: sensorMode,
          fieldId: selectedFieldId,
        });

        setScan(result);

        const entry: ScanHistoryEntry = {
          id: uid(),
          timestamp: Date.now(),
          scan: result,
        };

        setHistory((previous) => [
          entry,
          ...previous,
        ].slice(0, 50));
      } catch (error) {
        setScanError(
          error instanceof Error
            ? error.message
            : 'Scan failed.',
        );
      } finally {
        setScanLoading(false);
      }
    },
    [
      scanImageFile,
      selectedCrop,
      sensors,
      sensorMode,
    ],
  );

  const clearScan = useCallback(() => {
    setScan(null);
    setScanError(null);
    setScanImageFile(null);
    setScanImagePreview(null);
  }, []);

  /*
   * -------------------------------------------------------
   * AgroGPT
   * -------------------------------------------------------
   */

  const askQuestion = useCallback(
    async (question: string) => {
      const trimmed =
        question.trim();

      if (!trimmed) {
        return;
      }

      setAdvisoryLoading(true);
      setAdvisoryError(null);

      try {
        const result: AdvisoryResponse =
          await askGroundedAdvisory({
            fieldId: selectedFieldId,
            question: trimmed,
          });

        setAdvisory({
          id: uid(),
          timestamp: Date.now(),
          question: trimmed,

          reply:
            result.chatbot_reply,

          recommendation:
            result.recommendation &&
            Object.keys(
              result.recommendation,
            ).length > 0
              ? result.recommendation
              : undefined,

          language: lang,
          grounded: result,
        });
      } catch (error) {
        setAdvisoryError(
          error instanceof Error
            ? error.message
            : 'Unable to contact AgroGPT.',
        );
      } finally {
        setAdvisoryLoading(false);
      }
    },
    [
      selectedCrop,
      scan,
      sensors,
      lang,
      selectedFieldId,
    ],
  );

  const clearAdvisory = useCallback(() => {
    setAdvisory(null);
    setAdvisoryError(null);
  }, []);

  /*
   * -------------------------------------------------------
   * Backend health
   * -------------------------------------------------------
   */

  const refreshHealth =
    useCallback(async () => {
      setHealthLoading(true);

      try {
        const result =
          await checkHealth();

        setHealth(result);
      } catch (error) {
        setHealth({
          ok: false,

          detail:
            error instanceof Error
              ? error.message
              : 'Backend unavailable',
        });
      } finally {
        setHealthLoading(false);
      }
    }, []);

  /*
   * -------------------------------------------------------
   * Initial application loading
   * -------------------------------------------------------
   */

  useEffect(() => {
    let mounted = true;

    async function initialise() {
      try {
        const cropList =
          await fetchCrops();

        if (mounted) {
          setCrops(cropList);
        }
      } catch {
        /*
         * Keep the page usable even if crop
         * loading fails temporarily.
         */
      }

      try {
        const records = await fetchHistory(undefined, 50);
        if (mounted && records.length) {
          setHistory(
            records.map((record) => ({
              id: record.scan_id ?? String(record.id),
              timestamp: Date.parse(record.timestamp),
              scan: record.scan,
            })),
          );
        }
      } catch {
        // Local history remains available when the backend is offline.
      }
      try {
        const fieldList = await fetchFields();
        if (mounted) {
          setFields(fieldList);
          setSelectedFieldId(fieldList[0]?.field_id ?? null);
        }
      } catch {
        // Field workspace remains optional for legacy/unassigned scans.
      }

      await refreshHealth();
    }

    initialise();

    return () => {
      mounted = false;
    };
  }, [refreshHealth]);

  useEffect(() => {
    if (!selectedFieldId) {
      setFieldRisk(null);
      setFieldSensors([]);
      return;
    }
    fetchFieldRisk(selectedFieldId)
      .then(setFieldRisk)
      .catch(() => setFieldRisk(null));
    fetchFieldSensors(selectedFieldId)
      .then(setFieldSensors)
      .catch(() => setFieldSensors([]));
  }, [selectedFieldId]);

  /*
   * -------------------------------------------------------
   * Continuous backend health checking
   *
   * This means:
   *
   * Frontend starts first -> disconnected
   * Backend starts later  -> automatically online
   *
   * No React restart required.
   * -------------------------------------------------------
   */

  useEffect(() => {
    const interval = window.setInterval(
      () => {
        refreshHealth();
      },
      5000,
    );

    return () => {
      window.clearInterval(
        interval,
      );
    };
  }, [refreshHealth]);

  /*
   * -------------------------------------------------------
   * Context value
   * -------------------------------------------------------
   */

  const value =
    useMemo<FarmContextValue>(
      () => ({
        lang,
        setLang,
        toggleLang,
        t,

        crops,
        selectedCrop,
        setSelectedCrop: changeCrop,

        sensorMode,
        setSensorMode,

        sensors,
        setSensor,
        setSensors,
        generateSimulatedSensors,

        scan,
        scanLoading,
        scanError,

        scanImagePreview,
        scanImageFile,

        setScanImage,
        executeScan,
        clearScan,

        advisory,
        advisoryLoading,
        advisoryError,

        askQuestion,
        clearAdvisory,

        history,
        fields,
        selectedFieldId,
        setSelectedFieldId,
        fieldRisk,
        fieldSensors,

        health,
        healthLoading,
        refreshHealth,
      }),
      [
        lang,
        setLang,
        toggleLang,
        t,

        crops,
        selectedCrop,
        changeCrop,

        sensorMode,

        sensors,
        setSensor,
        setSensors,
        generateSimulatedSensors,

        scan,
        scanLoading,
        scanError,

        scanImagePreview,
        scanImageFile,

        setScanImage,
        executeScan,
        clearScan,

        advisory,
        advisoryLoading,
        advisoryError,

        askQuestion,
        clearAdvisory,

        history,
        fields,
        selectedFieldId,
        setSelectedFieldId,
        fieldRisk,
        fieldSensors,

        health,
        healthLoading,
        refreshHealth,
      ],
    );

  return (
    <FarmContext.Provider
      value={value}
    >
      {children}
    </FarmContext.Provider>
  );
}

export function useFarm() {
  const context =
    useContext(FarmContext);

  if (!context) {
    throw new Error(
      'useFarm must be used within FarmProvider',
    );
  }

  return context;
}