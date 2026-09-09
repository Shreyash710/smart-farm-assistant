import { useRef, useState } from 'react';
import { useFarm } from '@/providers/farm-provider';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Select } from '@/components/ui/select';
import { Empty } from '@/components/ui/empty';
import { Spinner } from '@/components/ui/spinner';
import { SensorControl } from '@/components/common/sensor-control';
import { SectionHeader } from '@/components/common/section-header';
import { AIFindings } from '@/components/ai/ai-findings';
import { PestOverlay } from '@/components/ai/pest-overlay';
import { EnvironmentalRiskPanel, OverallRiskPanel } from '@/components/ai/risk-panel';
import { IrrigationPanel } from '@/components/ai/irrigation-panel';
import { DiagnosticAttentionPanel } from '@/components/ai/diagnostic-attention';
import {
  CROPS,
  cropLabel,
  riskTone,
  type SensorMode,
} from '@/lib/types';
import { confidence as fmtConf } from '@/lib/format';
import {
  Upload,
  ScanLine,
  Image as ImageIcon,
  Droplets,
  Thermometer,
  Cloud,
  FlaskConical,
  Zap,
  AlertTriangle,
  Lightbulb,
  Gauge,
  Sliders,
  ShieldCheck,
  Bug,
  Activity,
  ArrowRight,
} from 'lucide-react';
import { cn } from '@/lib/utils';

type RiskBadgeTone = 'success' | 'warning' | 'destructive' | 'muted';

function toneToBadge(tone: RiskBadgeTone) {
  if (tone === 'destructive') return 'destructive' as const;
  if (tone === 'warning') return 'warning' as const;
  if (tone === 'success') return 'success' as const;
  return 'secondary' as const;
}

export function FieldScanPage() {
  const farm = useFarm();
  const { t, lang } = farm;
  const fileRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const sensorModes: {
    key: SensorMode;
    label: string;
    icon: typeof Sliders;
  }[] = [
    { key: 'manual', label: t('manual'), icon: Sliders },
    { key: 'simulator', label: t('simulator'), icon: Zap },
    { key: 'live', label: t('liveEsp32'), icon: Gauge },
  ];

  const handleFile = (file: File | undefined) => {
    if (file) farm.setScanImage(file);
  };

  const cropOptions = CROPS.map((c) => ({
    value: c.id,
    label: lang === 'hi' ? c.labelHi : c.label,
  }));

  const scan = farm.scan;
  const pestCount = scan?.vision.pest_count ?? 0;
  const highestPestConfidence = scan?.vision.pests.length
    ? Math.max(...scan.vision.pests.map((p) => p.confidence))
    : 0;
  const risk = scan?.overall_risk;
  const irrigation = scan?.irrigation_advisory;

  return (
    <div className="space-y-6">
      {/* Step 1: configure the field */}
      <div className="grid gap-6 lg:grid-cols-3">
        <div className="space-y-4 lg:col-span-1">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2">
                <ScanLine className="h-4 w-4 text-primary" />
                {t('fieldScan')}
              </CardTitle>
              <p className="text-sm text-muted-foreground">
                {t('fieldScanDesc')}
              </p>
            </CardHeader>

            <CardContent className="space-y-4">
              <div className="space-y-2">
                <label className="text-sm font-medium text-foreground">
                  {t('crop')}
                </label>
                <Select
                  value={farm.selectedCrop}
                  options={cropOptions}
                  onChange={(v) => farm.setSelectedCrop(v)}
                />
              </div>

              <div className="space-y-2">
                <label className="text-sm font-medium text-foreground">
                  {t('sensorSource')}
                </label>

                <div className="grid grid-cols-3 gap-2">
                  {sensorModes.map((m) => {
                    const Icon = m.icon;
                    const active = farm.sensorMode === m.key;

                    return (
                      <button
                        key={m.key}
                        onClick={() => farm.setSensorMode(m.key)}
                        className={cn(
                          'flex flex-col items-center gap-1.5 rounded-xl border p-3 text-xs font-medium transition-all',
                          active
                            ? 'border-primary bg-primary/5 text-primary shadow-sm'
                            : 'border-border bg-card text-muted-foreground hover:bg-muted/40',
                        )}
                      >
                        <Icon className="h-4 w-4" />
                        {m.label}
                      </button>
                    );
                  })}
                </div>

                {farm.sensorMode === 'simulator' && (
                  <Button
                    variant="outline"
                    size="sm"
                    className="mt-2 w-full"
                    onClick={farm.generateSimulatedSensors}
                  >
                    <Zap className="h-3.5 w-3.5" />
                    {t('generateSimulated')}
                  </Button>
                )}

                {farm.sensorMode === 'live' && (
                  <p className="mt-2 rounded-xl border border-warning/20 bg-warning/5 px-3 py-2 text-xs text-warning">
                    {t('liveUnavailable')}: {t('liveUnavailableDesc')}
                  </p>
                )}
              </div>
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2">
                <Sliders className="h-4 w-4 text-primary" />
                {t('sensorReadings')}
              </CardTitle>
            </CardHeader>

            <CardContent className="space-y-4">
              <SensorControl
                labelKey="soilMoisture"
                unitKey="soilMoistureUnit"
                value={farm.sensors.soil_moisture_pct}
                min={0}
                max={100}
                step={1}
                onChange={(v) => farm.setSensor('soil_moisture_pct', v)}
                t={t}
                lang={lang}
                icon={<Droplets className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
              <SensorControl
                labelKey="airTemperature"
                unitKey="airTemperatureUnit"
                value={farm.sensors.air_temperature_c}
                min={0}
                max={50}
                step={0.5}
                onChange={(v) => farm.setSensor('air_temperature_c', v)}
                t={t}
                lang={lang}
                icon={<Thermometer className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
              <SensorControl
                labelKey="relativeHumidity"
                unitKey="relativeHumidityUnit"
                value={farm.sensors.relative_humidity_pct}
                min={0}
                max={100}
                step={1}
                onChange={(v) => farm.setSensor('relative_humidity_pct', v)}
                t={t}
                lang={lang}
                icon={<Cloud className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
              <SensorControl
                labelKey="soilTemperature"
                unitKey="soilTemperatureUnit"
                value={farm.sensors.soil_temperature_c}
                min={0}
                max={50}
                step={0.5}
                onChange={(v) => farm.setSensor('soil_temperature_c', v)}
                t={t}
                lang={lang}
                icon={<Thermometer className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
              <SensorControl
                labelKey="soilPh"
                unitKey="soilPhUnit"
                value={farm.sensors.soil_ph}
                min={3}
                max={10}
                step={0.1}
                onChange={(v) => farm.setSensor('soil_ph', v)}
                t={t}
                lang={lang}
                icon={<FlaskConical className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
              <SensorControl
                labelKey="soilEc"
                unitKey="soilEcUnit"
                value={farm.sensors.soil_ec_ms_cm}
                min={0}
                max={5}
                step={0.01}
                onChange={(v) => farm.setSensor('soil_ec_ms_cm', v)}
                t={t}
                lang={lang}
                icon={<Zap className="h-4 w-4" />}
                disabled={farm.sensorMode === 'live'}
              />
            </CardContent>
          </Card>
        </div>

        {/* Step 2: image and scan */}
        <div className="space-y-4 lg:col-span-2">
          <Card className="overflow-hidden">
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2">
                <ImageIcon className="h-4 w-4 text-primary" />
                {t('plantImage')}
              </CardTitle>
            </CardHeader>

            <CardContent className="space-y-4">
              {!farm.scanImagePreview && (
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragOver(true);
                  }}
                  onDragLeave={() => setDragOver(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragOver(false);
                    handleFile(e.dataTransfer.files[0]);
                  }}
                  onClick={() => fileRef.current?.click()}
                  className={cn(
                    'flex min-h-[310px] cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed p-10 text-center transition-colors',
                    dragOver
                      ? 'border-primary bg-primary/5'
                      : 'border-border hover:border-primary/40 hover:bg-muted/30',
                  )}
                >
                  <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                    <Upload className="h-7 w-7" />
                  </div>
                  <p className="mt-4 font-heading text-base font-semibold text-foreground">
                    {t('uploadImage')}
                  </p>
                  <p className="mt-1 text-sm text-muted-foreground">
                    {t('dragOrClick')}
                  </p>
                  <input
                    ref={fileRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => handleFile(e.target.files?.[0])}
                  />
                </div>
              )}

              {farm.scanImagePreview && (
                <div className="space-y-3">
                  <div className="relative overflow-hidden rounded-2xl border border-border bg-muted/20">
                    {scan && scan.vision.pests.length > 0 ? (
                      <PestOverlay
                        src={farm.scanImagePreview}
                        pests={scan.vision.pests}
                        alt="Plant scan with pest detection"
                        className="w-full"
                      />
                    ) : (
                      <img
                        src={farm.scanImagePreview}
                        alt="Plant preview"
                        className="block max-h-[440px] w-full object-contain"
                      />
                    )}

                    <button
                      aria-label={t('clear')}
                      onClick={() => farm.setScanImage(null)}
                      className="absolute right-3 top-3 rounded-full bg-card/90 px-3 py-1.5 text-xs font-medium text-muted-foreground shadow-sm backdrop-blur transition-colors hover:text-destructive"
                    >
                      ✕
                    </button>
                  </div>

                  {scan && pestCount > 0 && (
                    <div className="flex flex-wrap items-center gap-3 rounded-xl border border-destructive/20 bg-destructive/5 px-4 py-3">
                      <div className="flex items-center gap-2 font-medium text-destructive">
                        <Bug className="h-4 w-4" />
                        {pestCount} {t('detections')}
                      </div>
                      <div className="text-xs text-muted-foreground">
                        {t('highestConfidence')}: {fmtConf(highestPestConfidence)}
                      </div>
                      <div className="text-xs text-muted-foreground">
                        {lang === 'hi'
                          ? 'छवि पर लाल बॉक्स पहचान दिखाते हैं'
                          : 'Red boxes highlight detected pests'}
                      </div>
                    </div>
                  )}
                </div>
              )}

              <Button
                size="lg"
                className="w-full"
                disabled={!farm.scanImageFile || farm.scanLoading}
                onClick={farm.executeScan}
              >
                {farm.scanLoading ? (
                  <>
                    <Spinner className="h-4 w-4" />
                    {t('scanning')}
                  </>
                ) : (
                  <>
                    <ScanLine className="h-4 w-4" />
                    {t('scanPlant')}
                  </>
                )}
              </Button>

              {farm.scanError && (
                <div className="flex items-start gap-2 rounded-xl border border-destructive/20 bg-destructive/5 px-4 py-3 text-sm text-destructive">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                  <span>{farm.scanError}</span>
                </div>
              )}

              {farm.scanLoading && (
                <div className="space-y-3">
                  <div className="flex items-center gap-2 text-sm font-medium text-primary">
                    <Spinner className="h-4 w-4" />
                    {t('scanInProgress')}
                  </div>
                  <div className="grid gap-4 md:grid-cols-3">
                    {[0, 1, 2].map((i) => (
                      <div
                        key={i}
                        className="h-28 animate-pulse rounded-xl bg-muted/50"
                      />
                    ))}
                  </div>
                </div>
              )}
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Step 3: results */}
      {scan && !farm.scanLoading && (
        <div className="space-y-6 animate-fade-in">
          {/* Executive summary / hierarchy anchor */}
          <Card className="overflow-hidden border-primary/20 bg-primary/[0.025] shadow-none">
            <CardContent className="p-0">
              <div className="border-b border-border/70 px-5 py-4 md:px-6">
                <div className="flex flex-wrap items-center justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-sm">
                      <ShieldCheck className="h-5 w-5" />
                    </div>
                    <div>
                      <p className="font-heading text-base font-semibold">
                        {t('scanComplete')}
                      </p>
                      <p className="text-xs text-muted-foreground">
                        {t('scanCompleteDesc')}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 text-xs text-muted-foreground">
                    <Activity className="h-3.5 w-3.5 text-success" />
                    {cropLabel(scan.crop, lang)}
                  </div>
                </div>
              </div>

              <div className="grid gap-px bg-border md:grid-cols-4">
                <SummaryMetric
                  label={t('overallStatus')}
                  value={scan.overall_risk.level}
                  tone={toneToBadge(riskTone(scan.overall_risk.level))}
                />
                <SummaryMetric
                  label={t('pestCount')}
                  value={String(pestCount)}
                  sublabel={
                    pestCount > 0
                      ? `${t('highestConfidence')}: ${fmtConf(highestPestConfidence)}`
                      : t('noPestsDetected')
                  }
                />
                <SummaryMetric
                  label={t('irrigationStatus')}
                  value={irrigation?.status ?? t('notAvailable')}
                  sublabel={
                    irrigation
                      ? `${t('score')}: ${irrigation.score.toFixed(1)}`
                      : undefined
                  }
                />
                <SummaryMetric
                  label={t('recommendation')}
                  value={
                    scan.recommendation.length > 52
                      ? `${scan.recommendation.slice(0, 52)}…`
                      : scan.recommendation
                  }
                />
              </div>
            </CardContent>
          </Card>

          <div>
            <SectionHeader
              title={t('aiFindings')}
              description={cropLabel(scan.crop, lang)}
              icon={<ScanLine className="h-5 w-5" />}
            />
            <div className="mt-4">
              <AIFindings vision={scan.vision} t={t} />
            </div>
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <EnvironmentalRiskPanel
              risk={scan.environmental_risk}
              t={t}
            />
            <IrrigationPanel
              advisory={scan.irrigation_advisory}
              soilMoisture={scan.sensors.soil_moisture_pct}
              t={t}
            />
            <DiagnosticAttentionPanel
              attention={scan.diagnostic_attention}
              t={t}
            />
          </div>

          <div className="grid gap-4 lg:grid-cols-3">
            <OverallRiskPanel
              risk={scan.overall_risk}
              t={t}
            />

            <Card className="lg:col-span-2">
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2">
                  <ImageIcon className="h-4 w-4 text-primary" />
                  {t('imageQuality')}
                </CardTitle>
              </CardHeader>

              <CardContent>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  <QualityTile
                    label={t('acceptable')}
                    value={
                      scan.image_quality.acceptable
                        ? t('yes')
                        : t('no')
                    }
                    ok={scan.image_quality.acceptable}
                  />
                  <QualityTile
                    label={t('brightness')}
                    value={scan.image_quality.brightness.toFixed(1)}
                  />
                  <QualityTile
                    label={t('contrast')}
                    value={scan.image_quality.contrast.toFixed(1)}
                  />
                  <QualityTile
                    label={t('sharpness')}
                    value={scan.image_quality.sharpness_proxy.toFixed(1)}
                  />
                </div>

                {scan.image_quality.problems.length > 0 && (
                  <div className="mt-3 space-y-1">
                    {scan.image_quality.problems.map((p, i) => (
                      <div
                        key={i}
                        className="flex items-center gap-2 text-sm text-warning"
                      >
                        <AlertTriangle className="h-3.5 w-3.5" />
                        {p}
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2">
                  <AlertTriangle className="h-4 w-4 text-warning" />
                  {t('warnings')}
                </CardTitle>
              </CardHeader>

              <CardContent>
                {scan.warnings.length > 0 ? (
                  <div className="space-y-2">
                    {scan.warnings.map((w, i) => (
                      <div
                        key={i}
                        className="flex items-start gap-2 rounded-xl border border-warning/20 bg-warning/5 px-3 py-2 text-sm text-foreground"
                      >
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
                        {w}
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="text-sm text-muted-foreground">
                    {t('noWarnings')}
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2">
                  <Lightbulb className="h-4 w-4 text-primary" />
                  {t('recommendation')}
                </CardTitle>
              </CardHeader>
              <CardContent>
                <p className="text-sm leading-6 text-foreground">
                  {scan.recommendation}
                </p>
              </CardContent>
            </Card>
          </div>

          {/* Strong presentation cue at the bottom of the scan */}
          <Card className="border-primary/15 bg-primary/[0.025] shadow-none">
            <CardContent className="flex flex-col gap-4 p-5 md:flex-row md:items-center md:justify-between">
              <div>
                <p className="font-heading text-sm font-semibold">
                  {lang === 'hi'
                    ? 'अगला कदम: एग्रोजीपीटी से फॉलो-अप प्रश्न पूछें'
                    : 'Next step: ask AgroGPT a follow-up question'}
                </p>
                <p className="mt-1 text-xs text-muted-foreground">
                  {lang === 'hi'
                    ? 'नवीनतम स्कैन का संदर्भ स्वचालित रूप से सलाह में शामिल रहेगा।'
                    : 'Your latest scan context stays available to the advisor.'}
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs font-medium text-primary">
                <span>
                  {lang === 'hi' ? 'AgroGPT मेनू से खोलें' : 'Open from the AgroGPT menu'}
                </span>
                <ArrowRight className="h-4 w-4" />
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {!scan && !farm.scanLoading && !farm.scanError && (
        <Empty
          icon={<ScanLine className="h-10 w-10" />}
          title={t('runScan')}
          description={t('runScanDesc')}
        />
      )}
    </div>
  );
}

function SummaryMetric({
  label,
  value,
  sublabel,
  tone,
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: 'destructive' | 'warning' | 'success' | 'secondary';
}) {
  return (
    <div className="bg-card p-4">
      <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
        {label}
      </p>
      <div className="mt-1.5 flex items-center gap-2">
        {tone ? (
          <span
            className={cn(
              'rounded-full border px-2.5 py-0.5 text-xs font-semibold',
              tone === 'destructive' &&
                'border-destructive/20 bg-destructive/10 text-destructive',
              tone === 'warning' &&
                'border-warning/20 bg-warning/10 text-warning',
              tone === 'success' &&
                'border-success/20 bg-success/10 text-success',
              tone === 'secondary' &&
                'border-border bg-muted text-muted-foreground',
            )}
          >
            {value}
          </span>
        ) : (
          <p className="truncate text-sm font-semibold text-foreground">
            {value}
          </p>
        )}
      </div>
      {sublabel && (
        <p className="mt-1.5 truncate text-xs text-muted-foreground">
          {sublabel}
        </p>
      )}
    </div>
  );
}

function QualityTile({
  label,
  value,
  ok,
}: {
  label: string;
  value: string;
  ok?: boolean;
}) {
  return (
    <div className="rounded-xl border border-border bg-muted/20 p-3">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p
        className={cn(
          'mt-1 font-mono text-sm font-semibold',
          ok === true && 'text-success',
          ok === false && 'text-destructive',
          ok === undefined && 'text-foreground',
        )}
      >
        {value}
      </p>
    </div>
  );
}
