import { useMemo, type ReactNode } from 'react';
import { useFarm } from '@/providers/farm-provider';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import type { BadgeProps } from '@/components/ui/badge';
import { StatTile } from '@/components/common/stat-tile';
import { Meter } from '@/components/common/meter';
import { cropLabel, riskTone } from '@/lib/types';
import { confidence } from '@/lib/format';
import {
  ScanLine,
  Bug,
  Droplets,
  Thermometer,
  Leaf,
  MessageSquare,
  History,
  Gauge,
  ArrowRight,
  CheckCircle2,
  ClipboardCheck,
  Sparkles,
} from 'lucide-react';

type ViewKey = 'dashboard' | 'scan' | 'agrogpt' | 'history' | 'sensors';

function toneToBadge(tone: ReturnType<typeof riskTone>): NonNullable<BadgeProps['tone']> {
  if (tone === 'destructive') return 'destructive';
  if (tone === 'warning') return 'warning';
  if (tone === 'success') return 'success';
  return 'default';
}

export function DashboardPage({
  onNavigate,
}: {
  onNavigate: (view: ViewKey) => void;
}) {
  const farm = useFarm();
  const scan = farm.scan;
  const recent = farm.history[0]?.scan;
  const current = scan ?? recent;

  const diseaseLabel = current?.vision?.disease?.available
    ? current.vision.disease.class
    : farm.t('notAvailable');

  const nutrientLabel = current?.vision?.nutrient?.available
    ? current.vision.nutrient.class
    : farm.t('notAvailable');

  const pestCount = current?.vision?.pest_count ?? 0;
  const moisture =
    current?.sensors?.soil_moisture_pct ??
    farm.sensors.soil_moisture_pct;
  const temperature =
    current?.sensors?.air_temperature_c ??
    farm.sensors.air_temperature_c;
  const risk = current?.overall_risk;
  const irrigation = current?.irrigation_advisory;

  const chartPoints = useMemo(
    () => farm.history.slice(0, 8).reverse(),
    [farm.history],
  );
  const maxRisk = Math.max(
    1,
    ...chartPoints.map(
      (x) => x.scan.overall_risk.score,
    ),
  );

  return (
    <div className="space-y-6">
      {/* High-priority metrics */}
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-5">
        {farm.fields.length > 0 && (
          <Card className="md:col-span-2 xl:col-span-5">
            <CardContent className="flex flex-wrap items-center gap-3 p-4">
              <label className="text-sm font-medium" htmlFor="field-selector">
                Field
              </label>
              <select
                id="field-selector"
                className="rounded-md border bg-background px-3 py-2 text-sm"
                value={farm.selectedFieldId ?? ''}
                onChange={(event) => farm.setSelectedFieldId(event.target.value || null)}
              >
                {farm.fields.map((field) => (
                  <option key={field.field_id} value={field.field_id}>
                    {field.name} ({cropLabel(field.crop, farm.lang)})
                  </option>
                ))}
              </select>
              {farm.fieldRisk && (
                <span className="text-sm">
                  Risk: <strong>{farm.fieldRisk.risk_level}</strong> ({farm.fieldRisk.risk_score})
                </span>
              )}
              {farm.fieldRisk?.warnings.map((warning) => (
                <span key={warning} className="text-xs text-muted-foreground">
                  {warning}
                </span>
              ))}
              {farm.fieldRisk && farm.fieldRisk.factors.length > 0 && (
                <div className="basis-full text-xs text-muted-foreground">
                  <strong>Why:</strong>{' '}
                  {farm.fieldRisk.factors
                    .map((factor) => `${factor.reason} (${factor.contribution >= 0 ? '+' : ''}${factor.contribution})`)
                    .join(' ')}
                </div>
              )}
              {farm.fieldRisk && farm.history.length > 0 && (
                <div className="basis-full text-xs text-muted-foreground">
                  Recent activity:{' '}
                  {farm.history.slice(0, 3).map((entry) => (
                    <span key={entry.id} className="mr-3">
                      {new Date(entry.timestamp).toLocaleDateString()} · {entry.scan.overall_risk.level}
                    </span>
                  ))}
                </div>
              )}
              <div className="basis-full border-t pt-2 text-xs text-muted-foreground">
                <strong>Environmental evidence</strong>
                {farm.fieldSensors.length > 0 ? (
                  <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
                    {farm.fieldSensors.slice(0, 6).map((sensor) => (
                      <span key={sensor.sensor_type}>
                        {sensor.sensor_type}: {sensor.value ?? '—'} {sensor.unit} · {sensor.freshness} · {sensor.quality}
                        {sensor.recorded_at ? ` · ${new Date(sensor.recorded_at).toLocaleString()}` : ' · time unknown'}
                      </span>
                    ))}
                  </div>
                ) : (
                  <div className="mt-1">No sensor readings are available for this field.</div>
                )}
              </div>
            </CardContent>
          </Card>
        )}
        <StatTile
          icon={<Leaf className="h-4 w-4" />}
          label={farm.t('currentCrop')}
          value={cropLabel(farm.selectedCrop, farm.lang)}
        />
        <StatTile
          icon={<ScanLine className="h-4 w-4" />}
          label={farm.t('kpiDisease')}
          value={diseaseLabel}
        />
        <StatTile
          icon={<Leaf className="h-4 w-4" />}
          label={farm.t('kpiNutrient')}
          value={nutrientLabel}
        />
        <StatTile
          icon={<Bug className="h-4 w-4" />}
          label={farm.t('kpiPestCount')}
          value={String(pestCount)}
        />
        <StatTile
          icon={<Droplets className="h-4 w-4" />}
          label={farm.t('kpiSoilMoisture')}
          value={`${moisture.toFixed(0)}%`}
        />
      </div>

      {/* Current field snapshot + actions */}
      <div className="grid gap-6 xl:grid-cols-[1.5fr_1fr]">
        <Card className="overflow-hidden shadow-sm">
          <CardHeader className="flex flex-row items-center justify-between pb-3">
            <div>
              <CardTitle>{farm.t('recentScan')}</CardTitle>
              <p className="mt-1 text-sm text-muted-foreground">
                {farm.t('recentScanDesc')}
              </p>
            </div>
            {current && (
              <Button
                variant="outline"
                size="sm"
                onClick={() => onNavigate('scan')}
              >
                {farm.t('viewFullScan')}
                <ArrowRight className="h-3.5 w-3.5" />
              </Button>
            )}
          </CardHeader>

          <CardContent>
            {current ? (
              <div className="grid gap-5 md:grid-cols-[180px_1fr]">
                <div className="overflow-hidden rounded-2xl border bg-muted/30">
                  <img
                    src={current.image}
                    alt="Latest field scan"
                    className="h-[180px] w-full object-cover"
                  />
                </div>

                <div className="space-y-4">
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge
                      tone={toneToBadge(
                        riskTone(
                          current.overall_risk.level,
                        ),
                      )}
                    >
                      {current.overall_risk.level}
                    </Badge>
                    <span className="text-sm text-muted-foreground">
                      {cropLabel(
                        current.crop,
                        farm.lang,
                      )}
                    </span>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-3">
                    <DashboardMiniMetric
                      label={farm.t('disease')}
                      value={diseaseLabel}
                      subvalue={
                        current.vision.disease.available
                          ? confidence(
                              current.vision.disease.confidence,
                            )
                          : '—'
                      }
                    />
                    <DashboardMiniMetric
                      label={farm.t('pests')}
                      value={String(pestCount)}
                      subvalue={
                        pestCount
                          ? farm.t('detected')
                          : farm.t('noPestsDetected')
                      }
                      emphasis={pestCount > 0}
                    />
                    <DashboardMiniMetric
                      label={farm.t('irrigationStatus')}
                      value={
                        irrigation?.status ??
                        farm.t('notAvailable')
                      }
                      subvalue={
                        irrigation
                          ? `${farm.t('score')}: ${irrigation.score.toFixed(1)}`
                          : '—'
                      }
                    />
                  </div>

                  <div className="grid gap-3 sm:grid-cols-2">
                    <div>
                      <div className="mb-1 flex justify-between text-xs">
                        <span>
                          {farm.t('kpiSoilMoisture')}
                        </span>
                        <span>
                          {moisture.toFixed(0)}%
                        </span>
                      </div>
                      <Meter
                        value={moisture}
                        indicatorClassName="bg-primary"
                      />
                    </div>

                    <div>
                      <div className="mb-1 flex justify-between text-xs">
                        <span>
                          {farm.t('kpiTemperature')}
                        </span>
                        <span>
                          {temperature.toFixed(1)}°C
                        </span>
                      </div>
                      <Meter
                        value={Math.min(
                          100,
                          temperature * 2,
                        )}
                        indicatorClassName="bg-warning"
                      />
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <div className="rounded-2xl border border-dashed p-10 text-center">
                <ScanLine className="mx-auto h-8 w-8 text-muted-foreground" />
                <p className="mt-3 font-medium">
                  {farm.t('runScan')}
                </p>
                <p className="mt-1 text-sm text-muted-foreground">
                  {farm.t('runScanDesc')}
                </p>
                <Button
                  className="mt-4"
                  onClick={() => onNavigate('scan')}
                >
                  {farm.t('newScan')}
                </Button>
              </div>
            )}
          </CardContent>
        </Card>

        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle>{farm.t('quickActions')}</CardTitle>
            </CardHeader>
            <CardContent className="grid gap-2">
              <QuickAction
                icon={<ScanLine className="h-4 w-4" />}
                label={farm.t('newScan')}
                onClick={() => onNavigate('scan')}
              />
              <QuickAction
                icon={<MessageSquare className="h-4 w-4" />}
                label={farm.t('askAgroGPT')}
                onClick={() => onNavigate('agrogpt')}
              />
              <QuickAction
                icon={<History className="h-4 w-4" />}
                label={farm.t('viewHistory')}
                onClick={() => onNavigate('history')}
              />
              <QuickAction
                icon={<Gauge className="h-4 w-4" />}
                label={farm.t('viewSensors')}
                onClick={() => onNavigate('sensors')}
              />
            </CardContent>
          </Card>

          {risk && irrigation && (
            <Card>
              <CardHeader className="pb-3">
                <CardTitle>{farm.t('overallRisk')}</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="font-mono text-3xl font-bold">
                      {risk.score.toFixed(1)}
                    </p>
                    <p className="text-xs text-muted-foreground">
                      {farm.t('score')}
                    </p>
                  </div>
                  <Badge
                    tone={toneToBadge(
                      riskTone(risk.level),
                    )}
                  >
                    {risk.level}
                  </Badge>
                </div>

                <div className="rounded-xl border bg-muted/20 p-3">
                  <div className="flex items-center gap-2 text-sm font-medium">
                    <Droplets className="h-4 w-4 text-primary" />
                    {irrigation.status}
                  </div>
                  <p className="mt-1 text-xs text-muted-foreground">
                    {irrigation.reason}
                  </p>
                </div>
              </CardContent>
            </Card>
          )}
        </div>
      </div>

      {/* Presentation-friendly workflow */}
      <Card className="border-primary/15 bg-primary/[0.02] shadow-none">
        <CardHeader className="pb-3">
          <div className="flex items-center gap-2">
            <ClipboardCheck className="h-5 w-5 text-primary" />
            <div>
              <CardTitle>{farm.t('workflow')}</CardTitle>
            </div>
          </div>
        </CardHeader>

        <CardContent>
          <div className="grid gap-3 lg:grid-cols-3">
            <WorkflowStep
              number="01"
              icon={<ScanLine className="h-4 w-4" />}
              title={farm.t('workflowScan')}
              description={farm.t('workflowScanDesc')}
              action={farm.t('openScan')}
              onClick={() => onNavigate('scan')}
              complete={Boolean(farm.scan)}
            />
            <WorkflowStep
              number="02"
              icon={<Sparkles className="h-4 w-4" />}
              title={farm.t('workflowReview')}
              description={farm.t('workflowReviewDesc')}
              action={farm.t('viewFullScan')}
              onClick={() => onNavigate('scan')}
              complete={Boolean(farm.scan)}
            />
            <WorkflowStep
              number="03"
              icon={<MessageSquare className="h-4 w-4" />}
              title={farm.t('workflowAsk')}
              description={farm.t('workflowAskDesc')}
              action={farm.t('openAgroGPT')}
              onClick={() => onNavigate('agrogpt')}
              complete={Boolean(farm.advisory)}
            />
          </div>
        </CardContent>
      </Card>

      {/* Trends */}
      <Card>
        <CardHeader className="pb-3">
          <CardTitle>{farm.t('charts')}</CardTitle>
        </CardHeader>
        <CardContent>
          {chartPoints.length > 0 ? (
            <div className="grid gap-5 md:grid-cols-3">
              <MiniTrend
                title={farm.t('moistureTrend')}
                points={chartPoints.map(
                  (x) =>
                    x.scan.sensors
                      .soil_moisture_pct,
                )}
                max={100}
              />
              <MiniTrend
                title={farm.t('tempTrend')}
                points={chartPoints.map(
                  (x) =>
                    x.scan.sensors
                      .air_temperature_c,
                )}
                max={50}
              />
              <MiniTrend
                title={farm.t('riskTrend')}
                points={chartPoints.map(
                  (x) =>
                    x.scan.overall_risk.score,
                )}
                max={maxRisk}
              />
            </div>
          ) : (
            <p className="py-8 text-center text-sm text-muted-foreground">
              {farm.t('noChartData')}
            </p>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function DashboardMiniMetric({
  label,
  value,
  subvalue,
  emphasis,
}: {
  label: string;
  value: string;
  subvalue: string;
  emphasis?: boolean;
}) {
  return (
    <div className="rounded-xl border bg-muted/20 p-3">
      <p className="text-xs text-muted-foreground">
        {label}
      </p>
      <p
        className={cnDashboard(
          'mt-1 truncate text-sm font-semibold',
          emphasis && 'text-destructive',
        )}
      >
        {value}
      </p>
      <p className="mt-0.5 text-xs text-muted-foreground">
        {subvalue}
      </p>
    </div>
  );
}

function QuickAction({
  icon,
  label,
  onClick,
}: {
  icon: ReactNode;
  label: string;
  onClick: () => void;
}) {
  return (
    <Button
      variant="outline"
      className="justify-between"
      onClick={onClick}
    >
      <span className="flex items-center gap-2">
        {icon}
        {label}
      </span>
      <ArrowRight className="h-4 w-4" />
    </Button>
  );
}

function WorkflowStep({
  number,
  icon,
  title,
  description,
  action,
  onClick,
  complete,
}: {
  number: string;
  icon: ReactNode;
  title: string;
  description: string;
  action: string;
  onClick: () => void;
  complete: boolean;
}) {
  return (
    <div className="rounded-2xl border bg-card p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary/10 text-primary">
            {icon}
          </div>
          <div>
            <p className="text-[11px] font-bold tracking-[0.16em] text-muted-foreground">
              {number}
            </p>
            <p className="font-heading text-sm font-semibold">
              {title}
            </p>
          </div>
        </div>
        {complete && (
          <CheckCircle2 className="h-4 w-4 text-success" />
        )}
      </div>

      <p className="mt-3 text-xs leading-5 text-muted-foreground">
        {description}
      </p>

      <button
        type="button"
        onClick={onClick}
        className="mt-3 inline-flex items-center gap-1.5 text-xs font-semibold text-primary hover:underline"
      >
        {action}
        <ArrowRight className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

function MiniTrend({
  title,
  points,
  max,
}: {
  title: string;
  points: number[];
  max: number;
}) {
  return (
    <div className="rounded-xl border p-4">
      <div className="mb-3 flex items-center justify-between">
        <p className="text-sm font-medium">{title}</p>
        <Thermometer className="h-4 w-4 text-muted-foreground" />
      </div>
      <div className="flex h-28 items-end gap-1.5">
        {points.map((v, i) => (
          <div
            key={i}
            className="flex-1 rounded-t-md bg-primary/70 transition-all"
            style={{
              height: `${Math.max(
                8,
                Math.min(
                  100,
                  (v / max) * 100,
                ),
              )}%`,
            }}
          />
        ))}
      </div>
    </div>
  );
}

function cnDashboard(
  ...classes: Array<string | false | null | undefined>
) {
  return classes.filter(Boolean).join(' ');
}
