import { useMemo, useState } from 'react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import {
  Bug,
  Leaf,
  ShieldAlert,
  Sprout,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Database,
} from 'lucide-react';
import type {
  DiseaseVision,
  NutrientVision,
  PestDetection,
  VisionResult,
} from '@/lib/types';
import { confidence as fmtConf } from '@/lib/format';
import type { TranslationKey } from '@/lib/i18n';
import { cn } from '@/lib/utils';
import type { LucideIcon } from 'lucide-react';

type T = (k: TranslationKey) => string;

function statusTone(
  status: string,
): 'success' | 'warning' | 'destructive' | 'muted' {
  const s = status?.toUpperCase();
  if (s === 'CONFIDENT') return 'success';
  if (s === 'UNCERTAIN' || s === 'LOW_CONFIDENCE') return 'warning';
  if (s === 'UNAVAILABLE' || s === 'ERROR') return 'destructive';
  return 'muted';
}

function VisionCard({
  icon: Icon,
  title,
  data,
  t,
  tone,
}: {
  icon: LucideIcon;
  title: string;
  data: DiseaseVision | NutrientVision;
  t: T;
  tone: 'primary' | 'accent';
}) {
  if (!data) return null;

  const available = data.available;
  const isHealthy =
    available && data.class?.toLowerCase() === 'healthy';

  const iconBg =
    tone === 'primary'
      ? 'bg-primary/10 text-primary'
      : 'bg-accent/10 text-accent';

  return (
    <Card className="h-full shadow-none transition-shadow hover:shadow-sm">
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2">
            <div
              className={cn(
                'flex h-9 w-9 shrink-0 items-center justify-center rounded-xl',
                iconBg,
              )}
            >
              <Icon className="h-4 w-4" />
            </div>
            <CardTitle className="truncate">{title}</CardTitle>
          </div>

          {available ? (
            <Badge tone={statusTone(data.status)}>{data.status}</Badge>
          ) : (
            <Badge tone="destructive">{t('notAvailable')}</Badge>
          )}
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {available ? (
          <>
            <div className="flex items-start gap-2">
              {isHealthy ? (
                <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-success" />
              ) : (
                <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-warning" />
              )}
              <div className="min-w-0">
                <p className="font-heading text-base font-semibold text-foreground">
                  {data.class}
                </p>
                <p className="mt-0.5 text-xs text-muted-foreground">
                  {fmtConf(data.confidence)} {t('confidence').toLowerCase()}
                </p>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-xs">
                <span className="text-muted-foreground">
                  {t('confidence')}
                </span>
                <span className="font-mono font-semibold text-foreground">
                  {fmtConf(data.confidence)}
                </span>
              </div>
              <Progress
                value={data.confidence * 100}
                indicatorClassName={
                  isHealthy ? 'bg-success' : 'bg-warning'
                }
              />
            </div>

            {data.top_predictions && data.top_predictions.length > 0 && (
              <details className="group rounded-xl border bg-muted/20 p-3">
                <summary className="cursor-pointer list-none text-xs font-medium text-muted-foreground [&::-webkit-details-marker]:hidden">
                  <span className="flex items-center justify-between gap-2">
                    <span>{t('topPredictions')}</span>
                    <ChevronDown className="h-3.5 w-3.5 transition-transform group-open:rotate-180" />
                  </span>
                </summary>
                <div className="mt-3 space-y-1.5">
                  {data.top_predictions.slice(0, 5).map((p, i) => (
                    <div
                      key={`${p.class}-${i}`}
                      className="flex items-center justify-between gap-3 text-xs"
                    >
                      <span className="truncate text-foreground">
                        {p.class}
                      </span>
                      <span className="shrink-0 font-mono text-muted-foreground">
                        {fmtConf(p.confidence)}
                      </span>
                    </div>
                  ))}
                </div>
              </details>
            )}
          </>
        ) : (
          <div className="rounded-xl border border-dashed bg-muted/20 p-4 text-sm text-muted-foreground">
            {t('notAvailable')}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

function compactSource(source: string): string {
  if (!source) return '—';
  const s = source.toLowerCase();
  if (s.includes('ip102')) return 'IP102';
  if (s.includes('yolo')) return 'YOLO';
  if (s.includes('mobilenet')) return 'MobileNet';
  return source;
}

export function AIFindings({
  vision,
  t,
}: {
  vision: VisionResult;
  t: T;
}) {
  return (
    <div className="grid gap-4 lg:grid-cols-3">
      <VisionCard
        icon={Leaf}
        title={t('disease')}
        data={vision.disease}
        t={t}
        tone="primary"
      />

      <VisionCard
        icon={Sprout}
        title={t('nutrient')}
        data={vision.nutrient}
        t={t}
        tone="accent"
      />

      <PestCard
        pests={vision.pests}
        pestCount={vision.pest_count}
        t={t}
      />
    </div>
  );
}

function PestCard({
  pests,
  pestCount,
  t,
}: {
  pests: PestDetection[];
  pestCount: number;
  t: T;
}) {
  const [expanded, setExpanded] = useState(false);
  const hasPests = pestCount > 0 && pests.length > 0;

  const grouped = useMemo(() => {
    const map = new Map<
      string,
      { count: number; highest: number; source: string }
    >();

    for (const pest of pests) {
      const existing = map.get(pest.class);
      if (!existing) {
        map.set(pest.class, {
          count: 1,
          highest: pest.confidence,
          source: pest.source,
        });
      } else {
        existing.count += 1;
        existing.highest = Math.max(
          existing.highest,
          pest.confidence,
        );
      }
    }

    return [...map.entries()].sort(
      (a, b) => b[1].highest - a[1].highest,
    );
  }, [pests]);

  const highestConfidence = pests.length
    ? Math.max(...pests.map((p) => p.confidence))
    : 0;

  const detectionSources = [
    ...new Set(
      pests
        .map((p) => compactSource(p.source))
        .filter(Boolean),
    ),
  ];

  return (
    <Card className="h-full border-destructive/10 shadow-none">
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex min-w-0 items-center gap-2">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-destructive/10 text-destructive">
              <Bug className="h-4 w-4" />
            </div>
            <CardTitle>{t('pests')}</CardTitle>
          </div>

          <Badge tone={hasPests ? 'destructive' : 'success'}>
            {pestCount} {t('detections')}
          </Badge>
        </div>
      </CardHeader>

      <CardContent className="space-y-4">
        {hasPests ? (
          <>
            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-xl bg-destructive/5 p-3">
                <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                  {t('pestCount')}
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-foreground">
                  {pestCount}
                </p>
              </div>

              <div className="rounded-xl bg-muted/30 p-3">
                <p className="text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
                  {t('highestConfidence')}
                </p>
                <p className="mt-1 font-mono text-2xl font-bold text-foreground">
                  {fmtConf(highestConfidence)}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
              <span className="inline-flex items-center gap-1.5 rounded-full border bg-muted/20 px-2.5 py-1">
                <Bug className="h-3.5 w-3.5" />
                {grouped.length} {t('detectionTypes')}
              </span>
              {detectionSources.map((source) => (
                <span
                  key={source}
                  className="inline-flex items-center gap-1.5 rounded-full border bg-muted/20 px-2.5 py-1"
                >
                  <Database className="h-3.5 w-3.5" />
                  {source}
                </span>
              ))}
            </div>

            <div className="space-y-2">
              {grouped.map(([name, summary]) => (
                <div
                  key={name}
                  className="rounded-xl border bg-background p-3"
                >
                  <div className="flex items-start justify-between gap-3">
                    <div className="min-w-0">
                      <p className="truncate font-mono text-sm font-semibold text-foreground">
                        {name}
                      </p>
                      <p className="mt-0.5 text-xs text-muted-foreground">
                        {summary.count} {t('detections')} · {t('highestConfidence')}{' '}
                        {fmtConf(summary.highest)}
                      </p>
                    </div>
                    <Badge tone="destructive">
                      {fmtConf(summary.highest)}
                    </Badge>
                  </div>
                </div>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setExpanded((v) => !v)}
              className="flex w-full items-center justify-between rounded-xl border bg-muted/20 px-3 py-2.5 text-xs font-medium text-muted-foreground transition-colors hover:bg-muted/40 hover:text-foreground"
            >
              <span>
                {expanded
                  ? t('hideDetectionDetails')
                  : t('showDetectionDetails')}
              </span>
              {expanded ? (
                <ChevronUp className="h-4 w-4" />
              ) : (
                <ChevronDown className="h-4 w-4" />
              )}
            </button>

            {expanded && (
              <div className="space-y-2 rounded-xl border border-dashed p-3">
                {pests.slice(0, 12).map((pest, index) => (
                  <div
                    key={`${pest.class}-${index}`}
                    className="flex items-center justify-between gap-3 text-xs"
                  >
                    <div className="min-w-0">
                      <span className="font-medium text-foreground">
                        #{index + 1} · {pest.class}
                      </span>
                      <span className="ml-2 text-muted-foreground">
                        {compactSource(pest.source)}
                      </span>
                    </div>
                    <span className="shrink-0 font-mono font-semibold text-foreground">
                      {fmtConf(pest.confidence)}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </>
        ) : (
          <div className="flex items-center gap-2 rounded-xl border border-dashed bg-success/5 p-4">
            <CheckCircle2 className="h-5 w-5 shrink-0 text-success" />
            <p className="text-sm font-medium text-success">
              {t('noPestsDetected')}
            </p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
