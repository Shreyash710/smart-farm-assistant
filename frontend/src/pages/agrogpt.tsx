import { FormEvent, useMemo, useState, type ReactNode } from 'react';
import { useFarm } from '@/providers/farm-provider';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Badge } from '@/components/ui/badge';
import { cropLabel, riskTone } from '@/lib/types';
import {
  MessageSquare,
  Send,
  Sparkles,
  Leaf,
  AlertTriangle,
  Bug,
  Droplets,
  ShieldCheck,
  ArrowRight,
  Lightbulb,
} from 'lucide-react';
import { cn } from '@/lib/utils';

function formatKey(key: string): string {
  return key
    .replace(/[_-]+/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/^./, (c) => c.toUpperCase());
}

function renderValue(
  value: unknown,
  depth = 0,
): ReactNode {
  if (value == null) return '—';
  if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
    return String(value);
  }

  if (Array.isArray(value)) {
    return (
      <div className="space-y-2">
        {value.slice(0, 8).map((item, index) => (
          <div
            key={index}
            className="rounded-lg border bg-background/70 p-2.5 text-sm"
          >
            {renderValue(item, depth + 1)}
          </div>
        ))}
      </div>
    );
  }

  if (typeof value === 'object') {
    const entries = Object.entries(value as Record<string, unknown>);

    return (
      <div className={cn('space-y-2', depth > 0 && 'mt-2')}>
        {entries.slice(0, 12).map(([key, nested]) => (
          <div
            key={key}
            className="rounded-lg border bg-background/70 p-3"
          >
            <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {formatKey(key)}
            </p>
            <div className="mt-1.5 text-sm leading-5 text-foreground">
              {renderValue(nested, depth + 1)}
            </div>
          </div>
        ))}
      </div>
    );
  }

  return String(value);
}

export function AgroGPTPage() {
  const farm = useFarm();
  const [question, setQuestion] = useState('');

  const submit = async (e: FormEvent) => {
    e.preventDefault();
    const q = question.trim();
    if (!q) return;

    setQuestion('');
    await farm.askQuestion(q);
  };

  const scan = farm.scan;
  const disease = scan?.vision.disease.available
    ? scan.vision.disease.class
    : farm.t('notAvailable');
  const nutrient = scan?.vision.nutrient.available
    ? scan.vision.nutrient.class
    : farm.t('notAvailable');
  const pestCount = scan?.vision.pest_count ?? 0;
  const risk = scan?.overall_risk;
  const irrigation = scan?.irrigation_advisory;

  const contextItems = useMemo(
    () => [
      {
        key: 'disease',
        label: farm.t('scanContextDisease'),
        value: disease,
        icon: Leaf,
      },
      {
        key: 'nutrient',
        label: farm.t('scanContextNutrient'),
        value: nutrient,
        icon: Sparkles,
      },
      {
        key: 'pests',
        label: farm.t('scanContextPests'),
        value: String(pestCount),
        icon: Bug,
      },
      {
        key: 'risk',
        label: farm.t('scanContextRisk'),
        value: risk?.level ?? farm.t('notAvailable'),
        icon: ShieldCheck,
      },
      {
        key: 'irrigation',
        label: farm.t('scanContextIrrigation'),
        value: irrigation?.status ?? farm.t('notAvailable'),
        icon: Droplets,
      },
    ],
    [farm, disease, nutrient, pestCount, risk, irrigation],
  );

  const suggestedQuestions = [
    farm.t('questionPest'),
    farm.t('questionIrrigation'),
    farm.t('questionRisk'),
  ];

  return (
    <div className="space-y-6">
      {/* Hero */}
      <Card className="overflow-hidden border-primary/15 bg-primary/[0.025] shadow-none">
        <CardContent className="p-5 md:p-6">
          <div className="flex flex-col gap-5 lg:flex-row lg:items-center lg:justify-between">
            <div className="flex items-start gap-4">
              <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-primary text-primary-foreground shadow-sm">
                <Sparkles className="h-6 w-6" />
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="font-heading text-lg font-bold">
                    {farm.t('agroGPT')}
                  </h2>
                  {scan && (
                    <Badge tone="success">
                      {farm.t('responseBasedOnScan')}
                    </Badge>
                  )}
                </div>
                <p className="mt-1 text-sm text-muted-foreground">
                  {farm.t('agroGPTDesc')}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 rounded-xl border bg-card px-3 py-2 text-sm">
              <Leaf className="h-4 w-4 text-primary" />
              <span className="text-muted-foreground">{farm.t('crop')}</span>
              <span className="font-semibold">
                {cropLabel(farm.selectedCrop, farm.lang)}
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="grid gap-6 xl:grid-cols-[1.35fr_.65fr]">
        {/* Conversation */}
        <Card className="shadow-sm">
          <CardHeader className="pb-3">
            <div className="flex items-center justify-between gap-3">
              <div>
                <CardTitle className="flex items-center gap-2">
                  <MessageSquare className="h-5 w-5 text-primary" />
                  {farm.t('askFarmerQuestion')}
                </CardTitle>
                <p className="mt-1 text-sm text-muted-foreground">
                  {farm.t('agroGPTDesc')}
                </p>
              </div>
              {farm.advisory && (
                <Badge tone="primary">
                  {farm.advisory.language === 'hi' ? 'हिंदी' : 'English'}
                </Badge>
              )}
            </div>
          </CardHeader>

          <CardContent className="space-y-5">
            <div className="min-h-[300px] rounded-2xl border bg-muted/10 p-4 md:p-5">
              {farm.advisory ? (
                <div className="space-y-4">
                  {/* User question */}
                  <div className="flex justify-end">
                    <div className="max-w-[86%] rounded-2xl rounded-br-md bg-primary px-4 py-3 text-sm text-primary-foreground shadow-sm">
                      <p className="text-[11px] font-medium uppercase tracking-wide opacity-75">
                        {farm.t('ask')}
                      </p>
                      <p className="mt-1 leading-5">
                        {farm.advisory.question}
                      </p>
                    </div>
                  </div>

                  {/* AI reply */}
                  <div className="max-w-[92%] rounded-2xl rounded-bl-md border bg-card p-4 shadow-sm">
                    <div className="flex items-center gap-2 text-sm font-semibold">
                      <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-primary/10 text-primary">
                        <Sparkles className="h-3.5 w-3.5" />
                      </div>
                      {farm.t('agroGPTReply')}
                    </div>
                    <p className="mt-3 whitespace-pre-wrap text-sm leading-6 text-foreground">
                      {farm.advisory.reply}
                    </p>
                    {farm.advisory.grounded && (
                      <div className="mt-4 space-y-2 border-t pt-3 text-xs">
                        <p className="font-semibold">Based on</p>
                        {farm.advisory.grounded.evidence?.map((item) => (
                          <p key={`${item.source_type}-${item.source_id}`}>
                            {item.label}: {item.detail}
                          </p>
                        ))}
                        {farm.advisory.grounded.warnings?.map((warning) => (
                          <p key={warning} className="text-amber-700">{warning}</p>
                        ))}
                        {farm.advisory.grounded.limitations?.map((limitation) => (
                          <p key={limitation} className="text-muted-foreground">{limitation}</p>
                        ))}
                        {farm.advisory.grounded.recommendations?.map((recommendation) => (
                          <p key={recommendation}>Recommendation: {recommendation}</p>
                        ))}
                        <p className="font-medium">
                          Confidence: {farm.advisory.grounded.confidence}
                        </p>
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="flex h-[260px] flex-col items-center justify-center text-center">
                  <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-primary/10 text-primary">
                    <MessageSquare className="h-6 w-6" />
                  </div>
                  <p className="mt-4 font-heading font-semibold">
                    {farm.t('noAgroGPTYet')}
                  </p>
                  <p className="mt-1 max-w-md text-sm text-muted-foreground">
                    {farm.t('noAgroGPTYetDesc')}
                  </p>
                </div>
              )}
            </div>

            {/* Suggested questions */}
            <div>
              <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                {farm.t('questionSuggestions')}
              </p>
              <div className="flex flex-wrap gap-2">
                {suggestedQuestions.map((item) => (
                  <button
                    key={item}
                    type="button"
                    onClick={() => setQuestion(item)}
                    className="rounded-full border bg-card px-3 py-2 text-xs font-medium text-muted-foreground transition-colors hover:border-primary/30 hover:bg-primary/5 hover:text-foreground"
                  >
                    {item}
                  </button>
                ))}
              </div>
            </div>

            <form onSubmit={submit} className="flex gap-2">
              <textarea
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder={farm.t('askPlaceholder')}
                className="min-h-20 flex-1 resize-none rounded-xl border bg-background px-3 py-2.5 text-sm outline-none ring-offset-background focus:ring-2 focus:ring-ring"
              />
              <Button
                type="submit"
                disabled={farm.advisoryLoading || !question.trim()}
                className="self-end"
              >
                {farm.advisoryLoading ? (
                  farm.t('sending')
                ) : (
                  <>
                    <Send className="h-4 w-4" />
                    {farm.t('send')}
                  </>
                )}
              </Button>
            </form>

            {farm.advisoryError && (
              <div className="flex items-start gap-2 rounded-xl border border-destructive/20 bg-destructive/5 p-3 text-sm text-destructive">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
                {farm.advisoryError}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Context / structured output */}
        <div className="space-y-4">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle>{farm.t('latestScanContext')}</CardTitle>
            </CardHeader>
            <CardContent>
              {scan ? (
                <div className="grid gap-2">
                  {contextItems.map((item) => {
                    const Icon = item.icon;
                    const isRisk = item.key === 'risk' && risk;
                    return (
                      <div
                        key={item.key}
                        className="flex items-center justify-between gap-3 rounded-xl border bg-muted/15 p-3"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <Icon className="h-4 w-4 shrink-0 text-primary" />
                          <span className="text-xs text-muted-foreground">
                            {item.label}
                          </span>
                        </div>
                        {isRisk ? (
                          <Badge
                            tone={
                              riskTone(risk.level) === 'destructive'
                                ? 'destructive'
                                : riskTone(risk.level) === 'warning'
                                  ? 'warning'
                                  : riskTone(risk.level) === 'success'
                                    ? 'success'
                                    : 'default'
                            }
                          >
                            {item.value}
                          </Badge>
                        ) : (
                          <span className="max-w-[58%] truncate text-right text-xs font-semibold text-foreground">
                            {item.value}
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              ) : (
                <div className="rounded-xl border border-dashed bg-muted/20 p-4 text-sm text-muted-foreground">
                  {farm.t('noScanForContext')}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-3">
              <CardTitle className="flex items-center gap-2">
                <Lightbulb className="h-4 w-4 text-primary" />
                {farm.t('structuredRecommendation')}
              </CardTitle>
            </CardHeader>
            <CardContent>
              {farm.advisory?.recommendation ? (
                <div className="space-y-3">
                  {Object.entries(farm.advisory.recommendation)
                    .slice(0, 12)
                    .map(([key, value]) => (
                      <div
                        key={key}
                        className="rounded-xl border bg-muted/15 p-3"
                      >
                        <p className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
                          {formatKey(key)}
                        </p>
                        <div className="mt-1.5">
                          {renderValue(value)}
                        </div>
                      </div>
                    ))}
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">
                  {farm.t('noData')}
                </p>
              )}
            </CardContent>
          </Card>

          {scan && (
            <Card className="border-primary/15 bg-primary/[0.025] shadow-none">
              <CardContent className="flex items-center justify-between gap-3 p-4">
                <div>
                  <p className="text-sm font-semibold">
                    {farm.t('includeScanContext')}
                  </p>
                  <p className="mt-0.5 text-xs text-muted-foreground">
                    {cropLabel(scan.crop, farm.lang)} · {pestCount}{' '}
                    {farm.t('detections')}
                  </p>
                </div>
                <ArrowRight className="h-4 w-4 text-primary" />
              </CardContent>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
}
