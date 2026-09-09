import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { Droplets, CheckCircle2, XCircle, AlertTriangle } from 'lucide-react';
import type { IrrigationAdvisory } from '@/lib/types';
import { irrigationTone } from '@/lib/types';
import type { TranslationKey } from '@/lib/i18n';

type T = (k: TranslationKey) => string;

export function IrrigationPanel({
  advisory,
  soilMoisture,
  t,
}: {
  advisory: IrrigationAdvisory;
  soilMoisture: number;
  t: T;
}) {
  const tone = irrigationTone(advisory.status);
  const scoreColor =
    advisory.score >= 60 ? 'bg-success' : advisory.score >= 30 ? 'bg-warning' : 'bg-destructive';

  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary/10 text-primary">
              <Droplets className="h-4 w-4" />
            </div>
            <CardTitle>{t('irrigationAdvisory')}</CardTitle>
          </div>
          <Badge tone={tone}>{advisory.status}</Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        {/* Score */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-sm">
            <span className="text-muted-foreground">{t('score')}</span>
            <span className="font-mono font-semibold text-foreground">{advisory.score.toFixed(1)}</span>
          </div>
          <Progress value={advisory.score} indicatorClassName={scoreColor} />
        </div>

        {/* Soil moisture */}
        <div className="flex items-center justify-between rounded-lg border border-border bg-muted/30 px-3 py-2">
          <span className="text-sm font-medium text-muted-foreground">{t('soilMoisture')}</span>
          <span className="font-mono font-semibold text-foreground">{soilMoisture.toFixed(0)}%</span>
        </div>

        {/* Irrigate / Avoid */}
        <div className="grid grid-cols-2 gap-3">
          <div className={`flex items-center gap-2 rounded-lg border p-3 ${advisory.irrigate ? 'border-success/30 bg-success/5' : 'border-border bg-muted/30'}`}>
            {advisory.irrigate ? (
              <CheckCircle2 className="h-5 w-5 text-success" />
            ) : (
              <XCircle className="h-5 w-5 text-muted-foreground" />
            )}
            <span className={`text-sm font-medium ${advisory.irrigate ? 'text-success' : 'text-muted-foreground'}`}>
              {t('irrigate')}
            </span>
          </div>
          <div className={`flex items-center gap-2 rounded-lg border p-3 ${advisory.avoid_irrigation ? 'border-destructive/30 bg-destructive/5' : 'border-border bg-muted/30'}`}>
            {advisory.avoid_irrigation ? (
              <AlertTriangle className="h-5 w-5 text-destructive" />
            ) : (
              <XCircle className="h-5 w-5 text-muted-foreground" />
            )}
            <span className={`text-sm font-medium ${advisory.avoid_irrigation ? 'text-destructive' : 'text-muted-foreground'}`}>
              {t('avoidIrrigation')}
            </span>
          </div>
        </div>

        {/* Reason */}
        {advisory.reason && (
          <div className="rounded-lg border border-border bg-muted/20 p-3">
            <p className="text-xs font-medium text-muted-foreground">{t('reason')}</p>
            <p className="mt-1 text-sm text-foreground">{advisory.reason}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
