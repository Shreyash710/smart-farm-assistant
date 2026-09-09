import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { Progress } from '@/components/ui/progress';
import { CloudRain, Flame, Droplets, Biohazard, Gauge } from 'lucide-react';
import type { EnvironmentalRisk, OverallRisk } from '@/lib/types';
import type { TranslationKey } from '@/lib/i18n';
import { riskTone } from '@/lib/types';
import { cn } from '@/lib/utils';

type T = (k: TranslationKey) => string;

function RiskBar({
  icon: Icon,
  label,
  value,
  max = 100,
}: {
  icon: typeof Droplets;
  label: string;
  value: number;
  max?: number;
}) {
  const pctVal = Math.min(100, (value / max) * 100);
  const tone =
    pctVal >= 66 ? 'bg-destructive' : pctVal >= 33 ? 'bg-warning' : 'bg-success';
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-sm">
        <span className="flex items-center gap-2 text-foreground">
          <Icon className="h-4 w-4 text-muted-foreground" />
          {label}
        </span>
        <span className="font-mono font-semibold text-foreground">{value.toFixed(0)}</span>
      </div>
      <Progress value={pctVal} indicatorClassName={tone} />
    </div>
  );
}

export function EnvironmentalRiskPanel({
  risk,
  t,
}: {
  risk: EnvironmentalRisk;
  t: T;
}) {
  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-warning/10 text-warning">
            <Biohazard className="h-4 w-4" />
          </div>
          <CardTitle>{t('environmentalRisk')}</CardTitle>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <RiskBar icon={Droplets} label={t('waterStress')} value={risk.water_stress} />
        <RiskBar icon={Flame} label={t('heatStress')} value={risk.heat_stress} />
        <RiskBar icon={CloudRain} label={t('waterlogging')} value={risk.waterlogging} />
        <RiskBar icon={Gauge} label={t('overallEnvironmentalRisk')} value={risk.overall_risk} />
        <div className="flex items-center justify-between rounded-lg border border-border bg-muted/30 px-3 py-2">
          <span className="text-sm font-medium text-muted-foreground">{t('fungalEnvironment')}</span>
          <Badge tone={risk.fungal_environment?.toLowerCase() === 'normal' ? 'success' : 'warning'}>
            {risk.fungal_environment}
          </Badge>
        </div>
      </CardContent>
    </Card>
  );
}

export function OverallRiskPanel({
  risk,
  t,
}: {
  risk: OverallRisk;
  t: T;
}) {
  const tone = riskTone(risk.level);
  return (
    <Card className={cn(
      'border-2',
      tone === 'success' && 'border-success/30',
      tone === 'warning' && 'border-warning/30',
      tone === 'destructive' && 'border-destructive/30',
    )}>
      <CardHeader className="pb-3">
        <CardTitle>{t('overallRisk')}</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex items-center justify-between">
          <div>
            <p className="font-mono text-3xl font-bold text-foreground">{risk.score.toFixed(1)}</p>
            <p className="text-xs text-muted-foreground">{t('score')}</p>
          </div>
          <Badge tone={tone} className="px-3 py-1 text-sm">
            {risk.level}
          </Badge>
        </div>
      </CardContent>
    </Card>
  );
}
