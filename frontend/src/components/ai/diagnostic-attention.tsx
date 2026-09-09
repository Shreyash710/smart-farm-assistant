import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Progress } from '@/components/ui/progress';
import { Stethoscope, Leaf, Sprout, Bug } from 'lucide-react';
import type { DiagnosticAttention } from '@/lib/types';
import type { TranslationKey } from '@/lib/i18n';

type T = (k: TranslationKey) => string;

function AttentionBar({
  icon: Icon,
  label,
  value,
  color,
}: {
  icon: typeof Leaf;
  label: string;
  value: number;
  color: string;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-sm">
        <span className="flex items-center gap-2 text-foreground">
          <Icon className="h-4 w-4 text-muted-foreground" />
          {label}
        </span>
        <span className="font-mono font-semibold text-foreground">{value.toFixed(0)}</span>
      </div>
      <Progress value={value} indicatorClassName={color} />
    </div>
  );
}

export function DiagnosticAttentionPanel({
  attention,
  t,
}: {
  attention: DiagnosticAttention;
  t: T;
}) {
  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center gap-2">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary/10 text-primary">
            <Stethoscope className="h-4 w-4" />
          </div>
          <CardTitle>{t('diagnosticAttention')}</CardTitle>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <AttentionBar icon={Leaf} label={t('diseaseAttention')} value={attention.disease} color="bg-primary" />
        <AttentionBar icon={Sprout} label={t('nutrientAttention')} value={attention.nutrient} color="bg-accent" />
        <AttentionBar icon={Bug} label={t('pestAttention')} value={attention.pest} color="bg-destructive" />
        <div className="space-y-1.5 pt-2">
          <div className="flex items-center justify-between text-sm">
            <span className="font-semibold text-foreground">{t('combinedAttention')}</span>
            <span className="font-mono text-lg font-bold text-foreground">{attention.combined.toFixed(0)}</span>
          </div>
          <Progress value={attention.combined} indicatorClassName="bg-foreground" />
        </div>
      </CardContent>
    </Card>
  );
}
