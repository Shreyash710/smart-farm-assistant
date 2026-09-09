import { cn } from '@/lib/utils';
import { Slider } from '@/components/ui/slider';
import type { TranslationKey } from '@/lib/i18n';
import type { Language } from '@/lib/types';

export interface SensorControlProps {
  labelKey: TranslationKey;
  unitKey: TranslationKey;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  t: (k: TranslationKey) => string;
  lang: Language;
  icon: React.ReactNode;
  disabled?: boolean;
}

export function SensorControl({
  labelKey,
  unitKey,
  value,
  min,
  max,
  step,
  onChange,
  t,
  icon,
  disabled,
}: SensorControlProps) {
  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 text-sm font-medium text-foreground">
          <span className="text-muted-foreground">{icon}</span>
          {t(labelKey)}
        </div>
        <span className="font-mono text-sm font-semibold text-primary">
          {value.toFixed(step < 1 ? 1 : 0)}
          <span className="ml-0.5 text-xs font-normal text-muted-foreground">{t(unitKey)}</span>
        </span>
      </div>
      <Slider value={value} min={min} max={max} step={step} onChange={onChange} disabled={disabled} />
    </div>
  );
}

export function SensorDisplay({
  labelKey,
  unitKey,
  value,
  t,
  icon,
  className,
}: {
  labelKey: TranslationKey;
  unitKey: TranslationKey;
  value: number | null | undefined;
  t: (k: TranslationKey) => string;
  icon: React.ReactNode;
  className?: string;
}) {
  const hasValue = value != null && !Number.isNaN(value);
  return (
    <div className={cn('flex items-center gap-3 rounded-lg border bg-card p-4', className)}>
      <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary/10 text-primary">
        {icon}
      </div>
      <div className="min-w-0">
        <p className="truncate text-xs font-medium text-muted-foreground">{t(labelKey)}</p>
        <p className="font-mono text-lg font-semibold text-foreground">
          {hasValue ? value!.toFixed(1) : '—'}
          {hasValue && <span className="ml-1 text-xs font-normal text-muted-foreground">{t(unitKey)}</span>}
        </p>
      </div>
    </div>
  );
}
