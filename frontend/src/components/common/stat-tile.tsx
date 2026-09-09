import { cn } from '@/lib/utils';
import type { ReactNode } from 'react';

export interface StatTileProps {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  icon?: ReactNode;
  tone?: 'default' | 'success' | 'warning' | 'destructive' | 'primary';
  className?: string;
}

const toneStyles: Record<NonNullable<StatTileProps['tone']>, string> = {
  default: 'bg-card',
  success: 'bg-success/5',
  warning: 'bg-warning/5',
  destructive: 'bg-destructive/5',
  primary: 'bg-primary/5',
};

const iconTone: Record<NonNullable<StatTileProps['tone']>, string> = {
  default: 'bg-muted text-muted-foreground',
  success: 'bg-success/10 text-success',
  warning: 'bg-warning/10 text-warning',
  destructive: 'bg-destructive/10 text-destructive',
  primary: 'bg-primary/10 text-primary',
};

export function StatTile({ label, value, sub, icon, tone = 'default', className }: StatTileProps) {
  return (
    <div className={cn('rounded-lg border p-4', toneStyles[tone], className)}>
      <div className="flex items-start justify-between gap-2">
        <p className="text-xs font-medium text-muted-foreground">{label}</p>
        {icon && (
          <div className={cn('flex h-8 w-8 items-center justify-center rounded-lg', iconTone[tone])}>
            {icon}
          </div>
        )}
      </div>
      <p className="mt-2 font-heading text-xl font-bold text-foreground">{value}</p>
      {sub && <p className="mt-0.5 text-xs text-muted-foreground">{sub}</p>}
    </div>
  );
}
