import { cn } from '@/lib/utils';
import type { HTMLAttributes } from 'react';

export function Progress({
  value,
  max = 100,
  className,
  indicatorClassName,
  ...props
}: HTMLAttributes<HTMLDivElement> & {
  value: number;
  max?: number;
  indicatorClassName?: string;
}) {
  const pct = Math.min(100, Math.max(0, (value / max) * 100));
  return (
    <div
      className={cn('h-2 w-full overflow-hidden rounded-full bg-muted', className)}
      {...props}
    >
      <div
        className={cn('h-full rounded-full bg-primary transition-all duration-500', indicatorClassName)}
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}
