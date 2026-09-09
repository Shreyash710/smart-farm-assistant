import { cn } from '@/lib/utils';
import type { HTMLAttributes } from 'react';

export interface EmptyProps extends HTMLAttributes<HTMLDivElement> {
  icon?: React.ReactNode;
  title: string;
  description?: string;
  action?: React.ReactNode;
}

export function Empty({ className, icon, title, description, action, ...props }: EmptyProps) {
  return (
    <div
      className={cn(
        'flex flex-col items-center justify-center rounded-lg border border-dashed border-border p-8 text-center',
        className,
      )}
      {...props}
    >
      {icon && <div className="mb-3 text-muted-foreground/60">{icon}</div>}
      <p className="font-heading text-sm font-semibold text-foreground">{title}</p>
      {description && (
        <p className="mt-1 max-w-sm text-sm text-muted-foreground">{description}</p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
