import { cn } from '@/lib/utils';
import {
  Wifi,
  WifiOff,
  RefreshCw,
} from 'lucide-react';

import type { TranslationKey } from '@/lib/i18n';
import type { HealthStatus } from '@/lib/api';

export function Header({
  title,
  description,
  t,
  health,
  healthLoading,
  onRefreshHealth,
}: {
  title: string;
  description?: string;
  t: (k: TranslationKey) => string;
  health: HealthStatus | null;
  healthLoading: boolean;
  onRefreshHealth: () => void;
}) {
  const connected =
    health?.ok === true;

  return (
    <header className="flex items-center justify-between border-b border-border bg-card/80 px-6 py-4 backdrop-blur">
      <div>
        <h1 className="font-heading text-xl font-bold text-foreground">
          {title}
        </h1>

        {description && (
          <p className="text-sm text-muted-foreground">
            {description}
          </p>
        )}
      </div>

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onRefreshHealth}
          disabled={healthLoading}
          title={
            connected
              ? `${health?.service ?? 'Backend'} ${
                  health?.version
                    ? `v${health.version}`
                    : ''
                }`
              : health?.detail ??
                'Backend unavailable'
          }
          className={cn(
            'flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors',
            connected
              ? 'border-success/20 bg-success/5 text-success'
              : 'border-destructive/20 bg-destructive/5 text-destructive',
            healthLoading &&
              'cursor-wait opacity-80',
          )}
        >
          {healthLoading ? (
            <RefreshCw className="h-3.5 w-3.5 animate-spin" />
          ) : connected ? (
            <Wifi className="h-3.5 w-3.5" />
          ) : (
            <WifiOff className="h-3.5 w-3.5" />
          )}

          <span>
            {connected
              ? 'Backend online'
              : t(
                  'backendDisconnected',
                )}
          </span>
        </button>
      </div>
    </header>
  );
}