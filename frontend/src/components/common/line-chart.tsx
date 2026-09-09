import { cn } from '@/lib/utils';
import type { TranslationKey } from '@/lib/i18n';

export interface ChartPoint {
  x: number; // timestamp
  y: number; // value
  label?: string;
}

export interface LineChartProps {
  title: string;
  t: (k: TranslationKey) => string;
  points: ChartPoint[];
  unit?: string;
  color?: string;
  className?: string;
  yMin?: number;
  yMax?: number;
}

export function LineChart({
  title,
  points,
  unit = '',
  color = 'hsl(var(--primary))',
  className,
  yMin,
  yMax,
}: LineChartProps) {
  const W = 100;
  const H = 40;
  const pad = 4;

  if (points.length === 0) {
    return (
      <div className={cn('rounded-lg border bg-card p-4', className)}>
        <p className="font-heading text-sm font-semibold text-foreground">{title}</p>
        <div className="flex h-32 items-center justify-center text-sm text-muted-foreground">
          No data
        </div>
      </div>
    );
  }

  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const yLo = yMin ?? Math.min(...ys);
  const yHi = yMax ?? Math.max(...ys);
  const yRange = yHi - yLo || 1;
  const xRange = xMax - xMin || 1;

  const toX = (x: number) => pad + ((x - xMin) / xRange) * (W - 2 * pad);
  const toY = (y: number) => H - pad - ((y - yLo) / yRange) * (H - 2 * pad);

  const path = points
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${toX(p.x).toFixed(2)} ${toY(p.y).toFixed(2)}`)
    .join(' ');

  const areaPath = `${path} L ${toX(xMax).toFixed(2)} ${H - pad} L ${toX(xMin).toFixed(2)} ${H - pad} Z`;

  return (
    <div className={cn('rounded-lg border bg-card p-4', className)}>
      <div className="flex items-center justify-between">
        <p className="font-heading text-sm font-semibold text-foreground">{title}</p>
        {unit && <span className="text-xs text-muted-foreground">{unit}</span>}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} className="mt-3 w-full" preserveAspectRatio="none" style={{ height: '8rem' }}>
        <defs>
          <linearGradient id={`grad-${title.replace(/\s/g, '')}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity="0.2" />
            <stop offset="100%" stopColor={color} stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={areaPath} fill={`url(#grad-${title.replace(/\s/g, '')})`} />
        <path d={path} fill="none" stroke={color} strokeWidth="0.8" strokeLinejoin="round" strokeLinecap="round" />
        {points.map((p, i) => (
          <circle key={i} cx={toX(p.x).toFixed(2)} cy={toY(p.y).toFixed(2)} r="1" fill={color} />
        ))}
      </svg>
      <div className="mt-2 flex items-center justify-between text-[10px] text-muted-foreground">
        <span>{points.length > 0 ? new Date(points[0].x).toLocaleDateString() : ''}</span>
        <span>{points.length > 0 ? new Date(points[points.length - 1].x).toLocaleDateString() : ''}</span>
      </div>
    </div>
  );
}
