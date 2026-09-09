import { cn } from '@/lib/utils'
export type Tone = 'success' | 'warning' | 'danger' | 'info' | 'neutral'

const toneStyles: Record<Tone, string> = {
  success: 'bg-success/12 text-success border-success/25',
  warning: 'bg-warning/15 text-warning-foreground border-warning/35',
  danger: 'bg-destructive/12 text-destructive border-destructive/25',
  info: 'bg-primary/10 text-primary border-primary/20',
  neutral: 'bg-muted text-muted-foreground border-border',
}

export function ToneBadge({
  tone,
  children,
  className,
}: {
  tone: Tone
  children: React.ReactNode
  className?: string
}) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium',
        toneStyles[tone],
        className,
      )}
    >
      {children}
    </span>
  )
}

const dotStyles: Record<Tone, string> = {
  success: 'bg-success',
  warning: 'bg-warning',
  danger: 'bg-destructive',
  info: 'bg-primary',
  neutral: 'bg-muted-foreground',
}

export function ToneDot({ tone, className }: { tone: Tone; className?: string }) {
  return <span className={cn('inline-block size-2 rounded-full', dotStyles[tone], className)} />
}

export { toneStyles }
