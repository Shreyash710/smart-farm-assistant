import { cn } from "@/lib/utils"

export function Meter({
  value,
  indicatorClassName,
  className,
  label,
}: {
  value: number
  indicatorClassName?: string
  className?: string
  label?: string
}) {
  const pct = Math.max(0, Math.min(100, value))
  return (
    <div
      role="meter"
      aria-valuenow={Math.round(pct)}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-label={label}
      className={cn("h-2 w-full overflow-hidden rounded-full bg-muted", className)}
    >
      <div
        className={cn("h-full rounded-full bg-primary transition-all duration-500", indicatorClassName)}
        style={{ width: `${pct}%` }}
      />
    </div>
  )
}
