import type { Language } from '@/lib/types';

export function pct(n: number | undefined | null, digits = 0): string {
  if (n == null || Number.isNaN(n)) return '—';
  return `${n.toFixed(digits)}%`;
}

export function num(n: number | undefined | null, digits = 1): string {
  if (n == null || Number.isNaN(n)) return '—';
  return n.toFixed(digits);
}

export function confidence(n: number | undefined | null): string {
  if (n == null || Number.isNaN(n)) return '—';
  return `${(n * 100).toFixed(1)}%`;
}

export function riskScore(n: number | undefined | null, digits = 1): string {
  if (n == null || Number.isNaN(n)) return '—';
  return n.toFixed(digits);
}

export function timestamp(ts: number, lang: Language): string {
  const d = new Date(ts);
  const locale = lang === 'hi' ? 'hi-IN' : 'en-IN';
  return d.toLocaleString(locale, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function timeShort(ts: number, lang: Language): string {
  const d = new Date(ts);
  const locale = lang === 'hi' ? 'hi-IN' : 'en-IN';
  return d.toLocaleString(locale, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function relativeTime(ts: number, lang: Language): string {
  const diff = Date.now() - ts;
  const mins = Math.floor(diff / 60000);
  const locale = lang === 'hi' ? 'hi-IN' : 'en-IN';
  if (mins < 1) return lang === 'hi' ? 'अभी' : 'just now';
  if (mins < 60) return lang === 'hi' ? `${mins} मिनट पहले` : `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return lang === 'hi' ? `${hrs} घंटे पहले` : `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 7) return lang === 'hi' ? `${days} दिन पहले` : `${days}d ago`;
  return new Date(ts).toLocaleDateString(locale);
}
