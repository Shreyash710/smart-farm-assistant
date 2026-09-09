import { cn } from '@/lib/utils';
import { Leaf, LayoutDashboard, ScanLine, MessageSquare, History, Gauge, type LucideIcon } from 'lucide-react';
import type { TranslationKey } from '@/lib/i18n';

export type ViewKey = 'dashboard' | 'scan' | 'agrogpt' | 'history' | 'sensors';

interface NavItem {
  key: ViewKey;
  labelKey: TranslationKey;
  icon: LucideIcon;
}

const NAV_ITEMS: NavItem[] = [
  { key: 'dashboard', labelKey: 'navDashboard', icon: LayoutDashboard },
  { key: 'scan', labelKey: 'navFieldScan', icon: ScanLine },
  { key: 'agrogpt', labelKey: 'navAgroGPT', icon: MessageSquare },
  { key: 'history', labelKey: 'navFieldHistory', icon: History },
  { key: 'sensors', labelKey: 'navSensors', icon: Gauge },
];

export function Sidebar({
  current,
  onNavigate,
  t,
  lang,
  onToggleLang,
}: {
  current: ViewKey;
  onNavigate: (v: ViewKey) => void;
  t: (k: TranslationKey) => string;
  lang: 'en' | 'hi';
  onToggleLang: () => void;
}) {
  return (
    <aside className="flex h-full w-64 shrink-0 flex-col border-r border-border bg-card">
      {/* Logo */}
      <div className="flex items-center gap-3 px-5 py-5">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-primary text-primary-foreground shadow-sm">
          <Leaf className="h-5 w-5" />
        </div>
        <div>
          <p className="font-heading text-sm font-bold leading-tight text-foreground">{t('appName')}</p>
          <p className="text-xs text-muted-foreground">{t('appTagline')}</p>
        </div>
      </div>

      {/* Nav */}
      <nav className="flex-1 space-y-1 px-3 py-2">
        {NAV_ITEMS.map((item) => {
          const active = current === item.key;
          const Icon = item.icon;
          return (
            <button
              key={item.key}
              onClick={() => onNavigate(item.key)}
              className={cn(
                'flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors',
                active
                  ? 'bg-primary text-primary-foreground shadow-sm'
                  : 'text-muted-foreground hover:bg-muted/60 hover:text-foreground',
              )}
            >
              <Icon className="h-4 w-4 shrink-0" />
              {t(item.labelKey)}
            </button>
          );
        })}
      </nav>

      {/* Language toggle */}
      <div className="border-t border-border p-3">
        <button
          onClick={onToggleLang}
          className="flex w-full items-center justify-between rounded-lg border border-border bg-muted/30 px-3 py-2.5 text-sm font-medium text-foreground transition-colors hover:bg-muted/60"
        >
          <span className="text-muted-foreground">{t('language')}</span>
          <span className="flex items-center gap-1">
            <span className={cn('rounded px-1.5 py-0.5 text-xs', lang === 'en' ? 'bg-primary text-primary-foreground' : 'text-muted-foreground')}>EN</span>
            <span className="text-muted-foreground">/</span>
            <span className={cn('rounded px-1.5 py-0.5 text-xs', lang === 'hi' ? 'bg-primary text-primary-foreground' : 'text-muted-foreground')}>हि</span>
          </span>
        </button>
      </div>
    </aside>
  );
}
