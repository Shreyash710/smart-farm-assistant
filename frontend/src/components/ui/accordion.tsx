import { cn } from '@/lib/utils';
import { ChevronDown } from 'lucide-react';
import { useState, type ReactNode } from 'react';

export interface AccordionItem {
  key: string;
  header: ReactNode;
  children: ReactNode;
  defaultOpen?: boolean;
}

export function Accordion({ items, className }: { items: AccordionItem[]; className?: string }) {
  const [open, setOpen] = useState<Record<string, boolean>>(() =>
    Object.fromEntries(items.map((i) => [i.key, !!i.defaultOpen])),
  );

  return (
    <div className={cn('divide-y divide-border rounded-lg border bg-card', className)}>
      {items.map((item) => {
        const isOpen = open[item.key];
        return (
          <div key={item.key}>
            <button
              type="button"
              onClick={() => setOpen((p) => ({ ...p, [item.key]: !p[item.key] }))}
              className="flex w-full items-center justify-between px-5 py-4 text-left transition-colors hover:bg-muted/30"
            >
              <div className="flex-1">{item.header}</div>
              <ChevronDown
                className={cn(
                  'h-4 w-4 shrink-0 text-muted-foreground transition-transform duration-200',
                  isOpen && 'rotate-180',
                )}
              />
            </button>
            {isOpen && (
              <div className="px-5 pb-5 pt-0 animate-fade-in">{item.children}</div>
            )}
          </div>
        );
      })}
    </div>
  );
}
