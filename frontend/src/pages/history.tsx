import { useMemo } from 'react';
import { useFarm } from '@/providers/farm-provider';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Badge } from '@/components/ui/badge';
import { ToneBadge } from '@/components/common/tone-badge';
import { riskTone, cropLabel } from '@/lib/types';
import { History as HistoryIcon, ArrowUpRight, Droplets, Bug, ScanLine } from 'lucide-react';

function badgeTone(t: ReturnType<typeof riskTone>) { return t === 'destructive' ? 'danger' as const : t === 'warning' ? 'warning' as const : t === 'success' ? 'success' as const : 'neutral' as const; }
export function HistoryPage() {
 const farm = useFarm();
 const rows = useMemo(() => farm.history, [farm.history]);
 return <div className="space-y-6"><Card><CardHeader><CardTitle className="flex items-center gap-2"><HistoryIcon className="h-5 w-5 text-primary" />{farm.t('fieldHistory')}</CardTitle><p className="text-sm text-muted-foreground">{farm.t('fieldHistoryDesc')}</p></CardHeader><CardContent>{rows.length ? <div className="overflow-x-auto"><table className="w-full text-sm"><thead><tr className="border-b text-left text-xs text-muted-foreground"><th className="px-3 py-3">{farm.t('scanTimestamp')}</th><th className="px-3 py-3">{farm.t('crop')}</th><th className="px-3 py-3">{farm.t('diseaseConfidence')}</th><th className="px-3 py-3">{farm.t('pestCount')}</th><th className="px-3 py-3">{farm.t('irrigationScore')}</th><th className="px-3 py-3">{farm.t('overallRisk')}</th></tr></thead><tbody>{rows.map(r => { const s=r.scan; return <tr key={r.id} className="border-b last:border-0"><td className="px-3 py-3 text-muted-foreground">{new Date(r.timestamp).toLocaleString()}</td><td className="px-3 py-3 font-medium">{cropLabel(s.crop,farm.lang)}</td><td className="px-3 py-3">{s.vision.disease.available ? `${(s.vision.disease.confidence*100).toFixed(1)}%` : '—'}</td><td className="px-3 py-3">{s.vision.pest_count}</td><td className="px-3 py-3">{s.irrigation_advisory.score.toFixed(1)}</td><td className="px-3 py-3"><ToneBadge tone={badgeTone(riskTone(s.overall_risk.level))}>{s.overall_risk.level}</ToneBadge></td></tr>})}</tbody></table></div> : <div className="py-14 text-center"><ScanLine className="mx-auto h-9 w-9 text-muted-foreground/60" /><p className="mt-3 font-medium">{farm.t('noHistory')}</p><p className="mt-1 text-sm text-muted-foreground">{farm.t('noHistoryDesc')}</p></div>}</CardContent></Card>
 <div className="grid gap-4 md:grid-cols-3">{[
  {label:farm.t('kpiSoilMoisture'),value:rows.length?`${(rows.reduce((a,r)=>a+r.scan.sensors.soil_moisture_pct,0)/rows.length).toFixed(1)}%`:'—',icon:Droplets},
  {label:farm.t('pestCount'),value:rows.length?String(rows.reduce((a,r)=>a+r.scan.vision.pest_count,0)):'0',icon:Bug},
  {label:farm.t('irrigationScore'),value:rows.length?(rows.reduce((a,r)=>a+r.scan.irrigation_advisory.score,0)/rows.length).toFixed(1):'—',icon:ArrowUpRight},
 ].map(({label,value,icon:Icon})=><Card key={label}><CardContent className="flex items-center gap-3 p-4"><div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary/10 text-primary"><Icon className="h-4 w-4"/></div><div><p className="text-xs text-muted-foreground">{label}</p><p className="font-mono text-xl font-bold">{value}</p></div></CardContent></Card>)}</div>
 </div>
}
