import { useState } from 'react';
import { FarmProvider, useFarm } from '@/providers/farm-provider';
import { Sidebar, type ViewKey } from '@/components/layout/sidebar';
import { Header } from '@/components/layout/header';
import { FieldScanPage } from '@/pages/field-scan';
import { DashboardPage } from '@/pages/dashboard';
import { AgroGPTPage } from '@/pages/agrogpt';
import { HistoryPage } from '@/pages/history';
import { SensorsPage } from '@/pages/sensors';
import { cropLabel } from '@/lib/types';
import { Menu, X } from 'lucide-react';

function Shell() {
  const farm = useFarm();
  const [view, setView] = useState<ViewKey>('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);
  const titleKey = view === 'scan' ? 'navFieldScan' : view === 'agrogpt' ? 'navAgroGPT' : view === 'history' ? 'navFieldHistory' : view === 'sensors' ? 'navSensors' : 'navDashboard';
  const descKey = view === 'scan' ? 'fieldScanDesc' : view === 'agrogpt' ? 'agroGPTDesc' : view === 'history' ? 'fieldHistoryDesc' : view === 'sensors' ? 'sensorsDesc' : 'dashboardDesc';
  const navigate = (v: ViewKey) => { setView(v); setMobileOpen(false); };
  return <div className="min-h-screen bg-background text-foreground"><div className="hidden h-screen md:flex"><Sidebar current={view} onNavigate={navigate} t={farm.t} lang={farm.lang} onToggleLang={farm.toggleLang}/><main className="min-w-0 flex-1 overflow-auto"><Header title={farm.t(titleKey as any)} description={farm.t(descKey as any)} t={farm.t} health={farm.health} healthLoading={farm.healthLoading} onRefreshHealth={farm.refreshHealth}/><div className="p-4 md:p-6">{view==='dashboard'&&<DashboardPage onNavigate={navigate}/>} {view==='scan'&&<FieldScanPage/>} {view==='agrogpt'&&<AgroGPTPage/>} {view==='history'&&<HistoryPage/>} {view==='sensors'&&<SensorsPage/>}</div></main></div>
  <div className="md:hidden"><header className="sticky top-0 z-40 flex items-center justify-between border-b bg-card/95 px-4 py-3 backdrop-blur"><div><p className="font-heading text-sm font-bold">{farm.t('appName')}</p><p className="text-xs text-muted-foreground">{cropLabel(farm.selectedCrop,farm.lang)}</p></div><button className="rounded-lg border p-2" onClick={()=>setMobileOpen(v=>!v)} aria-label="Menu">{mobileOpen?<X className="h-5 w-5"/>:<Menu className="h-5 w-5"/>}</button></header>{mobileOpen&&<div className="absolute inset-x-0 top-[57px] z-30 border-b bg-card p-3"><div className="grid gap-1">{(['dashboard','scan','agrogpt','history','sensors'] as ViewKey[]).map(v=><button key={v} onClick={()=>navigate(v)} className={`rounded-lg px-3 py-2 text-left text-sm ${view===v?'bg-primary text-primary-foreground':'hover:bg-muted'}`}>{farm.t((v==='dashboard'?'navDashboard':v==='scan'?'navFieldScan':v==='agrogpt'?'navAgroGPT':v==='history'?'navFieldHistory':'navSensors') as any)}</button>)}<button onClick={farm.toggleLang} className="mt-2 rounded-lg border px-3 py-2 text-sm">{farm.t('language')}: {farm.lang==='en'?'हिं':'EN'}</button></div></div>}<main className="p-4">{view==='dashboard'&&<DashboardPage onNavigate={navigate}/>} {view==='scan'&&<FieldScanPage/>} {view==='agrogpt'&&<AgroGPTPage/>} {view==='history'&&<HistoryPage/>} {view==='sensors'&&<SensorsPage/>}</main></div></div>;
}

export default function App() { return <FarmProvider><Shell/></FarmProvider>; }
