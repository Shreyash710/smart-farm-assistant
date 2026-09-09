import { useFarm } from '@/providers/farm-provider';
import type { LucideIcon } from 'lucide-react';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { SensorControl } from '@/components/common/sensor-control';
import { Droplets, Thermometer, Cloud, FlaskConical, Zap, Gauge } from 'lucide-react';
import type { SensorReading } from '@/lib/types';
import type { TranslationKey } from '@/lib/i18n';

type SensorConfig = [
  labelKey: TranslationKey,
  unitKey: TranslationKey,
  sensorKey: keyof SensorReading,
  icon: LucideIcon,
  min: number,
  max: number,
  step: number,
];

const SENSOR_CONFIGS: SensorConfig[] = [
  ['soilMoisture', 'soilMoistureUnit', 'soil_moisture_pct', Droplets, 0, 100, 1],
  ['airTemperature', 'airTemperatureUnit', 'air_temperature_c', Thermometer, 0, 50, 0.5],
  ['relativeHumidity', 'relativeHumidityUnit', 'relative_humidity_pct', Cloud, 0, 100, 1],
  ['soilTemperature', 'soilTemperatureUnit', 'soil_temperature_c', Thermometer, 0, 50, 0.5],
  ['soilPh', 'soilPhUnit', 'soil_ph', FlaskConical, 3, 10, 0.1],
  ['soilEc', 'soilEcUnit', 'soil_ec_ms_cm', Zap, 0, 5, 0.01],
];

export function SensorsPage() {
 const farm=useFarm();
 return <div className="space-y-6"><Card><CardHeader><CardTitle className="flex items-center gap-2"><Gauge className="h-5 w-5 text-primary" />{farm.t('sensors')}</CardTitle><p className="text-sm text-muted-foreground">{farm.t('sensorsDesc')}</p></CardHeader><CardContent className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
 {SENSOR_CONFIGS.map(([labelKey, unitKey, sensorKey, Icon, min, max, step]) => (
   <SensorControl
     key={sensorKey}
     labelKey={labelKey}
     unitKey={unitKey}
     value={farm.sensors[sensorKey]}
     min={min}
     max={max}
     step={step}
     onChange={(value) => farm.setSensor(sensorKey, value)}
     t={farm.t}
     lang={farm.lang}
     icon={<Icon className="h-4 w-4" />}
     disabled={false}
   />
 ))}
 </CardContent></Card><Card><CardHeader><CardTitle>{farm.t('sensorSource')}</CardTitle></CardHeader><CardContent className="flex flex-wrap items-center gap-3"><Button variant={farm.sensorMode==='manual'?'default':'outline'} onClick={()=>farm.setSensorMode('manual')}>Manual</Button><Button variant={farm.sensorMode==='simulator'?'default':'outline'} onClick={()=>farm.setSensorMode('simulator')}>Simulator</Button><Button variant="outline" onClick={farm.generateSimulatedSensors}>{farm.t('generateSimulated')}</Button><span className="text-sm text-muted-foreground">{farm.t('liveUnavailableDesc')}</span></CardContent></Card></div>
}
