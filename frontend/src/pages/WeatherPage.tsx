import React, { useState } from 'react';
import { CloudSun } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';
import { advisoryApi } from '../services/api';

export const WeatherPage: React.FC = () => {
  const { t } = useLanguage();
  const [district, setDistrict] = useState('Ludhiana');
  const [crop, setCrop] = useState('Wheat');
  const [tempC, setTempC] = useState('36.5');
  const [humidityPct, setHumidityPct] = useState('48');
  const [rainMm, setRainMm] = useState('0');
  const [data, setData] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(false);

  const handleFetch = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    try {
      const res = await advisoryApi.weather(district, {
        crop,
        temp_c: tempC ? parseFloat(tempC) : undefined,
        humidity_pct: humidityPct ? parseFloat(humidityPct) : undefined,
        rainfall_mm_24h: rainMm ? parseFloat(rainMm) : 0,
      });
      setData(res);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
        <CloudSun className="w-6 h-6 text-agri-700" /> {t('weather')}
      </h1>

      <form onSubmit={handleFetch} className="bg-white p-6 rounded-xl border border-slate-200 grid grid-cols-2 md:grid-cols-6 gap-4 items-end">
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">District</label>
          <input value={district} onChange={(e) => setDistrict(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Crop</label>
          <input value={crop} onChange={(e) => setCrop(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Fallback Temp (°C)</label>
          <input type="number" step="0.5" value={tempC} onChange={(e) => setTempC(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Fallback Humidity (%)</label>
          <input type="number" step="1" value={humidityPct} onChange={(e) => setHumidityPct(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">24h Rain (mm)</label>
          <input type="number" step="0.5" value={rainMm} onChange={(e) => setRainMm(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <button type="submit" disabled={loading} className="py-2.5 rounded-lg bg-agri-700 text-white font-semibold text-sm hover:bg-agri-800">
          {loading ? t('loading') : 'Check Weather'}
        </button>
      </form>

      {data && (
        <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-bold text-slate-900">{data.location}</h2>
            <span className="px-2.5 py-1 rounded-full bg-sky-100 text-sky-800 text-xs font-semibold uppercase">
              Source Nature: {data.data_nature}
            </span>
          </div>

          {data.observation && (
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
              <div className="p-3 rounded-lg bg-slate-50">
                <p className="text-xs text-slate-500">Temperature</p>
                <p className="text-lg font-bold">{data.observation.temp_c}°C</p>
              </div>
              <div className="p-3 rounded-lg bg-slate-50">
                <p className="text-xs text-slate-500">Humidity</p>
                <p className="text-lg font-bold">{data.observation.humidity_pct}%</p>
              </div>
              <div className="p-3 rounded-lg bg-slate-50">
                <p className="text-xs text-slate-500">24h Rainfall</p>
                <p className="text-lg font-bold">{data.observation.rainfall_mm_24h} mm</p>
              </div>
              <div className="p-3 rounded-lg bg-slate-50">
                <p className="text-xs text-slate-500">Provider</p>
                <p className="text-sm font-semibold">{data.observation.source_provider}</p>
              </div>
            </div>
          )}

          {data.alerts?.length > 0 ? (
            <div className="space-y-2">
              <h3 className="font-semibold text-sm text-red-900">Crop-Specific Risk Alerts</h3>
              {data.alerts.map((a: any, idx: number) => (
                <div key={idx} className="p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-900">
                  <span className="font-bold">[{a.alert_type}]</span> {a.message} ({a.source_reference})
                </div>
              ))}
            </div>
          ) : (
            <p className="text-sm text-green-700">No acute weather risk alerts triggered for {crop}.</p>
          )}
        </div>
      )}
    </div>
  );
};
