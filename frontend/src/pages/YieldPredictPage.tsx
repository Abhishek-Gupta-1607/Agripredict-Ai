import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { ShapChart } from '../components/ShapChart';
import { YieldTrendChart } from '../components/YieldTrendChart';
import { useLanguage } from '../hooks/useLanguage';
import { farmApi, predictionApi } from '../services/api';
import type { CropInfo, Farm, LocationItem, YieldPredictionApiResponse } from '../types/api';

export const YieldPredictPage: React.FC = () => {
  const { t } = useLanguage();
  const [farms, setFarms] = useState<Farm[]>([]);
  const [crops, setCrops] = useState<CropInfo[]>([]);
  const [locations, setLocations] = useState<LocationItem[]>([]);

  const [farmId, setFarmId] = useState('');
  const [state, setState] = useState('Punjab');
  const [district, setDistrict] = useState('Ludhiana');
  const [crop, setCrop] = useState('Wheat');
  const [season, setSeason] = useState('Rabi');
  const [area, setArea] = useState('4.5');
  const [year, setYear] = useState('2020');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<YieldPredictionApiResponse | null>(null);

  useEffect(() => {
    Promise.all([farmApi.list(), farmApi.crops(), farmApi.locations()]).then(([f, c, l]) => {
      setFarms(f);
      setCrops(c);
      setLocations(l);
    });
  }, []);

  const states = Array.from(new Set(locations.map((l) => l.state))).sort();
  const districts = locations.filter((l) => l.state === state).map((l) => l.district);

  const handleSelectFarm = (id: string) => {
    setFarmId(id);
    const found = farms.find((f) => f.id === id);
    if (found) {
      setState(found.location.state);
      setDistrict(found.location.district);
      setArea(String(found.area_hectares));
    }
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res = await predictionApi.predictYield({
        farm_id: farmId || null,
        state,
        district,
        crop,
        season,
        area_hectares: parseFloat(area),
        prediction_year: parseInt(year, 10),
      });
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Prediction failed.');
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadPdf = async () => {
    if (!result) return;
    const blob = await predictionApi.downloadReportPdf(result.prediction_id);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agripredict_report_${result.prediction_id}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">{t('yieldPredict')}</h1>

      <form onSubmit={handleSubmit} className="bg-white p-6 rounded-xl border border-slate-200 grid grid-cols-1 md:grid-cols-3 lg:grid-cols-6 gap-4 items-end">
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Saved Farm (Optional)</label>
          <select value={farmId} onChange={(e) => handleSelectFarm(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            <option value="">Custom Input</option>
            {farms.map((f) => (
              <option key={f.id} value={f.id}>{f.name}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">State</label>
          <select
            value={state}
            onChange={(e) => {
              setState(e.target.value);
              const first = locations.find((l) => l.state === e.target.value);
              if (first) setDistrict(first.district);
            }}
            className="w-full px-3 py-2 border rounded-lg text-sm bg-white"
          >
            {(states.length > 0 ? states : ['Punjab']).map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">District</label>
          <select value={district} onChange={(e) => setDistrict(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            {(districts.length > 0 ? districts : ['Ludhiana']).map((d) => (
              <option key={d} value={d}>{d}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Crop</label>
          <select value={crop} onChange={(e) => setCrop(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            {(crops.length > 0 ? crops.map((c) => c.name) : ['Wheat', 'Rice', 'Maize']).map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Season</label>
          <select value={season} onChange={(e) => setSeason(e.target.value)} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            {['Rabi', 'Kharif', 'Summer', 'Whole Year', 'Autumn', 'Winter'].map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </div>

        <div className="flex gap-2">
          <div className="flex-1">
            <label className="block text-xs font-semibold text-slate-600 mb-1">Area (ha)</label>
            <input type="number" step="0.1" min="0.01" required value={area} onChange={(e) => setArea(e.target.value)} className="w-full px-2.5 py-2 border rounded-lg text-sm" />
          </div>
          <div className="w-20">
            <label className="block text-xs font-semibold text-slate-600 mb-1">Year</label>
            <input type="number" min="2000" max="2035" required value={year} onChange={(e) => setYear(e.target.value)} className="w-full px-2 py-2 border rounded-lg text-sm" />
          </div>
        </div>

        <div className="md:col-span-3 lg:col-span-6 flex justify-end">
          <button type="submit" disabled={loading} className="px-6 py-2.5 rounded-lg bg-agri-700 text-white font-semibold text-sm hover:bg-agri-800 disabled:opacity-60">
            {loading ? t('loading') : 'Predict Yield & Explain'}
          </button>
        </div>
      </form>

      {error && <div className="p-3 bg-red-50 text-red-700 rounded-lg text-sm">{error}</div>}

      {result && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div className="bg-white p-5 rounded-xl border border-slate-200">
              <p className="text-xs font-semibold text-slate-500 uppercase">{t('predictedYield')}</p>
              <p className="text-3xl font-bold text-agri-800 mt-1">{result.yield_prediction.predicted_yield_t_ha.toFixed(2)}</p>
              <p className="text-xs text-slate-500 mt-1">
                Interval: [{result.yield_prediction.prediction_interval_t_ha[0].toFixed(2)}, {result.yield_prediction.prediction_interval_t_ha[1].toFixed(2)}]
              </p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200">
              <p className="text-xs font-semibold text-slate-500 uppercase">{t('estimatedProduction')}</p>
              <p className="text-3xl font-bold text-slate-900 mt-1">{result.yield_prediction.estimated_production_tonnes.toFixed(2)}</p>
              <p className="text-xs text-slate-500 mt-1">Area: {result.yield_prediction.area_hectares} ha</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200">
              <p className="text-xs font-semibold text-slate-500 uppercase">{t('regionalAverage')}</p>
              <p className="text-3xl font-bold text-sky-700 mt-1">
                {result.yield_prediction.regional_crop_average_t_ha?.toFixed(2) ?? 'N/A'}
              </p>
              <p className="text-xs text-slate-500 mt-1">National: {result.yield_prediction.national_crop_average_t_ha?.toFixed(2) ?? 'N/A'} t/ha</p>
            </div>

            <div className="bg-white p-5 rounded-xl border border-slate-200 flex flex-col justify-between">
              <div>
                <p className="text-xs font-semibold text-slate-500 uppercase">Model Version</p>
                <p className="text-lg font-bold text-slate-900 mt-1">{result.yield_prediction.model_version}</p>
                <p className="text-xs text-slate-500">{result.yield_prediction.strategy_used}</p>
              </div>
              <button onClick={handleDownloadPdf} className="mt-3 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg bg-agri-50 text-agri-800 text-xs font-semibold hover:bg-agri-100">
                <Download className="w-4 h-4" /> {t('downloadPdf')}
              </button>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="bg-white p-6 rounded-xl border border-slate-200">
              <h2 className="font-bold text-slate-900 mb-3">Historical Yield Trend & Forecast</h2>
              <YieldTrendChart
                trend={result.yield_prediction.historical_trend}
                predictedYield={result.yield_prediction.predicted_yield_t_ha}
                regionalAvg={result.yield_prediction.regional_crop_average_t_ha}
              />
            </div>

            <div className="bg-white p-6 rounded-xl border border-slate-200">
              <h2 className="font-bold text-slate-900 mb-3">{t('shapTitle')}</h2>
              <ShapChart contributions={result.shap_explanation.all_contributions} />
              <ul className="mt-3 space-y-1.5 text-xs text-slate-700">
                {result.shap_explanation.top_3_contributors.map((c) => (
                  <li key={c.feature}>• {c.explanation}</li>
                ))}
              </ul>
              <p className="mt-3 text-[11px] text-slate-500 italic">{result.shap_explanation.disclaimer}</p>
            </div>
          </div>

          <div className="bg-amber-50 p-4 rounded-xl border border-amber-200 text-xs text-amber-900 space-y-1">
            <p className="font-bold">Model Limitations:</p>
            {result.yield_prediction.limitations.map((lim, i) => (
              <p key={i}>• {lim}</p>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
