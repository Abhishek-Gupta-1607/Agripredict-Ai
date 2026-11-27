import React, { useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { AlertCircle } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';
import { predictionApi } from '../services/api';
import type { CropRecommendationApiResponse } from '../types/api';

export const CropRecommendPage: React.FC = () => {
  const { t } = useLanguage();
  const [form, setForm] = useState({
    n: '85',
    p: '45',
    k: '40',
    temperature: '24',
    humidity: '82',
    ph: '6.5',
    rainfall: '220',
    state: 'Punjab',
    season: 'Kharif',
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState<CropRecommendationApiResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const res = await predictionApi.recommendCrop({
        n: parseFloat(form.n),
        p: parseFloat(form.p),
        k: parseFloat(form.k),
        temperature: parseFloat(form.temperature),
        humidity: parseFloat(form.humidity),
        ph: parseFloat(form.ph),
        rainfall: parseFloat(form.rainfall),
        state: form.state || null,
        season: form.season || null,
      });
      setResult(res);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Recommendation failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">{t('cropRecommend')}</h1>

      <form onSubmit={handleSubmit} className="bg-white p-6 rounded-xl border border-slate-200 grid grid-cols-2 md:grid-cols-5 gap-4">
        {[
          { key: 'n', label: 'Nitrogen (N kg/ha)', min: 0, max: 500 },
          { key: 'p', label: 'Phosphorus (P kg/ha)', min: 0, max: 500 },
          { key: 'k', label: 'Potassium (K kg/ha)', min: 0, max: 500 },
          { key: 'temperature', label: 'Temperature (°C)', min: -10, max: 60 },
          { key: 'humidity', label: 'Humidity (%)', min: 0, max: 100 },
          { key: 'ph', label: 'Soil pH', min: 0, max: 14 },
          { key: 'rainfall', label: 'Rainfall (mm)', min: 0, max: 5000 },
        ].map((f) => (
          <div key={f.key}>
            <label className="block text-xs font-semibold text-slate-600 mb-1">{f.label}</label>
            <input
              type="number"
              step="0.1"
              min={f.min}
              max={f.max}
              required
              value={(form as any)[f.key]}
              onChange={(e) => setForm({ ...form, [f.key]: e.target.value })}
              className="w-full px-3 py-2 border rounded-lg text-sm"
            />
          </div>
        ))}
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">State (Context)</label>
          <input value={form.state} onChange={(e) => setForm({ ...form, state: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Season (Context)</label>
          <input value={form.season} onChange={(e) => setForm({ ...form, season: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div className="flex items-end">
          <button type="submit" disabled={loading} className="w-full py-2.5 rounded-lg bg-agri-700 text-white font-semibold text-sm hover:bg-agri-800">
            {loading ? t('loading') : 'Suggest Top-3 Crops'}
          </button>
        </div>
      </form>

      {error && <div className="p-3 bg-red-50 text-red-700 rounded-lg text-sm">{error}</div>}

      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="font-bold text-slate-900">Top-3 Suitable Crops</h2>
              <span className="px-2.5 py-1 rounded-full text-xs font-semibold bg-agri-100 text-agri-800">
                Confidence: {result.confidence_status}
              </span>
            </div>

            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={result.top_3_crops}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="crop" />
                  <YAxis unit="%" domain={[0, 100]} />
                  <Tooltip formatter={(val: number) => [`${val.toFixed(1)}%`, 'Probability']} />
                  <Bar dataKey="confidence_pct" fill="#16a34a" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>

            <div className="space-y-2">
              {result.top_3_crops.map((s) => (
                <div key={s.rank} className="flex items-center justify-between p-3 rounded-lg bg-slate-50 border">
                  <div>
                    <span className="font-bold text-slate-900 capitalize">#{s.rank} {s.crop}</span>
                    <span className="ml-2 text-xs text-slate-500">
                      {s.yield_model_supported ? `Yield model supported (${s.engine_a_crop_name})` : 'No Engine A yield history'}
                    </span>
                  </div>
                  <span className="font-bold text-agri-700">{s.confidence_pct.toFixed(1)}%</span>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
            <h2 className="font-bold text-slate-900 flex items-center gap-2">
              <AlertCircle className="w-5 h-5 text-amber-500" /> Applicability & Uncertainty Checks
            </h2>
            <p className="text-sm text-slate-700 bg-amber-50 border border-amber-200 p-3 rounded-lg">
              {result.location_season_disclaimer}
            </p>
            {result.uncertainty_warnings.length > 0 && (
              <div className="p-3 bg-red-50 border border-red-200 rounded-lg text-xs text-red-800 space-y-1">
                {result.uncertainty_warnings.map((w, i) => (
                  <p key={i}>• {w}</p>
                ))}
              </div>
            )}
            <div className="text-xs text-slate-600 space-y-1">
              <p className="font-semibold text-slate-800">Dataset Limitations:</p>
              {result.limitations.map((l, i) => (
                <p key={i}>• {l}</p>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
