import React, { useState } from 'react';
import { BookOpen, ShieldAlert } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';
import { advisoryApi } from '../services/api';
import type { AdvisoryApiResponse } from '../types/api';

export const AdvisoryPage: React.FC = () => {
  const { t } = useLanguage();
  const [form, setForm] = useState({
    state: 'Punjab',
    district: 'Ludhiana',
    crop: 'Wheat',
    season: 'Rabi',
    area_hectares: '4.0',
    growth_stage: 'Vegetative',
    soil_n_status: 'low',
    soil_p_status: 'medium',
    soil_k_status: 'medium',
    soil_ph: '7.4',
    temp_max_c: '36',
    rainfall_mm_24h: '0',
    humidity_pct: '55',
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [res, setRes] = useState<AdvisoryApiResponse | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const out = await advisoryApi.generate({
        ...form,
        area_hectares: parseFloat(form.area_hectares),
        soil_ph: form.soil_ph ? parseFloat(form.soil_ph) : null,
        temp_max_c: form.temp_max_c ? parseFloat(form.temp_max_c) : null,
        rainfall_mm_24h: form.rainfall_mm_24h ? parseFloat(form.rainfall_mm_24h) : null,
        humidity_pct: form.humidity_pct ? parseFloat(form.humidity_pct) : null,
        soil_test_verified: true,
      });
      setRes(out);
    } catch (err: any) {
      setError(err?.response?.data?.detail || 'Advisory generation failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">{t('advisory')}</h1>

      <form onSubmit={handleSubmit} className="bg-white p-6 rounded-xl border border-slate-200 grid grid-cols-2 md:grid-cols-4 gap-4">
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">State</label>
          <input value={form.state} onChange={(e) => setForm({ ...form, state: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">District</label>
          <input value={form.district} onChange={(e) => setForm({ ...form, district: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Crop</label>
          <input value={form.crop} onChange={(e) => setForm({ ...form, crop: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Growth Stage</label>
          <select value={form.growth_stage} onChange={(e) => setForm({ ...form, growth_stage: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            <option value="Sowing">Sowing</option>
            <option value="Crown Root Initiation">Crown Root Initiation</option>
            <option value="Vegetative">Vegetative</option>
            <option value="Flowering">Flowering</option>
            <option value="Grain Filling">Grain Filling</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Soil N Status</label>
          <select value={form.soil_n_status} onChange={(e) => setForm({ ...form, soil_n_status: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
            <option value="low">Low</option>
            <option value="medium">Medium</option>
            <option value="high">High</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Soil pH</label>
          <input type="number" step="0.1" value={form.soil_ph} onChange={(e) => setForm({ ...form, soil_ph: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Max Temp (°C)</label>
          <input type="number" step="0.5" value={form.temp_max_c} onChange={(e) => setForm({ ...form, temp_max_c: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
        </div>
        <div className="flex items-end">
          <button type="submit" disabled={loading} className="w-full py-2.5 rounded-lg bg-agri-700 text-white font-semibold text-sm hover:bg-agri-800">
            {loading ? t('loading') : 'Generate Advisory'}
          </button>
        </div>
      </form>

      {error && <div className="p-3 bg-red-50 text-red-700 rounded-lg text-sm">{error}</div>}

      {res && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <div className="lg:col-span-2 bg-white p-6 rounded-xl border border-slate-200 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="font-bold text-slate-900">Hybrid Agronomy Advisory</h2>
              <span className="px-2.5 py-1 rounded-full bg-agri-100 text-agri-800 text-xs font-semibold">
                {res.advisory.confidence_or_evidence_status}
              </span>
            </div>
            <p className="text-sm text-slate-800 bg-slate-50 p-3 rounded-lg">{res.advisory.situation_summary}</p>

            {res.weather_alerts.length > 0 && (
              <div className="p-3 rounded-lg bg-red-50 border border-red-200 space-y-1">
                <p className="font-bold text-xs text-red-900 flex items-center gap-1.5">
                  <ShieldAlert className="w-4 h-4" /> Active Weather Alerts
                </p>
                {res.weather_alerts.map((al, i) => (
                  <p key={i} className="text-xs text-red-800">• [{al.alert_type}] {al.message}</p>
                ))}
              </div>
            )}

            <div>
              <h3 className="font-semibold text-sm text-slate-900 mb-2">Recommended Actions</h3>
              <ul className="list-disc pl-5 space-y-1.5 text-sm text-slate-700">
                {res.advisory.recommended_action.map((a, i) => (
                  <li key={i}>{a}</li>
                ))}
              </ul>
            </div>

            <div>
              <h3 className="font-semibold text-sm text-slate-900 mb-1">Supporting Sources</h3>
              <ul className="space-y-1 text-xs text-slate-600">
                {res.advisory.supporting_source.map((s, i) => (
                  <li key={i}>• {s}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-3">
            <h2 className="font-bold text-slate-900 flex items-center gap-2">
              <BookOpen className="w-4 h-4 text-agri-700" /> PAU RAG Citations ({res.rag_citations.length})
            </h2>
            {res.rag_citations.map((c, idx) => (
              <div key={idx} className="p-3 rounded-lg bg-agri-50 border border-agri-100 text-xs space-y-1">
                <p className="font-bold text-agri-900">{c.document_title} — Page {c.page_number}</p>
                <p className="text-slate-700">{c.excerpt}...</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
