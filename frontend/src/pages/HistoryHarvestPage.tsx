import React, { useEffect, useState } from 'react';
import { Download } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';
import { farmApi, predictionApi } from '../services/api';
import type { Farm, PredictionHistoryItem } from '../types/api';

export const HistoryHarvestPage: React.FC = () => {
  const { t } = useLanguage();
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);
  const [farms, setFarms] = useState<Farm[]>([]);
  const [harvestForm, setHarvestForm] = useState({
    farm_id: '',
    prediction_id: '',
    crop: 'Wheat',
    season: 'Rabi',
    harvest_year: '2020',
    actual_area_hectares: '4.5',
    actual_production_tonnes: '21.6',
  });
  const [message, setMessage] = useState('');

  useEffect(() => {
    Promise.all([predictionApi.history(), farmApi.list()]).then(([h, f]) => {
      setHistory(h);
      setFarms(f);
      if (f.length > 0) setHarvestForm((prev) => ({ ...prev, farm_id: f[0].id }));
    });
  }, []);

  const handleDownload = async (id: string) => {
    const blob = await predictionApi.downloadReportPdf(id);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agripredict_report_${id}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleHarvestSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setMessage('');
    const res = await predictionApi.recordHarvest({
      farm_id: harvestForm.farm_id,
      prediction_id: harvestForm.prediction_id || null,
      crop: harvestForm.crop,
      season: harvestForm.season,
      harvest_year: parseInt(harvestForm.harvest_year, 10),
      actual_area_hectares: parseFloat(harvestForm.actual_area_hectares),
      actual_production_tonnes: parseFloat(harvestForm.actual_production_tonnes),
    });
    setMessage(`Harvest recorded! Actual yield: ${res.actual_yield_t_ha} t/ha (${res.note})`);
  };

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-bold text-slate-900">{t('history')}</h1>

      <div className="bg-white p-6 rounded-xl border border-slate-200 overflow-x-auto">
        <h2 className="font-bold text-slate-900 mb-3">Prediction History ({history.length})</h2>
        {history.length === 0 ? (
          <p className="text-sm text-slate-500">No predictions saved yet.</p>
        ) : (
          <table className="w-full text-sm text-left">
            <thead className="text-xs text-slate-500 uppercase border-b">
              <tr>
                <th className="py-2 pr-4">Type</th>
                <th className="py-2 pr-4">Inputs</th>
                <th className="py-2 pr-4">Predicted Yield</th>
                <th className="py-2 pr-4">Model</th>
                <th className="py-2">Report</th>
              </tr>
            </thead>
            <tbody>
              {history.map((h) => (
                <tr key={h.id} className="border-b last:border-none">
                  <td className="py-2.5 pr-4 font-semibold capitalize">{h.prediction_type.replace('_', ' ')}</td>
                  <td className="py-2.5 pr-4 text-xs text-slate-600">
                    {h.input_payload.crop ? `${String(h.input_payload.crop)} (${String(h.input_payload.district || '')})` : 'Soil NPK & Climate'}
                  </td>
                  <td className="py-2.5 pr-4">{h.predicted_yield_t_ha ? `${h.predicted_yield_t_ha.toFixed(2)} t/ha` : '—'}</td>
                  <td className="py-2.5 pr-4 text-xs">{h.model_version_tag}</td>
                  <td className="py-2.5">
                    {h.prediction_type === 'yield' && (
                      <button onClick={() => handleDownload(h.id)} className="inline-flex items-center gap-1 text-xs font-semibold text-agri-700 hover:underline">
                        <Download className="w-3.5 h-3.5" /> PDF
                      </button>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>

      <form onSubmit={handleHarvestSubmit} className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
        <h2 className="font-bold text-slate-900">Actual Harvest Entry (Evaluation Feedback)</h2>
        {message && <div className="p-3 bg-green-50 text-green-800 text-xs rounded-lg">{message}</div>}
        <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Farm</label>
            <select required value={harvestForm.farm_id} onChange={(e) => setHarvestForm({ ...harvestForm, farm_id: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm bg-white">
              <option value="">Select farm</option>
              {farms.map((f) => (
                <option key={f.id} value={f.id}>{f.name}</option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Crop</label>
            <input value={harvestForm.crop} onChange={(e) => setHarvestForm({ ...harvestForm, crop: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Season</label>
            <input value={harvestForm.season} onChange={(e) => setHarvestForm({ ...harvestForm, season: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Area (ha)</label>
            <input type="number" step="0.1" value={harvestForm.actual_area_hectares} onChange={(e) => setHarvestForm({ ...harvestForm, actual_area_hectares: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
          </div>
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Production (t)</label>
            <input type="number" step="0.1" value={harvestForm.actual_production_tonnes} onChange={(e) => setHarvestForm({ ...harvestForm, actual_production_tonnes: e.target.value })} className="w-full px-3 py-2 border rounded-lg text-sm" />
          </div>
          <div className="flex items-end">
            <button type="submit" disabled={!harvestForm.farm_id} className="w-full py-2 rounded-lg bg-agri-700 text-white text-sm font-semibold disabled:opacity-50">
              Log Harvest
            </button>
          </div>
        </div>
      </form>
    </div>
  );
};
