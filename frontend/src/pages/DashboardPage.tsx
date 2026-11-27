import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { AlertTriangle, BarChart3, Download, Sprout, Tractor } from 'lucide-react';
import { ShapChart } from '../components/ShapChart';
import { YieldTrendChart } from '../components/YieldTrendChart';
import { useLanguage } from '../hooks/useLanguage';
import { advisoryApi, farmApi, predictionApi } from '../services/api';
import type { Farm, PredictionHistoryItem } from '../types/api';

export const DashboardPage: React.FC = () => {
  const { t } = useLanguage();
  const [farms, setFarms] = useState<Farm[]>([]);
  const [history, setHistory] = useState<PredictionHistoryItem[]>([]);
  const [advisories, setAdvisories] = useState<Array<Record<string, any>>>([]);
  const [latestDetail, setLatestDetail] = useState<Record<string, any> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    Promise.all([farmApi.list(), predictionApi.history(), advisoryApi.history()])
      .then(async ([f, h, a]) => {
        setFarms(f);
        setHistory(h);
        setAdvisories(a);
        const latestYield = h.find((item) => item.prediction_type === 'yield');
        if (latestYield) {
          const det = await predictionApi.detail(latestYield.id);
          setLatestDetail(det);
        }
      })
      .catch(() => setError('Failed to load dashboard data.'))
      .finally(() => setLoading(false));
  }, []);

  const handleDownloadPdf = async (predId: string) => {
    const blob = await predictionApi.downloadReportPdf(predId);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `agripredict_report_${predId}.pdf`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) return <div className="p-8 text-slate-500">{t('loading')}</div>;

  const latestYieldPred = history.find((h) => h.prediction_type === 'yield');
  const latestRecPred = history.find((h) => h.prediction_type === 'crop_recommendation');
  const latestAdv = advisories[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">{t('dashboard')}</h1>
          <p className="text-sm text-slate-600">Overview of your registered farms, predictions, SHAP drivers, and alerts.</p>
        </div>
        <div className="flex gap-2">
          <Link to="/predict" className="px-4 py-2 rounded-lg bg-agri-700 text-white text-sm font-semibold hover:bg-agri-800">
            + {t('yieldPredict')}
          </Link>
          <Link to="/advisory" className="px-4 py-2 rounded-lg border border-slate-300 bg-white text-slate-700 text-sm font-semibold hover:bg-slate-50">
            {t('advisory')}
          </Link>
        </div>
      </div>

      {error && <div className="p-3 bg-red-50 text-red-700 rounded-lg text-sm">{error}</div>}

      <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <div className="flex items-center gap-2 text-slate-500 text-xs font-semibold uppercase">
            <Tractor className="w-4 h-4 text-agri-600" /> Registered Farms
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">{farms.length}</p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <div className="flex items-center gap-2 text-slate-500 text-xs font-semibold uppercase">
            <BarChart3 className="w-4 h-4 text-agri-600" /> {t('predictedYield')}
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {latestYieldPred?.predicted_yield_t_ha?.toFixed(2) ?? '—'}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {latestYieldPred ? `${String(latestYieldPred.input_payload.crop)} (${String(latestYieldPred.input_payload.season)})` : 'No prediction yet'}
          </p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <div className="flex items-center gap-2 text-slate-500 text-xs font-semibold uppercase">
            <Sprout className="w-4 h-4 text-agri-600" /> {t('estimatedProduction')}
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">
            {latestYieldPred?.estimated_production_tonnes?.toFixed(2) ?? '—'}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {latestYieldPred ? `${String(latestYieldPred.input_payload.district)}, ${String(latestYieldPred.input_payload.state)}` : ''}
          </p>
        </div>

        <div className="bg-white p-5 rounded-xl border border-slate-200">
          <div className="flex items-center gap-2 text-slate-500 text-xs font-semibold uppercase">
            <AlertTriangle className="w-4 h-4 text-amber-500" /> Active Alerts / Advisories
          </div>
          <p className="mt-2 text-2xl font-bold text-slate-900">{advisories.length}</p>
          {latestYieldPred && (
            <button
              onClick={() => handleDownloadPdf(latestYieldPred.id)}
              className="mt-1 inline-flex items-center gap-1 text-xs font-semibold text-agri-700 hover:underline"
            >
              <Download className="w-3.5 h-3.5" /> {t('downloadPdf')}
            </button>
          )}
        </div>
      </div>

      {!latestYieldPred && farms.length === 0 ? (
        <div className="bg-white p-10 rounded-xl border border-dashed border-slate-300 text-center">
          <p className="text-slate-600 mb-4">{t('noData')}</p>
          <Link to="/farms" className="inline-block px-4 py-2 rounded-lg bg-agri-700 text-white text-sm font-semibold">
            Register Your First Farm
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-white p-6 rounded-xl border border-slate-200">
            <h2 className="font-bold text-slate-900 mb-3">{t('shapTitle')}</h2>
            {latestDetail?.shap_explanation?.all_contributions ? (
              <>
                <ShapChart contributions={latestDetail.shap_explanation.all_contributions} />
                <p className="mt-3 text-xs text-slate-500">{latestDetail.shap_explanation.disclaimer}</p>
              </>
            ) : (
              <p className="text-sm text-slate-500">Run a yield prediction to view SHAP feature explanations.</p>
            )}
          </div>

          <div className="bg-white p-6 rounded-xl border border-slate-200 space-y-4">
            <h2 className="font-bold text-slate-900">Latest Farm Advisory & Weather Alerts</h2>
            {latestAdv ? (
              <div className="space-y-3 text-sm">
                <p className="text-slate-700">{latestAdv.advisory?.situation_summary}</p>
                {latestAdv.weather_alerts?.length > 0 && (
                  <div className="p-3 rounded-lg bg-amber-50 border border-amber-200">
                    <p className="font-semibold text-amber-900 mb-1">Weather Alerts:</p>
                    {latestAdv.weather_alerts.map((al: any, i: number) => (
                      <p key={i} className="text-xs text-amber-800">• {al.message}</p>
                    ))}
                  </div>
                )}
                <div>
                  <p className="font-semibold text-slate-800">Recommended Actions:</p>
                  <ul className="list-disc pl-5 text-slate-600 space-y-1 mt-1">
                    {(latestAdv.advisory?.recommended_action || []).slice(0, 4).map((act: string, idx: number) => (
                      <li key={idx}>{act}</li>
                    ))}
                  </ul>
                </div>
              </div>
            ) : (
              <p className="text-sm text-slate-500">No advisories generated yet.</p>
            )}

            {latestRecPred && (
              <div className="pt-3 border-t border-slate-200">
                <p className="text-xs font-semibold text-slate-500 uppercase mb-1">Latest Recommendation Input</p>
                <p className="text-sm text-slate-700">
                  Check <Link to="/history" className="text-agri-700 font-semibold underline">Prediction History</Link> to inspect saved Top-3 crops.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Keep YieldTrendChart imported & usable when trend history exists */}
      {latestDetail?.shap_explanation && (
        <div className="hidden">
          <YieldTrendChart trend={[]} />
        </div>
      )}
    </div>
  );
};
