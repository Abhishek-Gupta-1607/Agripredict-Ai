import React from 'react';
import { Link } from 'react-router-dom';
import { BarChart3, Bot, CloudSun, ShieldCheck, Sprout, Wheat } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';

export const LandingPage: React.FC = () => {
  const { lang, setLang, t } = useLanguage();

  const features = [
    {
      icon: BarChart3,
      title: 'Yield Prediction & SHAP',
      desc: 'XGBoost regression across 10 major Indian crops with transparent feature explanations and regional comparisons.',
    },
    {
      icon: Sprout,
      title: 'Top-3 Crop Recommender',
      desc: 'Soil NPK, pH & climate classification with probability rankings and out-of-range applicability alerts.',
    },
    {
      icon: Bot,
      title: 'Hybrid Advisory & PAU RAG',
      desc: 'Combines verified agronomy rules with Punjab Agricultural University manuals and page-level citations.',
    },
    {
      icon: CloudSun,
      title: 'Crop-Specific Weather Alerts',
      desc: 'Distinguishes observed, forecast, and manual weather to alert on heat stress, frost, drought & heavy rain.',
    },
  ];

  return (
    <div className="min-h-screen bg-gradient-to-b from-agri-50 to-white">
      <header className="max-w-6xl mx-auto px-6 py-5 flex items-center justify-between">
        <div className="flex items-center gap-2.5">
          <Wheat className="w-8 h-8 text-agri-700" />
          <span className="text-xl font-bold text-agri-900">{t('appTitle')}</span>
        </div>
        <div className="flex items-center gap-3">
          <button
            onClick={() => setLang(lang === 'en' ? 'hi' : 'en')}
            className="px-3 py-1.5 rounded-lg border border-slate-200 text-sm font-medium text-slate-700 hover:bg-slate-100"
          >
            {lang === 'en' ? 'हिंदी' : 'English'}
          </button>
          <Link
            to="/auth"
            className="px-4 py-2 rounded-lg bg-agri-700 text-white text-sm font-semibold hover:bg-agri-800"
          >
            {t('login')} / {t('register')}
          </Link>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-6 py-14">
        <div className="max-w-3xl">
          <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-agri-100 text-agri-800 text-xs font-semibold mb-4">
            <ShieldCheck className="w-3.5 h-3.5" /> Evidence-Grounded Precision Agriculture
          </span>
          <h1 className="text-4xl md:text-5xl font-extrabold text-slate-900 tracking-tight leading-tight">
            {t('tagline')}
          </h1>
          <p className="mt-5 text-lg text-slate-600 leading-relaxed">
            Make data-driven crop, fertilizer, irrigation, and harvest decisions backed by
            explainable Machine Learning, verified PAU agricultural manuals, and crop-specific weather alerts.
          </p>
          <div className="mt-8 flex flex-wrap gap-4">
            <Link
              to="/auth"
              className="px-6 py-3 rounded-xl bg-agri-700 text-white font-semibold hover:bg-agri-800 shadow-sm"
            >
              Get Started Free
            </Link>
            <Link
              to="/dashboard"
              className="px-6 py-3 rounded-xl border border-slate-300 text-slate-700 font-semibold hover:bg-slate-100"
            >
              Open Dashboard
            </Link>
          </div>
        </div>

        <div className="mt-16 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {features.map((f) => {
            const Icon = f.icon;
            return (
              <div key={f.title} className="bg-white p-6 rounded-2xl border border-slate-200 shadow-sm">
                <div className="w-10 h-10 rounded-xl bg-agri-100 text-agri-700 flex items-center justify-center mb-4">
                  <Icon className="w-5 h-5" />
                </div>
                <h3 className="font-bold text-slate-900 mb-2">{f.title}</h3>
                <p className="text-sm text-slate-600 leading-relaxed">{f.desc}</p>
              </div>
            );
          })}
        </div>
      </main>
    </div>
  );
};
