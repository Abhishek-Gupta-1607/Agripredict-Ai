import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import {
  BarChart3,
  Bot,
  CloudSun,
  FileText,
  History,
  Languages,
  LayoutDashboard,
  LogOut,
  Sprout,
  Tractor,
  Wheat,
} from 'lucide-react';
import { useAuth } from '../hooks/useAuth';
import { useLanguage } from '../hooks/useLanguage';

export const AppLayout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, logout } = useAuth();
  const { lang, setLang, t } = useLanguage();
  const location = useLocation();

  const navItems = [
    { to: '/dashboard', label: t('dashboard'), icon: LayoutDashboard },
    { to: '/farms', label: t('farms'), icon: Tractor },
    { to: '/predict', label: t('yieldPredict'), icon: BarChart3 },
    { to: '/recommend', label: t('cropRecommend'), icon: Sprout },
    { to: '/advisory', label: t('advisory'), icon: FileText },
    { to: '/assistant', label: t('assistant'), icon: Bot },
    { to: '/weather', label: t('weather'), icon: CloudSun },
    { to: '/history', label: t('history'), icon: History },
  ];

  return (
    <div className="min-h-screen flex flex-col md:flex-row bg-slate-50">
      <aside className="w-full md:w-64 bg-agri-900 text-white flex flex-col shrink-0">
        <div className="p-5 border-b border-agri-800 flex items-center gap-2.5">
          <Wheat className="w-7 h-7 text-agri-500" />
          <div>
            <h1 className="font-bold text-lg leading-tight">{t('appTitle')}</h1>
            <p className="text-xs text-green-200/80">Smart Farm Decision Support</p>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = location.pathname === item.to;
            return (
              <Link
                key={item.to}
                to={item.to}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition ${
                  active
                    ? 'bg-agri-700 text-white shadow-sm'
                    : 'text-green-100/85 hover:bg-agri-800/70'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="p-4 border-t border-agri-800 space-y-3">
          <button
            onClick={() => setLang(lang === 'en' ? 'hi' : 'en')}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-lg bg-agri-800 hover:bg-agri-700 text-xs font-semibold"
          >
            <Languages className="w-4 h-4" />
            {lang === 'en' ? 'Switch to हिंदी' : 'Switch to English'}
          </button>

          {user && (
            <div className="flex items-center justify-between text-xs text-green-100/90">
              <span className="truncate font-medium">{user.full_name}</span>
              <button
                onClick={logout}
                className="inline-flex items-center gap-1 text-red-300 hover:text-red-200"
                title={t('logout')}
              >
                <LogOut className="w-4 h-4" />
              </button>
            </div>
          )}
        </div>
      </aside>

      <main className="flex-1 p-4 md:p-8 overflow-y-auto">{children}</main>
    </div>
  );
};
