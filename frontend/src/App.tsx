import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AuthProvider, useAuth } from './hooks/useAuth';
import { LanguageProvider } from './hooks/useLanguage';
import { AppLayout } from './layouts/AppLayout';
import { AdvisoryPage } from './pages/AdvisoryPage';
import { AssistantPage } from './pages/AssistantPage';
import { AuthPage } from './pages/AuthPage';
import { CropRecommendPage } from './pages/CropRecommendPage';
import { DashboardPage } from './pages/DashboardPage';
import { FarmsPage } from './pages/FarmsPage';
import { HistoryHarvestPage } from './pages/HistoryHarvestPage';
import { LandingPage } from './pages/LandingPage';
import { WeatherPage } from './pages/WeatherPage';
import { YieldPredictPage } from './pages/YieldPredictPage';

const ProtectedRoute: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { user, loading } = useAuth();
  if (loading) return <div className="p-8 text-slate-500">Loading...</div>;
  if (!user) return <Navigate to="/auth" replace />;
  return <AppLayout>{children}</AppLayout>;
};

export const App: React.FC = () => {
  return (
    <LanguageProvider>
      <AuthProvider>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<LandingPage />} />
            <Route path="/auth" element={<AuthPage />} />
            <Route path="/dashboard" element={<ProtectedRoute><DashboardPage /></ProtectedRoute>} />
            <Route path="/farms" element={<ProtectedRoute><FarmsPage /></ProtectedRoute>} />
            <Route path="/predict" element={<ProtectedRoute><YieldPredictPage /></ProtectedRoute>} />
            <Route path="/recommend" element={<ProtectedRoute><CropRecommendPage /></ProtectedRoute>} />
            <Route path="/advisory" element={<ProtectedRoute><AdvisoryPage /></ProtectedRoute>} />
            <Route path="/assistant" element={<ProtectedRoute><AssistantPage /></ProtectedRoute>} />
            <Route path="/weather" element={<ProtectedRoute><WeatherPage /></ProtectedRoute>} />
            <Route path="/history" element={<ProtectedRoute><HistoryHarvestPage /></ProtectedRoute>} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </BrowserRouter>
      </AuthProvider>
    </LanguageProvider>
  );
};

export default App;
