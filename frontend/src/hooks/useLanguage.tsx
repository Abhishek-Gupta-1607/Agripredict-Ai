import React, { createContext, useContext, useState } from 'react';

export type SupportedLang = 'en' | 'hi';

const TRANSLATIONS: Record<SupportedLang, Record<string, string>> = {
  en: {
    appTitle: 'AgriPredict AI',
    tagline: 'Explainable Crop Yield Prediction & Grounded Farm Advisory',
    dashboard: 'Dashboard',
    farms: 'My Farms',
    yieldPredict: 'Yield Prediction',
    cropRecommend: 'Crop Recommendation',
    advisory: 'Farm Advisory',
    assistant: 'AI Assistant',
    weather: 'Weather Alerts',
    history: 'History & Harvest',
    login: 'Sign In',
    register: 'Register',
    logout: 'Logout',
    predictedYield: 'Predicted Yield (t/ha)',
    estimatedProduction: 'Estimated Production (t)',
    regionalAverage: 'Regional Average (t/ha)',
    shapTitle: 'Explainable AI (SHAP) Drivers',
    downloadPdf: 'Download PDF Report',
    loading: 'Loading...',
    noData: 'No records yet. Run a prediction or register a farm to begin.',
  },
  hi: {
    appTitle: 'एग्रीप्रेडिक्ट एआई',
    tagline: 'व्याख्यात्मक फसल उपज अनुमान एवं कृषि सलाह प्रणाली',
    dashboard: 'डैशबोर्ड',
    farms: 'मेरे खेत',
    yieldPredict: 'उपज अनुमान',
    cropRecommend: 'फसल सुझाव',
    advisory: 'कृषि सलाह',
    assistant: 'एआई सहायक',
    weather: 'मौसम चेतावनी',
    history: 'इतिहास व कटाई',
    login: 'लॉगिन',
    register: 'पंजीकरण',
    logout: 'लॉगआउट',
    predictedYield: 'अनुमानित उपज (टन/हेक्टेयर)',
    estimatedProduction: 'कुल अनुमानित उत्पादन (टन)',
    regionalAverage: 'क्षेत्रीय औसत (टन/हेक्टेयर)',
    shapTitle: 'SHAP मॉडल व्याख्या (प्रमुख कारक)',
    downloadPdf: 'पीडीएफ रिपोर्ट डाउनलोड करें',
    loading: 'लोड हो रहा है...',
    noData: 'अभी कोई डेटा नहीं है। शुरू करने के लिए खेत जोड़ें या उपज अनुमान चलाएं।',
  },
};

interface LanguageContextValue {
  lang: SupportedLang;
  setLang: (lang: SupportedLang) => void;
  t: (key: string) => string;
}

const LanguageContext = createContext<LanguageContextValue>({
  lang: 'en',
  setLang: () => {},
  t: (key: string) => key,
});

export const LanguageProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<SupportedLang>(
    () => (localStorage.getItem('agri_lang') as SupportedLang) || 'en'
  );

  const setLang = (next: SupportedLang) => {
    localStorage.setItem('agri_lang', next);
    setLangState(next);
  };

  const t = (key: string) => TRANSLATIONS[lang][key] || TRANSLATIONS.en[key] || key;

  return (
    <LanguageContext.Provider value={{ lang, setLang, t }}>
      {children}
    </LanguageContext.Provider>
  );
};

export const useLanguage = () => useContext(LanguageContext);
