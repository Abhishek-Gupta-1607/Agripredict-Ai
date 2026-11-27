import React, { useState } from 'react';
import { Bot, Send } from 'lucide-react';
import { useLanguage } from '../hooks/useLanguage';
import { advisoryApi } from '../services/api';

interface ChatMessage {
  role: 'user' | 'assistant';
  text: string;
  sources?: string[];
  status?: string;
}

export const AssistantPage: React.FC = () => {
  const { t } = useLanguage();
  const [question, setQuestion] = useState('');
  const [crop, setCrop] = useState('Wheat');
  const [season, setSeason] = useState('Rabi');
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      role: 'assistant',
      text: 'Ask me any farming question! Answers are retrieved directly from verified PAU Kharif 2026 & PAU Rabi 2025-26 manuals with page citations.',
    },
  ]);
  const [loading, setLoading] = useState(false);

  const handleSend = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    const q = question.trim();
    setMessages((prev) => [...prev, { role: 'user', text: q }]);
    setQuestion('');
    setLoading(true);
    try {
      const res = await advisoryApi.chat({
        question: q,
        crop: crop || undefined,
        season: season || undefined,
      });
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: res.answer,
          sources: res.sources,
          status: res.evidence_status,
        },
      ]);
    } catch {
      setMessages((prev) => [
        ...prev,
        { role: 'assistant', text: 'Unable to retrieve answer right now. Please retry.' },
      ]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4 max-w-4xl">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-bold text-slate-900 flex items-center gap-2">
          <Bot className="w-6 h-6 text-agri-700" /> {t('assistant')}
        </h1>
        <div className="flex gap-2">
          <select value={crop} onChange={(e) => setCrop(e.target.value)} className="px-3 py-1.5 border rounded-lg text-sm bg-white">
            <option value="">All Crops</option>
            {['Wheat', 'Rice', 'Maize', 'Cotton', 'Sugarcane', 'Mustard', 'Chickpea'].map((c) => (
              <option key={c} value={c}>{c}</option>
            ))}
          </select>
          <select value={season} onChange={(e) => setSeason(e.target.value)} className="px-3 py-1.5 border rounded-lg text-sm bg-white">
            <option value="">All Seasons</option>
            <option value="Rabi">Rabi</option>
            <option value="Kharif">Kharif</option>
          </select>
        </div>
      </div>

      <div className="bg-white rounded-xl border border-slate-200 p-4 h-[460px] flex flex-col">
        <div className="flex-1 overflow-y-auto space-y-4 pr-2">
          {messages.map((m, idx) => (
            <div key={idx} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
              <div
                className={`max-w-[85%] p-3.5 rounded-2xl text-sm whitespace-pre-wrap ${
                  m.role === 'user'
                    ? 'bg-agri-700 text-white'
                    : 'bg-slate-100 text-slate-800'
                }`}
              >
                <p>{m.text}</p>
                {m.sources && m.sources.length > 0 && (
                  <div className="mt-2 pt-2 border-t border-slate-200 text-xs text-slate-600">
                    <span className="font-semibold">Sources: </span>
                    {m.sources.join(' | ')}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <form onSubmit={handleSend} className="mt-4 flex gap-2">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="e.g., How should urea be applied in wheat at first and second irrigation?"
            className="flex-1 px-4 py-2.5 border rounded-xl text-sm outline-none focus:ring-2 focus:ring-agri-500"
          />
          <button
            type="submit"
            disabled={loading}
            className="px-4 py-2.5 rounded-xl bg-agri-700 text-white font-semibold text-sm inline-flex items-center gap-1.5 hover:bg-agri-800 disabled:opacity-60"
          >
            <Send className="w-4 h-4" /> Ask
          </button>
        </form>
      </div>
    </div>
  );
};
