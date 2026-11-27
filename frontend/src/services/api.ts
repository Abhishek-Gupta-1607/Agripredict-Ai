import axios from 'axios';
import type {
  AdvisoryApiResponse,
  AuthResponse,
  CropInfo,
  CropRecommendationApiResponse,
  Farm,
  LocationItem,
  PredictionHistoryItem,
  User,
  YieldPredictionApiResponse,
} from '../types/api';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || '/api/v1';

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

apiClient.interceptors.request.use((config) => {
  const token = localStorage.getItem('agri_token');
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export const authApi = {
  register: async (payload: {
    full_name: string;
    email: string;
    password: string;
    preferred_language: string;
  }): Promise<AuthResponse> => (await apiClient.post('/auth/register', payload)).data,

  login: async (payload: { email: string; password: string }): Promise<AuthResponse> =>
    (await apiClient.post('/auth/login', payload)).data,

  me: async (): Promise<User> => (await apiClient.get('/auth/me')).data,
};

export const farmApi = {
  list: async (): Promise<Farm[]> => (await apiClient.get('/farms')).data,
  get: async (id: string): Promise<Farm> => (await apiClient.get(`/farms/${id}`)).data,
  create: async (payload: Record<string, unknown>): Promise<Farm> =>
    (await apiClient.post('/farms', payload)).data,
  update: async (id: string, payload: Record<string, unknown>): Promise<Farm> =>
    (await apiClient.put(`/farms/${id}`, payload)).data,
  crops: async (): Promise<CropInfo[]> => (await apiClient.get('/crops')).data,
  locations: async (state?: string): Promise<LocationItem[]> =>
    (await apiClient.get('/locations', { params: state ? { state } : {} })).data,
};

export const predictionApi = {
  predictYield: async (payload: Record<string, unknown>): Promise<YieldPredictionApiResponse> =>
    (await apiClient.post('/predictions/yield', payload)).data,

  history: async (): Promise<PredictionHistoryItem[]> =>
    (await apiClient.get('/predictions/history')).data,

  detail: async (id: string): Promise<Record<string, unknown>> =>
    (await apiClient.get(`/predictions/${id}`)).data,

  recommendCrop: async (payload: Record<string, unknown>): Promise<CropRecommendationApiResponse> =>
    (await apiClient.post('/recommendations/crop', payload)).data,

  downloadReportPdf: async (predictionId: string): Promise<Blob> => {
    const res = await apiClient.get(`/reports/${predictionId}`, { responseType: 'blob' });
    return res.data;
  },

  recordHarvest: async (payload: Record<string, unknown>): Promise<Record<string, unknown>> =>
    (await apiClient.post('/harvests', payload)).data,
};

export const advisoryApi = {
  generate: async (payload: Record<string, unknown>): Promise<AdvisoryApiResponse> =>
    (await apiClient.post('/advisories/generate', payload)).data,

  history: async (): Promise<Array<Record<string, unknown>>> =>
    (await apiClient.get('/advisories/history')).data,

  chat: async (payload: {
    question: string;
    crop?: string;
    season?: string;
    top_k?: number;
  }): Promise<{
    answer: string;
    sources: string[];
    evidence_status: string;
    provider: string;
    retrieved_chunks: Array<{
      document_title: string;
      page_number: number;
      crop: string;
      similarity_score: number;
      excerpt: string;
    }>;
  }> => (await apiClient.post('/assistant/chat', payload)).data,

  weather: async (
    district: string,
    params: { crop?: string; temp_c?: number; humidity_pct?: number; rainfall_mm_24h?: number }
  ): Promise<Record<string, unknown>> =>
    (await apiClient.get(`/weather/${encodeURIComponent(district)}`, { params })).data,
};
