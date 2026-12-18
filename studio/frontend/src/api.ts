export interface LanguageItem {
  code: string;
  name: string;
  sample: string;
}

export interface VoiceItem {
  id: string;
  name: string;
  lang?: string;
  gender?: string;
  style?: string;
}

export interface EngineItem {
  id: string;
  name: string;
  category: 'local' | 'free-cloud' | 'cloud';
  cloning: boolean;
  languages: string[];
  voices?: VoiceItem[];
  tags?: string[];
  note: string;
}

export interface STTEngineItem {
  id: string;
  name: string;
  languages: string[];
}

export interface CatalogResponse {
  languages: LanguageItem[];
  tts_engines: EngineItem[];
  stt_engines: STTEngineItem[];
  fx_presets: { id: string; name: string }[];
  turbo_tags: string[];
  kokoro_voices: VoiceItem[];
  edge_voices: VoiceItem[];
  gemini_voices: VoiceItem[];
  qwen_speakers: VoiceItem[];
}

export interface SavedVoice {
  id: string;
  name: string;
  language: string;
  reference_text: string;
  filename: string;
  audio_url: string;
  duration: number;
  created_at: string;
}

export interface HistoryItem {
  id: string;
  type: string;
  engine: string;
  language: string;
  voice: string;
  text: string;
  filename: string;
  audio_url: string;
  duration: number;
  created_at: string;
}

export interface HealthInfo {
  status: string;
  accelerator?: {
    chip: string;
    apple_silicon: boolean;
    mlx_available: boolean;
    mps_available: boolean;
    active_backend: string;
  };
  loaded_chatterbox: string[];
  voicebox: { running: boolean; url: string };
  keys: {
    groq_configured: boolean;
    gemini_configured: boolean;
    hf_configured: boolean;
    groq_masked: string;
    gemini_masked: string;
  };
}

async function reqJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      detail = data.detail || JSON.stringify(data);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => reqJson<HealthInfo>('/api/health'),
  catalog: () => reqJson<CatalogResponse>('/api/catalog'),
  history: () => reqJson<{ items: HistoryItem[] }>('/api/history'),
  deleteHistory: (id: string) => reqJson<{ items: HistoryItem[] }>(`/api/history/${id}`, { method: 'DELETE' }),
  voices: () => reqJson<{ voices: SavedVoice[] }>('/api/voices'),
  createVoice: (form: FormData) => reqJson<SavedVoice>('/api/voices', { method: 'POST', body: form }),
  deleteVoice: (id: string) => reqJson<{ deleted: string }>(`/api/voices/${id}`, { method: 'DELETE' }),
  generateTTS: (payload: Record<string, unknown>) =>
    reqJson<HistoryItem>('/api/tts/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  promptToSpeech: (payload: Record<string, unknown>) =>
    reqJson<{ script: string; audio: HistoryItem | null }>('/api/prompt-to-speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  voiceConversion: (form: FormData) => reqJson<HistoryItem>('/api/voice-conversion', { method: 'POST', body: form }),
  transcribe: (form: FormData) =>
    reqJson<{
      text: string;
      language: string;
      duration?: number;
      segments: { start: number; end: number; text: string }[];
      srt: string;
      vtt: string;
      engine: string;
    }>('/api/stt/transcribe', { method: 'POST', body: form }),
  renderStory: (payload: Record<string, unknown>) =>
    reqJson<HistoryItem>('/api/story/render', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  applyEffects: (form: FormData) => reqJson<HistoryItem>('/api/audio/effects', { method: 'POST', body: form }),
  getSettings: () =>
    reqJson<{
      groq_configured: boolean;
      gemini_configured: boolean;
      hf_configured: boolean;
      groq_masked: string;
      gemini_masked: string;
      hf_masked: string;
    }>('/api/settings'),
  saveSettings: (payload: Record<string, unknown>) =>
    reqJson('/api/settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  testKeys: () => reqJson<Record<string, { ok: boolean; error?: string; models_count?: number; reply?: string }>>('/api/settings/test', { method: 'POST' }),
  voiceboxStatus: () => reqJson<{ running: boolean; url: string }>('/api/voicebox/status'),
  voiceboxStart: () => reqJson('/api/voicebox/start', { method: 'POST' }),
  voiceboxStop: () => reqJson('/api/voicebox/stop', { method: 'POST' }),
  openOutputsFolder: () => reqJson<{ opened: boolean; path: string }>('/api/files/open-outputs', { method: 'POST' }),
};
