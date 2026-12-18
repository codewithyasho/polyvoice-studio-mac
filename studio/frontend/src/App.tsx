import React, { useEffect, useMemo, useState } from 'react';
import {
  AudioLines,
  Bot,
  CheckCircle2,
  Copy,
  Download,
  ExternalLink,
  FileAudio,
  FolderOpen,
  KeyRound,
  Layers,
  Loader2,
  Mic,
  Play,
  Plus,
  RefreshCw,
  Server,
  Sliders,
  Sparkles,
  Trash2,
  Upload,
  Volume2,
  Wand2,
} from 'lucide-react';
import { api, type CatalogResponse, type HealthInfo, type HistoryItem, type SavedVoice } from './api';
import { MicRecorder } from './components/MicRecorder';

type TabId = 'tts' | 'prompt' | 'cloning' | 'vc' | 'stt' | 'story' | 'fx' | 'settings';

const NAV_ITEMS: { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'tts', label: 'Text to Speech', icon: Volume2 },
  { id: 'prompt', label: 'Prompt to Speech', icon: Sparkles },
  { id: 'cloning', label: 'Voice Cloning', icon: Mic },
  { id: 'vc', label: 'Voice Conversion', icon: RefreshCw },
  { id: 'stt', label: 'Speech to Text', icon: FileAudio },
  { id: 'story', label: 'Multi-Speaker Story', icon: Layers },
  { id: 'fx', label: 'Audio FX & Master', icon: Sliders },
  { id: 'settings', label: 'API Keys & Voicebox', icon: KeyRound },
];

const QUICK_SAMPLES: Record<string, string> = {
  en: 'Welcome to PolyVoice Studio! Every local and cloud voice model—Chatterbox V3, Kokoro, Gemini, and Groq—is ready to speak.',
  hi: 'नमस्ते! पॉलीवॉइस स्टूडियो में आपका स्वागत है। यहाँ आप लोकल और क्लाउड दोनों से शानदार आवाज़ें बना सकते हैं।',
  mr: 'नमस्कार! पॉलीव्हॉइस स्टुडिओमध्ये तुमचे मनापासून स्वागत आहे. आज आपण मराठी, हिंदी आणि इंग्रजीमध्ये सुंदर आवाज तयार करूया.',
};

interface StoryRow {
  id: string;
  speaker: string;
  engine: string;
  language: string;
  voice: string;
  voice_profile_id: string;
  text: string;
}

export default function App() {
  const [tab, setTab] = useState<TabId>('tts');
  const [catalog, setCatalog] = useState<CatalogResponse | null>(null);
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [voices, setVoices] = useState<SavedVoice[]>([]);
  const [activeAudio, setActiveAudio] = useState<HistoryItem | null>(null);
  const [toast, setToast] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  // --- TTS Tab state ---
  const [ttsEngine, setTtsEngine] = useState('edge-tts');
  const [ttsLang, setTtsLang] = useState('mr');
  const [ttsVoice, setTtsVoice] = useState('mr-IN-AarohiNeural');
  const [ttsCloneId, setTtsCloneId] = useState('');
  const [ttsText, setTtsText] = useState(QUICK_SAMPLES.mr);
  const [ttsStylePrompt, setTtsStylePrompt] = useState('');
  const [ttsExaggeration, setTtsExaggeration] = useState(0.5);
  const [ttsCfg, setTtsCfg] = useState(0.5);
  const [ttsTemp, setTtsTemp] = useState(0.8);
  const [ttsSpeed, setTtsSpeed] = useState(1.0);
  const [ttsPitch, setTtsPitch] = useState(0.0);
  const [ttsFx, setTtsFx] = useState('none');
  const [ttsNormalize, setTtsNormalize] = useState(true);
  const [ttsFormat, setTtsFormat] = useState('wav');
  const [ttsBusy, setTtsBusy] = useState(false);

  // --- Prompt-to-Speech Tab state ---
  const [pPrompt, setPPrompt] = useState(
    'Create a warm 20-second Marathi podcast introduction welcoming listeners to a tech show about AI.',
  );
  const [pProvider, setPProvider] = useState('gemini');
  const [pTtsEngine, setPTtsEngine] = useState('gemini-flash-tts');
  const [pLang, setPLang] = useState('mr');
  const [pTone, setPTone] = useState('warm, friendly, energetic radio host');
  const [pVoice, setPVoice] = useState('Kore');
  const [pVoice2, setPVoice2] = useState('Puck');
  const [pMulti, setPMulti] = useState(false);
  const [pVoiceDesc, setPVoiceDesc] = useState('');
  const [pScriptOut, setPScriptOut] = useState('');
  const [pBusy, setPBusy] = useState(false);

  // --- Cloning Tab state ---
  const [cloneName, setCloneName] = useState('');
  const [cloneLang, setCloneLang] = useState('en');
  const [cloneRefText, setCloneRefText] = useState('');
  const [cloneFile, setCloneFile] = useState<File | null>(null);
  const [cloneBusy, setCloneBusy] = useState(false);

  // --- Voice Conversion Tab state ---
  const [vcSourceFile, setVcSourceFile] = useState<File | null>(null);
  const [vcTargetVoiceId, setVcTargetVoiceId] = useState('');
  const [vcTargetFile, setVcTargetFile] = useState<File | null>(null);
  const [vcBusy, setVcBusy] = useState(false);

  // --- STT Tab state ---
  const [sttFile, setSttFile] = useState<File | null>(null);
  const [sttEngine, setSttEngine] = useState('whisper-base');
  const [sttLang, setSttLang] = useState('auto');
  const [sttWordTs, setSttWordTs] = useState(false);
  const [sttGeminiMode, setSttGeminiMode] = useState('transcribe');
  const [sttTargetLang, setSttTargetLang] = useState('English');
  const [sttResult, setSttResult] = useState<{
    text: string;
    language: string;
    duration?: number;
    segments: { start: number; end: number; text: string }[];
    srt: string;
    vtt: string;
    engine: string;
  } | null>(null);
  const [sttBusy, setSttBusy] = useState(false);

  // --- Story Tab state ---
  const [storyTitle, setStoryTitle] = useState('Multilingual Demo Podcast');
  const [storyGap, setStoryGap] = useState(350);
  const [storyRows, setStoryRows] = useState<StoryRow[]>([
    {
      id: '1',
      speaker: 'Aarohi (Marathi)',
      engine: 'edge-tts',
      language: 'mr',
      voice: 'mr-IN-AarohiNeural',
      voice_profile_id: '',
      text: 'नमस्कार मित्रांनो! आज आपण तीन भाषांमध्ये आवाज निर्मिती पाहणार आहोत.',
    },
    {
      id: '2',
      speaker: 'Madhur (Hindi)',
      engine: 'edge-tts',
      language: 'hi',
      voice: 'hi-IN-MadhurNeural',
      voice_profile_id: '',
      text: 'बिल्कुल सही! हिंदी और मराठी दोनों भाषाएं अब एक ही स्टूडियो में उपलब्ध हैं।',
    },
    {
      id: '3',
      speaker: 'Heart (English Local)',
      engine: 'kokoro',
      language: 'en',
      voice: 'af_heart',
      voice_profile_id: '',
      text: 'And local English synthesis with Kokoro and Chatterbox works offline too!',
    },
  ]);
  const [storyBusy, setStoryBusy] = useState(false);

  // --- FX Tab state ---
  const [fxFile, setFxFile] = useState<File | null>(null);
  const [fxSpeed, setFxSpeed] = useState(1.0);
  const [fxPitch, setFxPitch] = useState(0.0);
  const [fxPreset, setFxPreset] = useState('warm_podcast');
  const [fxNorm, setFxNorm] = useState(true);
  const [fxTrim, setFxTrim] = useState(false);
  const [fxFormat, setFxFormat] = useState('wav');
  const [fxBusy, setFxBusy] = useState(false);

  // --- Settings Tab state ---
  const [groqKeyInput, setGroqKeyInput] = useState('');
  const [geminiKeyInput, setGeminiKeyInput] = useState('');
  const [hfKeyInput, setHfKeyInput] = useState('');
  const [keyTestResult, setKeyTestResult] = useState<Record<string, { ok: boolean; error?: string; models_count?: number; reply?: string }> | null>(null);
  const [settingsBusy, setSettingsBusy] = useState(false);

  const notify = (type: 'ok' | 'err', text: string) => {
    setToast({ type, text });
    window.setTimeout(() => setToast(null), 5000);
  };

  const refreshAll = async () => {
    try {
      const [cat, hl, hist, vc] = await Promise.all([
        api.catalog(),
        api.health(),
        api.history(),
        api.voices(),
      ]);
      setCatalog(cat);
      setHealth(hl);
      setHistory(hist.items);
      setVoices(vc.voices);
      if (hist.items.length > 0 && !activeAudio) {
        setActiveAudio(hist.items[0]);
      }
    } catch (err) {
      notify('err', (err as Error).message);
    }
  };

  useEffect(() => {
    refreshAll();
  }, []);

  const currentEngineMeta = useMemo(
    () => catalog?.tts_engines.find((e) => e.id === ttsEngine),
    [catalog, ttsEngine],
  );

  // Auto-pick sensible default voice when switching TTS engine or language
  useEffect(() => {
    if (!currentEngineMeta?.voices?.length) return;
    const matching = currentEngineMeta.voices.filter((v) => !v.lang || v.lang === ttsLang);
    const pool = matching.length > 0 ? matching : currentEngineMeta.voices;
    if (!pool.some((v) => v.id === ttsVoice)) {
      setTtsVoice(pool[0].id);
    }
  }, [ttsEngine, ttsLang, currentEngineMeta]);

  const handleLangQuickPick = (code: string) => {
    setTtsLang(code);
    if (QUICK_SAMPLES[code]) setTtsText(QUICK_SAMPLES[code]);
  };

  const handleGenerateTTS = async (e: React.FormEvent) => {
    e.preventDefault();
    setTtsBusy(true);
    try {
      const res = await api.generateTTS({
        text: ttsText,
        engine: ttsEngine,
        language: ttsLang,
        voice: ttsVoice,
        voice_profile_id: ttsCloneId || null,
        style_prompt: ttsStylePrompt,
        exaggeration: ttsExaggeration,
        cfg_weight: ttsCfg,
        temperature: ttsTemp,
        speed: ttsSpeed,
        pitch_semitones: ttsPitch,
        fx_preset: ttsFx,
        normalize_lufs: ttsNormalize,
        output_format: ttsFormat,
      });
      setActiveAudio(res);
      setHistory((prev) => [res, ...prev]);
      notify('ok', `Generated audio (${res.duration}s) with ${res.engine}`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setTtsBusy(false);
    }
  };

  const handlePromptToSpeech = async (e: React.FormEvent) => {
    e.preventDefault();
    setPBusy(true);
    try {
      const res = await api.promptToSpeech({
        prompt: pPrompt,
        script_provider: pProvider,
        tts_engine: pTtsEngine,
        language: pLang,
        tone: pTone,
        voice: pVoice,
        speaker2_voice: pVoice2,
        multi_speaker: pMulti,
        voice_description: pVoiceDesc,
        generate_audio: true,
      });
      setPScriptOut(res.script);
      if (res.audio) {
        setActiveAudio(res.audio);
        setHistory((prev) => [res.audio!, ...prev]);
        notify('ok', `Prompt-to-Speech ready (${res.audio.duration}s)`);
      }
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setPBusy(false);
    }
  };

  const handleCreateVoice = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!cloneFile) {
      notify('err', 'Please record or upload a 3-15 second reference audio clip.');
      return;
    }
    setCloneBusy(true);
    try {
      const fd = new FormData();
      fd.append('name', cloneName || 'My Cloned Voice');
      fd.append('language', cloneLang);
      fd.append('reference_text', cloneRefText);
      fd.append('file', cloneFile);
      const created = await api.createVoice(fd);
      setVoices((prev) => [created, ...prev]);
      setTtsCloneId(created.id);
      setCloneName('');
      setCloneRefText('');
      setCloneFile(null);
      notify('ok', `Saved voice profile "${created.name}" (${created.duration}s)`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setCloneBusy(false);
    }
  };

  const handleVoiceConversion = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!vcSourceFile) {
      notify('err', 'Upload or record a source audio file first.');
      return;
    }
    setVcBusy(true);
    try {
      const fd = new FormData();
      fd.append('source_file', vcSourceFile);
      if (vcTargetVoiceId) fd.append('target_voice_id', vcTargetVoiceId);
      if (vcTargetFile) fd.append('target_file', vcTargetFile);
      const res = await api.voiceConversion(fd);
      setActiveAudio(res);
      setHistory((prev) => [res, ...prev]);
      notify('ok', `Voice conversion complete (${res.duration}s)`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setVcBusy(false);
    }
  };

  const handleTranscribe = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!sttFile) {
      notify('err', 'Upload or record audio/video to transcribe.');
      return;
    }
    setSttBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', sttFile);
      fd.append('engine', sttEngine);
      fd.append('language', sttLang);
      fd.append('word_timestamps', String(sttWordTs));
      fd.append('gemini_mode', sttGeminiMode);
      fd.append('target_language', sttTargetLang);
      const res = await api.transcribe(fd);
      setSttResult(res);
      notify('ok', `Transcribed via ${res.engine}`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setSttBusy(false);
    }
  };

  const handleRenderStory = async () => {
    setStoryBusy(true);
    try {
      const res = await api.renderStory({
        title: storyTitle,
        lines: storyRows.map((r) => ({
          speaker: r.speaker,
          engine: r.engine,
          language: r.language,
          voice: r.voice,
          voice_profile_id: r.voice_profile_id || null,
          text: r.text,
        })),
        gap_ms: storyGap,
        normalize_lufs: true,
        output_format: 'wav',
      });
      setActiveAudio(res);
      setHistory((prev) => [res, ...prev]);
      notify('ok', `Rendered multi-speaker story (${res.duration}s)`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setStoryBusy(false);
    }
  };

  const handleApplyFx = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!fxFile) {
      notify('err', 'Select or record an audio file to process.');
      return;
    }
    setFxBusy(true);
    try {
      const fd = new FormData();
      fd.append('file', fxFile);
      fd.append('speed', String(fxSpeed));
      fd.append('pitch_semitones', String(fxPitch));
      fd.append('preset', fxPreset);
      fd.append('normalize_lufs', String(fxNorm));
      fd.append('trim_silence', String(fxTrim));
      fd.append('output_format', fxFormat);
      const res = await api.applyEffects(fd);
      setActiveAudio(res);
      setHistory((prev) => [res, ...prev]);
      notify('ok', `Mastered audio (${res.duration}s)`);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setFxBusy(false);
    }
  };

  const handleSaveSettings = async (e: React.FormEvent) => {
    e.preventDefault();
    setSettingsBusy(true);
    try {
      const payload: Record<string, string> = {};
      if (groqKeyInput.trim()) payload.groq_api_key = groqKeyInput.trim();
      if (geminiKeyInput.trim()) payload.gemini_api_key = geminiKeyInput.trim();
      if (hfKeyInput.trim()) payload.hf_token = hfKeyInput.trim();
      await api.saveSettings(payload);
      setGroqKeyInput('');
      setGeminiKeyInput('');
      setHfKeyInput('');
      const hl = await api.health();
      setHealth(hl);
      notify('ok', 'API keys saved locally.');
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setSettingsBusy(false);
    }
  };

  const handleTestKeys = async () => {
    setSettingsBusy(true);
    try {
      const res = await api.testKeys();
      setKeyTestResult(res);
    } catch (err) {
      notify('err', (err as Error).message);
    } finally {
      setSettingsBusy(false);
    }
  };

  const downloadText = (content: string, filename: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleSaveAudio = async (item: HistoryItem) => {
    try {
      const w = window as unknown as {
        pywebview?: {
          api?: {
            save_audio_as?: (filename: string, suggested?: string) => Promise<{ saved: boolean; path?: string; cancelled?: boolean; error?: string }>;
            open_outputs_folder?: () => Promise<{ opened: boolean; path?: string }>;
          };
        };
        showSaveFilePicker?: (opts: {
          suggestedName?: string;
          types?: { description: string; accept: Record<string, string[]> }[];
        }) => Promise<{
          createWritable: () => Promise<{ write: (data: Blob) => Promise<void>; close: () => Promise<void> }>;
        }>;
      };

      if (w.pywebview?.api?.save_audio_as) {
        const res = await w.pywebview.api.save_audio_as(item.filename, item.filename);
        if (res.cancelled) return;
        if (!res.saved) throw new Error(res.error || 'Could not save audio file.');
        notify('ok', `Saved to ${res.path}`);
        return;
      }

      const sep = item.audio_url.includes('?') ? '&' : '?';
      const resp = await fetch(`${item.audio_url}${sep}download=1`);
      if (!resp.ok) throw new Error('Failed to fetch audio file for saving.');
      const blob = await resp.blob();

      if (w.showSaveFilePicker) {
        try {
          const ext = item.filename.split('.').pop()?.toLowerCase() || 'wav';
          const handle = await w.showSaveFilePicker({
            suggestedName: item.filename,
            types: [{ description: 'Audio File', accept: { 'audio/*': [`.${ext}`] } }],
          });
          const writable = await handle.createWritable();
          await writable.write(blob);
          await writable.close();
          notify('ok', `Saved ${item.filename}`);
          return;
        } catch (err) {
          if ((err as Error).name === 'AbortError') return;
        }
      }

      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = item.filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      notify('ok', `Downloaded ${item.filename}`);
    } catch (err) {
      notify('err', (err as Error).message);
    }
  };

  const handleOpenOutputsFolder = async () => {
    try {
      const w = window as unknown as {
        pywebview?: { api?: { open_outputs_folder?: () => Promise<{ opened: boolean; path?: string }> } };
      };
      if (w.pywebview?.api?.open_outputs_folder) {
        await w.pywebview.api.open_outputs_folder();
      } else {
        await api.openOutputsFolder();
      }
    } catch (err) {
      notify('err', (err as Error).message);
    }
  };

  return (
    <div className="flex h-screen overflow-hidden bg-slate-950 text-slate-100">
      {/* Left Sidebar */}
      <aside className="flex w-64 shrink-0 flex-col border-r border-slate-800/80 bg-slate-900/60">
        <div className="flex items-center gap-3 border-b border-slate-800/80 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-500/20">
            <AudioLines className="h-5 w-5 text-white" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-tight text-white">PolyVoice Studio</h1>
            <p className="text-[11px] text-slate-400">Local + Groq + Gemini AI</p>
          </div>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-left text-sm font-medium transition ${
                  active
                    ? 'bg-indigo-600/20 text-indigo-300 border border-indigo-500/30'
                    : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200 border border-transparent'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Status Footer */}
        <div className="border-t border-slate-800/80 p-3 text-xs space-y-1.5">
          {health?.accelerator && (
            <div className="flex items-center justify-between text-slate-400">
              <span>Compute</span>
              <span className={health.accelerator.mlx_available || health.accelerator.mps_available ? 'text-indigo-300 font-medium' : 'text-slate-300'}>
                {health.accelerator.active_backend}
              </span>
            </div>
          )}
          <div className="flex items-center justify-between text-slate-400">
            <span>Gemini API</span>
            <span className={health?.keys.gemini_configured ? 'text-emerald-400' : 'text-amber-400'}>
              {health?.keys.gemini_configured ? 'Connected' : 'Not Set'}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Groq API</span>
            <span className={health?.keys.groq_configured ? 'text-emerald-400' : 'text-amber-400'}>
              {health?.keys.groq_configured ? 'Connected' : 'Not Set'}
            </span>
          </div>
          <div className="flex items-center justify-between text-slate-400">
            <span>Voicebox Server</span>
            <span className={health?.voicebox.running ? 'text-emerald-400' : 'text-slate-500'}>
              {health?.voicebox.running ? 'Running :17493' : 'Stopped'}
            </span>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="flex flex-1 flex-col overflow-hidden">
        {/* Top Active Player & Toast Bar */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800/80 bg-slate-900/40 px-6 py-3">
          <div className="flex items-center gap-3 min-w-0 flex-1">
            {activeAudio ? (
              <>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-500/15 px-2.5 py-1 text-xs font-medium text-indigo-300 border border-indigo-500/30">
                  <Play className="h-3 w-3" /> {activeAudio.engine}
                </span>
                <audio key={activeAudio.audio_url} controls src={activeAudio.audio_url} className="h-9 max-w-md flex-1" />
                <button
                  type="button"
                  onClick={() => handleSaveAudio(activeAudio)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500 shadow-sm"
                >
                  <Download className="h-3.5 w-3.5" /> Save As...
                </button>
                <button
                  type="button"
                  onClick={handleOpenOutputsFolder}
                  title="Open Outputs Folder"
                  className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 border border-slate-700"
                >
                  <FolderOpen className="h-3.5 w-3.5" /> Folder
                </button>
              </>
            ) : (
              <span className="text-xs text-slate-400">
                Select an engine and generate audio — your player & downloads appear right here.
              </span>
            )}
          </div>

          {toast && (
            <div
              className={`rounded-lg px-3.5 py-1.5 text-xs font-medium border ${
                toast.type === 'ok'
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30'
                  : 'bg-rose-500/15 text-rose-300 border-rose-500/30'
              }`}
            >
              {toast.text}
            </div>
          )}
        </header>

        {/* Workspace Grid: Active Studio + History Drawer */}
        <div className="flex flex-1 overflow-hidden">
          <div className="flex-1 overflow-y-auto p-6">
            {/* TAB 1: TEXT TO SPEECH */}
            {tab === 'tts' && (
              <form onSubmit={handleGenerateTTS} className="mx-auto max-w-4xl space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-white">Multilingual Text-to-Speech Studio</h2>
                    <p className="text-xs text-slate-400">
                      Chatterbox V3/V2/Turbo, Meta MMS-TTS (Offline Marathi/Hindi), Kokoro-82M, Qwen3-TTS, Edge Neural, Gemini & Groq.
                    </p>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {[
                      { code: 'en', label: 'English' },
                      { code: 'hi', label: 'हिन्दी Hindi' },
                      { code: 'mr', label: 'मराठी Marathi' },
                    ].map((l) => (
                      <button
                        key={l.code}
                        type="button"
                        onClick={() => handleLangQuickPick(l.code)}
                        className={`rounded-lg px-3 py-1.5 text-xs font-medium transition border ${
                          ttsLang === l.code
                            ? 'bg-indigo-600 text-white border-indigo-500'
                            : 'bg-slate-900 text-slate-300 border-slate-700 hover:bg-slate-800'
                        }`}
                      >
                        {l.label}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">TTS Engine</label>
                    <select
                      value={ttsEngine}
                      onChange={(e) => setTtsEngine(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
                    >
                      {catalog?.tts_engines.map((eng) => (
                        <option key={eng.id} value={eng.id}>
                          [{eng.category.toUpperCase()}] {eng.name}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Language</label>
                    <select
                      value={ttsLang}
                      onChange={(e) => setTtsLang(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
                    >
                      {catalog?.languages.map((l) => (
                        <option key={l.code} value={l.code}>
                          {l.name} ({l.code})
                        </option>
                      ))}
                    </select>
                  </div>
                </div>

                {currentEngineMeta && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/60 px-4 py-2.5 text-xs text-slate-300">
                    <span className="font-semibold text-indigo-300">{currentEngineMeta.name}:</span>{' '}
                    {currentEngineMeta.note}
                  </div>
                )}

                <div className="grid gap-4 md:grid-cols-2">
                  {currentEngineMeta?.voices && currentEngineMeta.voices.length > 0 && (
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">Speaker / Voice</label>
                      <select
                        value={ttsVoice}
                        onChange={(e) => setTtsVoice(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
                      >
                        {currentEngineMeta.voices
                          .filter((v) => !v.lang || v.lang === ttsLang || currentEngineMeta.id.startsWith('gemini'))
                          .map((v) => (
                            <option key={v.id} value={v.id}>
                              {v.name}
                            </option>
                          ))}
                      </select>
                    </div>
                  )}

                  {currentEngineMeta?.cloning && (
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">
                        Cloned Voice Profile (Optional)
                      </label>
                      <select
                        value={ttsCloneId}
                        onChange={(e) => setTtsCloneId(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white focus:border-indigo-500 focus:outline-none"
                      >
                        <option value="">Built-in Default Voice</option>
                        {voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name} ({v.language}, {v.duration}s)
                          </option>
                        ))}
                      </select>
                    </div>
                  )}

                  {(ttsEngine.startsWith('gemini') || ttsEngine.startsWith('qwen')) && (
                    <div className="md:col-span-2">
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">
                        Voice Style / Acting Direction Prompt
                      </label>
                      <input
                        type="text"
                        value={ttsStylePrompt}
                        onChange={(e) => setTtsStylePrompt(e.target.value)}
                        placeholder="e.g., Speak warmly like a cheerful Marathi storyteller with gentle pacing..."
                        className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                  )}
                </div>

                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <label className="text-xs font-medium text-slate-300">Script / Text to Speak</label>
                    {ttsEngine === 'chatterbox-turbo' && catalog?.turbo_tags && (
                      <div className="flex flex-wrap gap-1">
                        {catalog.turbo_tags.map((tag) => (
                          <button
                            key={tag}
                            type="button"
                            onClick={() => setTtsText((t) => `${t} ${tag}`)}
                            className="rounded bg-slate-800 px-1.5 py-0.5 text-[11px] text-indigo-300 hover:bg-slate-700"
                          >
                            {tag}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                  <textarea
                    rows={5}
                    value={ttsText}
                    onChange={(e) => setTtsText(e.target.value)}
                    placeholder="Type or paste English, Hindi (हिन्दी), or Marathi (मराठी) text..."
                    className="w-full rounded-xl border border-slate-700 bg-slate-900 p-3.5 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                  />
                </div>

                {/* Controls Grid */}
                <div className="grid gap-4 rounded-xl border border-slate-800 bg-slate-900/50 p-4 md:grid-cols-4">
                  <div>
                    <label className="mb-1 block text-xs text-slate-400">Speed ({ttsSpeed.toFixed(2)}x)</label>
                    <input
                      type="range"
                      min="0.6"
                      max="1.6"
                      step="0.05"
                      value={ttsSpeed}
                      onChange={(e) => setTtsSpeed(parseFloat(e.target.value))}
                      className="w-full accent-indigo-500"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs text-slate-400">Pitch ({ttsPitch > 0 ? `+${ttsPitch}` : ttsPitch} st)</label>
                    <input
                      type="range"
                      min="-6"
                      max="6"
                      step="0.5"
                      value={ttsPitch}
                      onChange={(e) => setTtsPitch(parseFloat(e.target.value))}
                      className="w-full accent-indigo-500"
                    />
                  </div>
                  <div>
                    <label className="mb-1 block text-xs text-slate-400">Studio FX Preset</label>
                    <select
                      value={ttsFx}
                      onChange={(e) => setTtsFx(e.target.value)}
                      className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                    >
                      {catalog?.fx_presets.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1 block text-xs text-slate-400">Format & Mastering</label>
                    <div className="flex items-center gap-2">
                      <select
                        value={ttsFormat}
                        onChange={(e) => setTtsFormat(e.target.value)}
                        className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"
                      >
                        <option value="wav">WAV</option>
                        <option value="mp3">MP3</option>
                        <option value="flac">FLAC</option>
                      </select>
                      <label className="flex items-center gap-1.5 text-xs text-slate-300">
                        <input
                          type="checkbox"
                          checked={ttsNormalize}
                          onChange={(e) => setTtsNormalize(e.target.checked)}
                          className="accent-indigo-500"
                        />
                        -14 LUFS
                      </label>
                    </div>
                  </div>

                  {ttsEngine.startsWith('chatterbox') && (
                    <>
                      <div>
                        <label className="mb-1 block text-xs text-slate-400">Exaggeration ({ttsExaggeration})</label>
                        <input
                          type="range"
                          min="0.2"
                          max="1.5"
                          step="0.05"
                          value={ttsExaggeration}
                          onChange={(e) => setTtsExaggeration(parseFloat(e.target.value))}
                          className="w-full accent-indigo-500"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs text-slate-400">CFG / Pace ({ttsCfg})</label>
                        <input
                          type="range"
                          min="0.2"
                          max="1.0"
                          step="0.05"
                          value={ttsCfg}
                          onChange={(e) => setTtsCfg(parseFloat(e.target.value))}
                          className="w-full accent-indigo-500"
                        />
                      </div>
                      <div>
                        <label className="mb-1 block text-xs text-slate-400">Temperature ({ttsTemp})</label>
                        <input
                          type="range"
                          min="0.3"
                          max="1.2"
                          step="0.05"
                          value={ttsTemp}
                          onChange={(e) => setTtsTemp(parseFloat(e.target.value))}
                          className="w-full accent-indigo-500"
                        />
                      </div>
                    </>
                  )}
                </div>

                <button
                  type="submit"
                  disabled={ttsBusy}
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-6 py-3 text-sm font-semibold text-white shadow-lg shadow-indigo-600/20 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-60"
                >
                  {ttsBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Volume2 className="h-4 w-4" />}
                  {ttsBusy ? 'Synthesizing Audio...' : 'Generate Speech'}
                </button>
              </form>
            )}

            {/* TAB 2: PROMPT TO SPEECH */}
            {tab === 'prompt' && (
              <form onSubmit={handlePromptToSpeech} className="mx-auto max-w-4xl space-y-5">
                <div>
                  <h2 className="text-xl font-semibold text-white">Prompt-to-Speech & AI Script Director</h2>
                  <p className="text-xs text-slate-400">
                    Describe what you want in plain words — Gemini or Groq writes the English, Hindi, or Marathi script and speaks it automatically.
                  </p>
                </div>

                <div className="grid gap-4 md:grid-cols-3">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Script AI Writer</label>
                    <select
                      value={pProvider}
                      onChange={(e) => setPProvider(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    >
                      <option value="gemini">Gemini 2.5 Flash (API)</option>
                      <option value="groq">Groq Llama 3.3 70B (API)</option>
                      <option value="direct">Direct (Use Prompt As-Is)</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Target Language</label>
                    <select
                      value={pLang}
                      onChange={(e) => setPLang(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    >
                      <option value="mr">Marathi (मराठी)</option>
                      <option value="hi">Hindi (हिन्दी)</option>
                      <option value="en">English</option>
                    </select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Voice Synthesis Engine</label>
                    <select
                      value={pTtsEngine}
                      onChange={(e) => setPTtsEngine(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    >
                      <option value="gemini-flash-tts">Gemini 2.5 Flash TTS (MR/HI/EN + Multi-Speaker)</option>
                      <option value="edge-tts">Edge Neural TTS (Free MR/HI/EN)</option>
                      <option value="mms-tts">Local Offline MMS-TTS (MR/HI/EN)</option>
                      <option value="qwen-voice-design">Local Qwen3 VoiceDesign (Prompted Voice)</option>
                      <option value="chatterbox-v3">Local Chatterbox V3 (EN/HI)</option>
                      <option value="groq-orpheus">Groq Orpheus TTS (EN)</option>
                    </select>
                  </div>
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Tone / Emotion / Acting Direction</label>
                    <input
                      type="text"
                      value={pTone}
                      onChange={(e) => setPTone(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    />
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Voice Design Description (for Qwen VoiceDesign / Gemini)
                    </label>
                    <input
                      type="text"
                      value={pVoiceDesc}
                      onChange={(e) => setPVoiceDesc(e.target.value)}
                      placeholder="e.g., Deep confident male narrator, slight smile, crisp studio clarity"
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-4">
                  <label className="flex items-center gap-2 text-xs text-slate-200">
                    <input
                      type="checkbox"
                      checked={pMulti}
                      onChange={(e) => setPMulti(e.target.checked)}
                      className="accent-indigo-500"
                    />
                    Two-Speaker Podcast / Dialogue Mode (Gemini TTS)
                  </label>
                  <div className="flex items-center gap-2">
                    <span className="text-xs text-slate-400">Speaker 1:</span>
                    <select
                      value={pVoice}
                      onChange={(e) => setPVoice(e.target.value)}
                      className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                    >
                      {(pTtsEngine === 'edge-tts' ? catalog?.edge_voices : catalog?.gemini_voices)?.map((v) => (
                        <option key={v.id} value={v.id}>
                          {v.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  {pMulti && (
                    <div className="flex items-center gap-2">
                      <span className="text-xs text-slate-400">Speaker 2:</span>
                      <select
                        value={pVoice2}
                        onChange={(e) => setPVoice2(e.target.value)}
                        className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-white"
                      >
                        {catalog?.gemini_voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                </div>

                <div>
                  <label className="mb-1.5 block text-xs font-medium text-slate-300">Your Idea / Prompt</label>
                  <textarea
                    rows={4}
                    value={pPrompt}
                    onChange={(e) => setPPrompt(e.target.value)}
                    className="w-full rounded-xl border border-slate-700 bg-slate-900 p-3.5 text-sm text-white"
                  />
                </div>

                <button
                  type="submit"
                  disabled={pBusy}
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-fuchsia-600 px-6 py-3 text-sm font-semibold text-white hover:opacity-95 disabled:opacity-60"
                >
                  {pBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Wand2 className="h-4 w-4" />}
                  {pBusy ? 'Writing & Speaking...' : 'Generate Script & Speech'}
                </button>

                {pScriptOut && (
                  <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-xs font-semibold text-indigo-300">Generated Spoken Script</span>
                      <button
                        type="button"
                        onClick={() => navigator.clipboard.writeText(pScriptOut)}
                        className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-white"
                      >
                        <Copy className="h-3.5 w-3.5" /> Copy
                      </button>
                    </div>
                    <p className="whitespace-pre-wrap text-sm text-slate-200">{pScriptOut}</p>
                  </div>
                )}
              </form>
            )}

            {/* TAB 3: VOICE CLONING */}
            {tab === 'cloning' && (
              <div className="mx-auto max-w-4xl space-y-6">
                <div>
                  <h2 className="text-xl font-semibold text-white">Zero-Shot Voice Cloning Library</h2>
                  <p className="text-xs text-slate-400">
                    Record 5–15 seconds on your microphone or upload a clean voice clip. Clone it locally in Chatterbox V3, Chatterbox Turbo, or Voicebox!
                  </p>
                </div>

                <form onSubmit={handleCreateVoice} className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                  <div className="grid gap-4 md:grid-cols-2">
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">Voice Profile Name</label>
                      <input
                        type="text"
                        required
                        value={cloneName}
                        onChange={(e) => setCloneName(e.target.value)}
                        placeholder="e.g., Yashodhan Studio Voice"
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                      />
                    </div>
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">Primary Language</label>
                      <select
                        value={cloneLang}
                        onChange={(e) => setCloneLang(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                      >
                        <option value="en">English</option>
                        <option value="hi">Hindi (हिन्दी)</option>
                        <option value="mr">Marathi (मराठी)</option>
                      </select>
                    </div>
                  </div>

                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">
                      Reference Transcript (Optional, improves Qwen3-TTS cloning)
                    </label>
                    <input
                      type="text"
                      value={cloneRefText}
                      onChange={(e) => setCloneRefText(e.target.value)}
                      placeholder="What is being said in the reference clip..."
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                    />
                  </div>

                  <div className="flex flex-wrap items-center gap-3">
                    <MicRecorder onRecorded={(f) => setCloneFile(f)} label="Record Voice Sample" />
                    <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700">
                      <Upload className="h-3.5 w-3.5 text-indigo-400" />
                      Upload Audio Clip
                      <input
                        type="file"
                        accept="audio/*"
                        className="hidden"
                        onChange={(e) => setCloneFile(e.target.files?.[0] || null)}
                      />
                    </label>
                    {cloneFile && <span className="text-xs text-emerald-400">Selected: {cloneFile.name}</span>}
                  </div>

                  <button
                    type="submit"
                    disabled={cloneBusy}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-60"
                  >
                    {cloneBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Plus className="h-4 w-4" />}
                    Save Voice Profile
                  </button>
                </form>

                <div className="space-y-3">
                  <h3 className="text-sm font-semibold text-slate-300">Saved Cloned Voices ({voices.length})</h3>
                  {voices.length === 0 ? (
                    <div className="rounded-xl border border-dashed border-slate-800 p-6 text-center text-xs text-slate-500">
                      No saved voice profiles yet. Record or upload a sample above!
                    </div>
                  ) : (
                    <div className="grid gap-3 md:grid-cols-2">
                      {voices.map((v) => (
                        <div key={v.id} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-2.5">
                          <div className="flex items-center justify-between">
                            <div>
                              <h4 className="text-sm font-semibold text-white">{v.name}</h4>
                              <p className="text-[11px] text-slate-400">
                                {v.language.toUpperCase()} • {v.duration}s
                              </p>
                            </div>
                            <div className="flex items-center gap-2">
                              <button
                                type="button"
                                onClick={() => {
                                  setTtsEngine('chatterbox-v3');
                                  setTtsCloneId(v.id);
                                  setTab('tts');
                                }}
                                className="rounded-lg bg-indigo-600/20 px-2.5 py-1 text-xs font-medium text-indigo-300 hover:bg-indigo-600/30"
                              >
                                Use in TTS
                              </button>
                              <button
                                type="button"
                                onClick={async () => {
                                  await api.deleteVoice(v.id);
                                  setVoices((prev) => prev.filter((x) => x.id !== v.id));
                                }}
                                className="text-slate-500 hover:text-rose-400"
                              >
                                <Trash2 className="h-4 w-4" />
                              </button>
                            </div>
                          </div>
                          <audio controls src={v.audio_url} className="h-8 w-full" />
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* TAB 4: VOICE CONVERSION */}
            {tab === 'vc' && (
              <form onSubmit={handleVoiceConversion} className="mx-auto max-w-3xl space-y-5">
                <div>
                  <h2 className="text-xl font-semibold text-white">Voice-to-Voice Conversion (Chatterbox VC)</h2>
                  <p className="text-xs text-slate-400">
                    Speak or upload source audio, pick a target voice, and transform the vocal identity while keeping your exact rhythm & expression.
                  </p>
                </div>

                <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                  <div>
                    <label className="mb-2 block text-xs font-medium text-slate-300">1. Source Speech Audio</label>
                    <div className="flex flex-wrap items-center gap-3">
                      <MicRecorder onRecorded={(f) => setVcSourceFile(f)} label="Record Source Speech" />
                      <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700">
                        <Upload className="h-3.5 w-3.5 text-indigo-400" /> Upload Source Audio
                        <input
                          type="file"
                          accept="audio/*"
                          className="hidden"
                          onChange={(e) => setVcSourceFile(e.target.files?.[0] || null)}
                        />
                      </label>
                      {vcSourceFile && <span className="text-xs text-emerald-400">{vcSourceFile.name}</span>}
                    </div>
                  </div>

                  <div className="grid gap-4 md:grid-cols-2">
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">2. Target Voice from Library</label>
                      <select
                        value={vcTargetVoiceId}
                        onChange={(e) => setVcTargetVoiceId(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                      >
                        <option value="">Built-in Default Target</option>
                        {voices.map((v) => (
                          <option key={v.id} value={v.id}>
                            {v.name} ({v.duration}s)
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1.5 block text-xs font-medium text-slate-300">Or Upload Custom Target Clip</label>
                      <input
                        type="file"
                        accept="audio/*"
                        onChange={(e) => setVcTargetFile(e.target.files?.[0] || null)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-300"
                      />
                    </div>
                  </div>

                  <button
                    type="submit"
                    disabled={vcBusy}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-60"
                  >
                    {vcBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <RefreshCw className="h-4 w-4" />}
                    {vcBusy ? 'Converting Voice...' : 'Convert Voice'}
                  </button>
                </div>
              </form>
            )}

            {/* TAB 5: SPEECH TO TEXT */}
            {tab === 'stt' && (
              <form onSubmit={handleTranscribe} className="mx-auto max-w-4xl space-y-5">
                <div>
                  <h2 className="text-xl font-semibold text-white">Speech-to-Text (STT) & Audio Intelligence</h2>
                  <p className="text-xs text-slate-400">
                    Local Faster-Whisper & Parakeet v3, Cloud Groq Whisper Turbo, and Gemini Audio (transcribe, translate, or summarize Marathi, Hindi, English).
                  </p>
                </div>

                <div className="grid gap-4 md:grid-cols-3">
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">STT Engine</label>
                    <select
                      value={sttEngine}
                      onChange={(e) => setSttEngine(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    >
                      {catalog?.stt_engines.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <label className="mb-1.5 block text-xs font-medium text-slate-300">Spoken Language</label>
                    <select
                      value={sttLang}
                      onChange={(e) => setSttLang(e.target.value)}
                      className="w-full rounded-xl border border-slate-700 bg-slate-900 px-3 py-2.5 text-sm text-white"
                    >
                      <option value="auto">Auto Detect</option>
                      <option value="en">English (en)</option>
                      <option value="hi">Hindi (hi)</option>
                      <option value="mr">Marathi (mr)</option>
                    </select>
                  </div>
                  <div className="flex items-end pb-2">
                    <label className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={sttWordTs}
                        onChange={(e) => setSttWordTs(e.target.checked)}
                        className="accent-indigo-500"
                      />
                      Word Timestamps (Whisper)
                    </label>
                  </div>
                </div>

                {sttEngine === 'gemini-audio' && (
                  <div className="grid gap-4 md:grid-cols-2 rounded-xl border border-slate-800 bg-slate-900/50 p-4">
                    <div>
                      <label className="mb-1 block text-xs text-slate-400">Gemini Audio Mode</label>
                      <select
                        value={sttGeminiMode}
                        onChange={(e) => setSttGeminiMode(e.target.value)}
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                      >
                        <option value="transcribe">Verbatim Transcribe</option>
                        <option value="translate">Transcribe + Translate</option>
                        <option value="summarize">Transcribe + Summarize</option>
                      </select>
                    </div>
                    {sttGeminiMode === 'translate' && (
                      <div>
                        <label className="mb-1 block text-xs text-slate-400">Translate To</label>
                        <input
                          type="text"
                          value={sttTargetLang}
                          onChange={(e) => setSttTargetLang(e.target.value)}
                          className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white"
                        />
                      </div>
                    )}
                  </div>
                )}

                <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                  <MicRecorder onRecorded={(f) => setSttFile(f)} label="Record Microphone" />
                  <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700">
                    <Upload className="h-3.5 w-3.5 text-indigo-400" /> Upload Audio / Video
                    <input
                      type="file"
                      accept="audio/*,video/*"
                      className="hidden"
                      onChange={(e) => setSttFile(e.target.files?.[0] || null)}
                    />
                  </label>
                  {sttFile && <span className="text-xs text-emerald-400">Ready: {sttFile.name}</span>}
                  <div className="ml-auto">
                    <button
                      type="submit"
                      disabled={sttBusy}
                      className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-60"
                    >
                      {sttBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <FileAudio className="h-4 w-4" />}
                      {sttBusy ? 'Transcribing...' : 'Transcribe'}
                    </button>
                  </div>
                </div>

                {sttResult && (
                  <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="text-xs text-slate-400">
                        Engine: <span className="text-indigo-300 font-medium">{sttResult.engine}</span> • Language:{' '}
                        <span className="text-emerald-300 font-medium">{sttResult.language}</span>
                      </div>
                      <div className="flex gap-2">
                        <button
                          type="button"
                          onClick={() => navigator.clipboard.writeText(sttResult.text)}
                          className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                        >
                          Copy Text
                        </button>
                        {sttResult.srt && (
                          <button
                            type="button"
                            onClick={() => downloadText(sttResult.srt, 'transcript.srt')}
                            className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                          >
                            Export .SRT
                          </button>
                        )}
                        {sttResult.vtt && (
                          <button
                            type="button"
                            onClick={() => downloadText(sttResult.vtt, 'transcript.vtt')}
                            className="rounded-lg bg-slate-800 px-2.5 py-1 text-xs text-slate-200 hover:bg-slate-700"
                          >
                            Export .VTT
                          </button>
                        )}
                      </div>
                    </div>
                    <div className="rounded-xl bg-slate-950 p-4 text-sm text-white whitespace-pre-wrap">
                      {sttResult.text}
                    </div>
                    {sttResult.segments?.length > 0 && (
                      <div className="max-h-56 overflow-y-auto space-y-1.5">
                        {sttResult.segments.map((seg, i) => (
                          <div key={i} className="flex gap-3 rounded-lg bg-slate-950/60 px-3 py-1.5 text-xs">
                            <span className="shrink-0 font-mono text-indigo-400">
                              [{seg.start.toFixed(2)}s - {seg.end.toFixed(2)}s]
                            </span>
                            <span className="text-slate-200">{seg.text}</span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </form>
            )}

            {/* TAB 6: MULTI-SPEAKER STORY */}
            {tab === 'story' && (
              <div className="mx-auto max-w-5xl space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-xl font-semibold text-white">Multi-Speaker Story & Podcast Studio</h2>
                    <p className="text-xs text-slate-400">
                      Mix Marathi, Hindi, and English lines across different engines and stitch them into one mastered podcast track.
                    </p>
                  </div>
                  <button
                    type="button"
                    onClick={() =>
                      setStoryRows((prev) => [
                        ...prev,
                        {
                          id: String(Date.now()),
                          speaker: `Speaker ${prev.length + 1}`,
                          engine: 'edge-tts',
                          language: 'en',
                          voice: 'en-IN-NeerjaExpressiveNeural',
                          voice_profile_id: '',
                          text: '',
                        },
                      ])
                    }
                    className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-3.5 py-2 text-xs font-medium text-white hover:bg-slate-700"
                  >
                    <Plus className="h-4 w-4" /> Add Dialogue Line
                  </button>
                </div>

                <div className="grid gap-4 md:grid-cols-2">
                  <input
                    type="text"
                    value={storyTitle}
                    onChange={(e) => setStoryTitle(e.target.value)}
                    placeholder="Story Title"
                    className="rounded-xl border border-slate-700 bg-slate-900 px-3 py-2 text-sm text-white"
                  />
                  <div className="flex items-center gap-3 rounded-xl border border-slate-800 bg-slate-900 px-3 py-2 text-xs text-slate-300">
                    <span>Gap between lines: {storyGap}ms</span>
                    <input
                      type="range"
                      min="0"
                      max="1500"
                      step="50"
                      value={storyGap}
                      onChange={(e) => setStoryGap(parseInt(e.target.value, 10))}
                      className="flex-1 accent-indigo-500"
                    />
                  </div>
                </div>

                <div className="space-y-3">
                  {storyRows.map((row, idx) => (
                    <div key={row.id} className="rounded-xl border border-slate-800 bg-slate-900/60 p-4 space-y-3">
                      <div className="grid gap-2.5 md:grid-cols-5">
                        <input
                          type="text"
                          value={row.speaker}
                          onChange={(e) =>
                            setStoryRows((r) => r.map((x) => (x.id === row.id ? { ...x, speaker: e.target.value } : x)))
                          }
                          placeholder="Speaker"
                          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                        />
                        <select
                          value={row.engine}
                          onChange={(e) =>
                            setStoryRows((r) => r.map((x) => (x.id === row.id ? { ...x, engine: e.target.value } : x)))
                          }
                          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                        >
                          {catalog?.tts_engines.map((eng) => (
                            <option key={eng.id} value={eng.id}>
                              {eng.name}
                            </option>
                          ))}
                        </select>
                        <select
                          value={row.language}
                          onChange={(e) =>
                            setStoryRows((r) => r.map((x) => (x.id === row.id ? { ...x, language: e.target.value } : x)))
                          }
                          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                        >
                          <option value="mr">Marathi</option>
                          <option value="hi">Hindi</option>
                          <option value="en">English</option>
                        </select>
                        <input
                          type="text"
                          value={row.voice}
                          onChange={(e) =>
                            setStoryRows((r) => r.map((x) => (x.id === row.id ? { ...x, voice: e.target.value } : x)))
                          }
                          placeholder="Voice ID (e.g. af_heart, Kore)"
                          className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                        />
                        <button
                          type="button"
                          onClick={() => setStoryRows((r) => r.filter((x) => x.id !== row.id))}
                          className="inline-flex items-center justify-center gap-1 rounded-lg border border-slate-800 text-xs text-slate-400 hover:text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" /> Line {idx + 1}
                        </button>
                      </div>
                      <textarea
                        rows={2}
                        value={row.text}
                        onChange={(e) =>
                          setStoryRows((r) => r.map((x) => (x.id === row.id ? { ...x, text: e.target.value } : x)))
                        }
                        placeholder="Line dialogue text..."
                        className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-sm text-white"
                      />
                    </div>
                  ))}
                </div>

                <button
                  type="button"
                  disabled={storyBusy}
                  onClick={handleRenderStory}
                  className="inline-flex items-center gap-2 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 px-6 py-3 text-sm font-semibold text-white disabled:opacity-60"
                >
                  {storyBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Layers className="h-4 w-4" />}
                  {storyBusy ? 'Rendering & Mastering Story...' : 'Render Multi-Speaker Track'}
                </button>
              </div>
            )}

            {/* TAB 7: AUDIO FX */}
            {tab === 'fx' && (
              <form onSubmit={handleApplyFx} className="mx-auto max-w-3xl space-y-5">
                <div>
                  <h2 className="text-xl font-semibold text-white">Audio Post-Processing, FX & Broadcast Mastering</h2>
                  <p className="text-xs text-slate-400">
                    Clean noise, shift pitch, adjust tempo, trim silence, apply studio EQ, and master to -14 LUFS.
                  </p>
                </div>

                <div className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                  <div className="flex flex-wrap items-center gap-3">
                    <MicRecorder onRecorded={(f) => setFxFile(f)} label="Record Audio" />
                    <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700">
                      <Upload className="h-3.5 w-3.5 text-indigo-400" /> Upload Audio
                      <input
                        type="file"
                        accept="audio/*"
                        className="hidden"
                        onChange={(e) => setFxFile(e.target.files?.[0] || null)}
                      />
                    </label>
                    {fxFile && <span className="text-xs text-emerald-400">{fxFile.name}</span>}
                  </div>

                  <div className="grid gap-4 md:grid-cols-2">
                    <div>
                      <label className="mb-1 block text-xs text-slate-300">Studio Preset</label>
                      <select
                        value={fxPreset}
                        onChange={(e) => setFxPreset(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                      >
                        {catalog?.fx_presets.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.name}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-slate-300">Output Format</label>
                      <select
                        value={fxFormat}
                        onChange={(e) => setFxFormat(e.target.value)}
                        className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                      >
                        <option value="wav">WAV (Lossless)</option>
                        <option value="mp3">MP3</option>
                        <option value="flac">FLAC</option>
                      </select>
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-slate-400">Speed ({fxSpeed.toFixed(2)}x)</label>
                      <input
                        type="range"
                        min="0.5"
                        max="1.8"
                        step="0.05"
                        value={fxSpeed}
                        onChange={(e) => setFxSpeed(parseFloat(e.target.value))}
                        className="w-full accent-indigo-500"
                      />
                    </div>
                    <div>
                      <label className="mb-1 block text-xs text-slate-400">Pitch ({fxPitch > 0 ? `+${fxPitch}` : fxPitch} semitones)</label>
                      <input
                        type="range"
                        min="-8"
                        max="8"
                        step="0.5"
                        value={fxPitch}
                        onChange={(e) => setFxPitch(parseFloat(e.target.value))}
                        className="w-full accent-indigo-500"
                      />
                    </div>
                  </div>

                  <div className="flex gap-6">
                    <label className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={fxNorm}
                        onChange={(e) => setFxNorm(e.target.checked)}
                        className="accent-indigo-500"
                      />
                      Normalize Broadcast Loudness (-14 LUFS)
                    </label>
                    <label className="flex items-center gap-2 text-xs text-slate-300">
                      <input
                        type="checkbox"
                        checked={fxTrim}
                        onChange={(e) => setFxTrim(e.target.checked)}
                        className="accent-indigo-500"
                      />
                      Trim Leading/Trailing Silence
                    </label>
                  </div>

                  <button
                    type="submit"
                    disabled={fxBusy}
                    className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-6 py-3 text-sm font-semibold text-white hover:bg-indigo-500 disabled:opacity-60"
                  >
                    {fxBusy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sliders className="h-4 w-4" />}
                    Apply FX & Master
                  </button>
                </div>
              </form>
            )}

            {/* TAB 8: SETTINGS & VOICEBOX */}
            {tab === 'settings' && (
              <div className="mx-auto max-w-3xl space-y-6">
                <div>
                  <h2 className="text-xl font-semibold text-white">Cloud API Keys & Local Voicebox Server</h2>
                  <p className="text-xs text-slate-400">
                    Keys are stored locally on your machine in studio/data/settings.json. Also launch the full Voicebox studio anytime.
                  </p>
                </div>

                <form onSubmit={handleSaveSettings} className="space-y-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label className="font-medium text-slate-300">Google Gemini API Key</label>
                      <span className="text-slate-400">
                        {health?.keys.gemini_configured ? `Saved: ${health.keys.gemini_masked}` : 'Not set'}
                      </span>
                    </div>
                    <input
                      type="password"
                      value={geminiKeyInput}
                      onChange={(e) => setGeminiKeyInput(e.target.value)}
                      placeholder="AIza... (paste to update)"
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label className="font-medium text-slate-300">Groq API Key</label>
                      <span className="text-slate-400">
                        {health?.keys.groq_configured ? `Saved: ${health.keys.groq_masked}` : 'Not set'}
                      </span>
                    </div>
                    <input
                      type="password"
                      value={groqKeyInput}
                      onChange={(e) => setGroqKeyInput(e.target.value)}
                      placeholder="gsk_... (paste to update)"
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                    />
                  </div>

                  <div>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <label className="font-medium text-slate-300">HuggingFace Token (Optional for gated models)</label>
                      <span className="text-slate-400">{health?.keys.hf_configured ? 'Saved' : 'Optional'}</span>
                    </div>
                    <input
                      type="password"
                      value={hfKeyInput}
                      onChange={(e) => setHfKeyInput(e.target.value)}
                      placeholder="hf_..."
                      className="w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white"
                    />
                  </div>

                  <div className="flex flex-wrap gap-3">
                    <button
                      type="submit"
                      disabled={settingsBusy}
                      className="inline-flex items-center gap-2 rounded-xl bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-indigo-500"
                    >
                      Save Keys
                    </button>
                    <button
                      type="button"
                      onClick={handleTestKeys}
                      disabled={settingsBusy}
                      className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-800 px-5 py-2.5 text-sm font-medium text-white hover:bg-slate-700"
                    >
                      <Bot className="h-4 w-4 text-emerald-400" /> Test Groq & Gemini Keys
                    </button>
                  </div>

                  {keyTestResult && (
                    <div className="grid gap-3 md:grid-cols-2 pt-2">
                      {(['gemini', 'groq'] as const).map((k) => (
                        <div key={k} className="rounded-xl border border-slate-800 bg-slate-950 p-3 text-xs">
                          <div className="font-semibold uppercase text-slate-300">{k}</div>
                          {keyTestResult[k]?.ok ? (
                            <div className="mt-1 flex items-center gap-1.5 text-emerald-400">
                              <CheckCircle2 className="h-3.5 w-3.5" /> Connected!
                            </div>
                          ) : (
                            <div className="mt-1 text-rose-400">{keyTestResult[k]?.error}</div>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </form>

                {/* Voicebox Native Server Control */}
                <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-5 space-y-3">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2.5">
                      <Server className="h-5 w-5 text-indigo-400" />
                      <div>
                        <h3 className="text-sm font-semibold text-white">Native Voicebox Server (Port 17493)</h3>
                        <p className="text-xs text-slate-400">
                          Runs the full Voicebox FastAPI backend + Web UI + OpenAI-compatible API + MCP Server.
                        </p>
                      </div>
                    </div>
                    <span
                      className={`rounded-full px-2.5 py-1 text-xs font-medium ${
                        health?.voicebox.running
                          ? 'bg-emerald-500/15 text-emerald-300'
                          : 'bg-slate-800 text-slate-400'
                      }`}
                    >
                      {health?.voicebox.running ? 'Running' : 'Stopped'}
                    </span>
                  </div>
                  <div className="flex flex-wrap gap-3">
                    <button
                      type="button"
                      onClick={async () => {
                        await api.voiceboxStart();
                        notify('ok', 'Starting Voicebox server on port 17493...');
                        setTimeout(refreshAll, 2500);
                      }}
                      className="rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      Start Voicebox Server
                    </button>
                    <button
                      type="button"
                      onClick={async () => {
                        await api.voiceboxStop();
                        refreshAll();
                      }}
                      className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2 text-xs font-medium text-slate-200 hover:bg-slate-700"
                    >
                      Stop Voicebox
                    </button>
                    <a
                      href="http://127.0.0.1:17493"
                      target="_blank"
                      rel="noreferrer"
                      className="inline-flex items-center gap-1.5 rounded-xl border border-indigo-500/40 bg-indigo-500/10 px-4 py-2 text-xs font-medium text-indigo-300 hover:bg-indigo-500/20"
                    >
                      Open Voicebox Web UI <ExternalLink className="h-3.5 w-3.5" />
                    </a>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Right History Panel */}
          <aside className="hidden w-80 shrink-0 flex-col border-l border-slate-800/80 bg-slate-900/40 xl:flex">
            <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Recent Outputs ({history.length})
              </h3>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleOpenOutputsFolder}
                  className="text-slate-400 hover:text-white"
                  title="Open Outputs Folder"
                >
                  <FolderOpen className="h-3.5 w-3.5" />
                </button>
                <button
                  type="button"
                  onClick={refreshAll}
                  className="text-slate-400 hover:text-white"
                  title="Refresh"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                </button>
              </div>
            </div>
            <div className="flex-1 space-y-2.5 overflow-y-auto p-3">
              {history.length === 0 ? (
                <p className="p-4 text-center text-xs text-slate-500">Generated clips will appear here.</p>
              ) : (
                history.map((item) => (
                  <div
                    key={item.id}
                    className={`rounded-xl border p-3 text-xs transition ${
                      activeAudio?.id === item.id
                        ? 'border-indigo-500/50 bg-indigo-500/10'
                        : 'border-slate-800 bg-slate-900/70 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-semibold text-indigo-300 truncate">{item.engine}</span>
                      <span className="text-[11px] text-slate-400">{item.duration}s</span>
                    </div>
                    <p className="mt-1 line-clamp-2 text-slate-300">{item.text}</p>
                    <div className="mt-2 flex items-center justify-between">
                      <button
                        type="button"
                        onClick={() => setActiveAudio(item)}
                        className="inline-flex items-center gap-1 text-indigo-400 hover:text-indigo-300 font-medium"
                      >
                        <Play className="h-3 w-3" /> Play
                      </button>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => handleSaveAudio(item)}
                          title="Save As..."
                          className="text-slate-400 hover:text-white"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={async () => {
                            const res = await api.deleteHistory(item.id);
                            setHistory(res.items);
                          }}
                          className="text-slate-500 hover:text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  </div>
                ))
              )}
            </div>
          </aside>
        </div>
      </main>
    </div>
  );
}
