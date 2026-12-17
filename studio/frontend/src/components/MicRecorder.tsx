import React, { useRef, useState } from 'react';
import { Mic, Square } from 'lucide-react';

interface MicRecorderProps {
  onRecorded: (file: File) => void;
  label?: string;
}

export const MicRecorder: React.FC<MicRecorderProps> = ({ onRecorded, label = 'Record Mic' }) => {
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const mediaRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);
  const timerRef = useRef<number | null>(null);

  const start = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.onstop = () => {
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || 'audio/webm' });
        const file = new File([blob], `mic_${Date.now()}.webm`, { type: blob.type });
        onRecorded(file);
        stream.getTracks().forEach((t) => t.stop());
      };
      mr.start();
      mediaRef.current = mr;
      setSeconds(0);
      setRecording(true);
      timerRef.current = window.setInterval(() => setSeconds((s) => s + 1), 1000);
    } catch (err) {
      alert(`Microphone access error: ${(err as Error).message}`);
    }
  };

  const stop = () => {
    if (timerRef.current) clearInterval(timerRef.current);
    mediaRef.current?.stop();
    setRecording(false);
  };

  return (
    <button
      type="button"
      onClick={recording ? stop : start}
      className={`inline-flex items-center gap-2 rounded-lg px-3 py-2 text-xs font-medium transition ${
        recording
          ? 'bg-rose-600 text-white animate-pulse hover:bg-rose-500'
          : 'bg-slate-800 text-slate-200 hover:bg-slate-700 border border-slate-700'
      }`}
    >
      {recording ? <Square className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5 text-rose-400" />}
      {recording ? `Stop (${seconds}s)` : label}
    </button>
  );
};
