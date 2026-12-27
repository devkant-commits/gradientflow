import { useEffect, useState } from 'react';
import { Trace } from '../api';
import { Mode, caption, ruleFor } from '../playback';

interface Props {
  trace: Trace; mode: Mode; setMode: (m: Mode) => void;
  step: number | null; setStep: (s: number | null) => void;
  duration: number; setDuration: (d: number) => void;
}

export default function PlaybackControls({ trace, mode, setMode, step, setStep, duration, setDuration }: Props) {
  const [playing, setPlaying] = useState(false);
  const total = trace[mode].length;

  useEffect(() => {
    if (!playing || step === null) return;
    if (step >= total) { setPlaying(false); return; }
    const timer = setTimeout(() => setStep(step + 1), step === 0 ? 600 : duration);
    return () => clearTimeout(timer);
  }, [playing, step, duration, total, setStep]);

  const start = (m: Mode) => { setMode(m); setStep(0); setPlaying(true); };
  const jump = (s: number | null) => { setPlaying(false); setStep(s); };
  const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 hover:bg-slate-800 disabled:opacity-40';
  const current = mode === 'backward' && step ? trace.backward[step - 1] : null;

  return (
    <div className="flex flex-wrap items-center gap-2 text-sm">
      <button className={button} disabled={!total} onClick={() => start('forward')}>Forward Pass</button>
      <button className={button} disabled={!total} onClick={() => start('backward')}>Backward Pass</button>
      <button className={button} disabled={step === null || step >= total} onClick={() => setPlaying(!playing)}>
        {playing ? 'Pause' : 'Resume'}
      </button>
      <button className={button} disabled={step === null || step >= total} onClick={() => jump(step! + 1)}>Step</button>
      <button className={button} disabled={step === null} onClick={() => jump(0)}>Reset</button>
      <button className={button} disabled={step === null} onClick={() => jump(null)}>Show result</button>
      <label className="flex items-center gap-2">Speed
        <select className={button} value={duration} onChange={e => setDuration(Number(e.target.value))}>
          <option value={4000}>Slow</option><option value={2000}>Normal</option><option value={900}>Fast</option>
        </select>
      </label>
      <p aria-live="polite" className="w-full font-mono text-amber-200">
        {caption(trace, mode, step)}
        {current && <span className="block text-slate-400">{ruleFor(current.op)}</span>}
      </p>
    </div>
  );
}
