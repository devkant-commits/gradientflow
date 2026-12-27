import { useCallback, useEffect, useRef, useState } from 'react';
import { motion } from 'framer-motion';
import { Trace, fetchGraph } from './api';
import { Mode } from './playback';
import GraphView from './components/GraphView';
import Inspector from './components/Inspector';
import PlaybackControls from './components/PlaybackControls';
import { Builder, Results, EXAMPLES } from './components/Playground';
import NeuralLab from './components/NeuralLab';
import Learn from './components/Learn';

const VIEWS = { dashboard: 'Dashboard', graph: 'Computational Graph', playground: 'Math Playground', network: 'Neural Network Lab', learn: 'Learn' };
type View = keyof typeof VIEWS;
type Values = Record<string, string>;
const namesIn = (e: string) => [...new Set(e.match(/\b[a-zA-Z_]\w*\b/g) ?? [])].filter(n => n !== 'relu' && n !== 'tanh');
const input = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono';
const card = 'rounded-xl border border-slate-800 bg-gradient-to-br from-slate-900 to-slate-950 p-4 text-left hover:border-indigo-500';

export default function App() {
  const [view, setView] = useState<View>('dashboard');
  const [expression, setExpression] = useState('a*b+c');
  const [values, setValues] = useState<Values>({ a: '2', b: '3', c: '4' });
  const [trace, setTrace] = useState<Trace | null>(null);
  const [recent, setRecent] = useState<{ expr: string; values: Values }[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [step, setStep] = useState<number | null>(null);
  const [mode, setMode] = useState<Mode>('forward');
  const [duration, setDuration] = useState(2000);
  const [error, setError] = useState('');
  const field = useRef<HTMLInputElement>(null);
  const select = useCallback((id: string | null) => setSelected(id), []);

  async function run(expr = expression, raw = values, remember = true) {
    setError('');
    try {
      const vars: Record<string, number> = {};
      for (const n of namesIn(expr)) {
        const v = raw[n]?.trim();
        if (!v || !Number.isFinite(Number(v))) throw new Error(`Enter a number for ${n}`);
        vars[n] = Number(v);
      }
      setTrace(await fetchGraph(expr, vars));
      setStep(null);
      setSelected(null);
      if (remember) setRecent(r => [{ expr, values: raw }, ...r.filter(x => x.expr !== expr)].slice(0, 5));
    } catch (e) {
      setTrace(null);
      setError((e as Error).message);
    }
  }
  useEffect(() => { run(expression, values, false); }, []);

  const open = (expr: string, vals: Values, to: View = 'graph') => {
    setExpression(expr); setValues(vals); setView(to); run(expr, vals);
  };
  const graphPage = view === 'graph' || view === 'playground';

  return (
    <main className="flex min-h-screen flex-col gap-3 p-4">
      <header className="flex flex-wrap items-center gap-4">
        <h1 className="text-xl font-semibold">GradientFlow</h1>
        <nav className="flex flex-wrap gap-2 text-sm">{(Object.keys(VIEWS) as View[]).map(v => (
          <button key={v} onClick={() => setView(v)} className={`rounded-lg px-3 py-1.5 ${view === v ? 'bg-indigo-600' : 'bg-slate-900'}`}>{VIEWS[v]}</button>
        ))}</nav>
      </header>
      <motion.div key={view} initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="flex flex-col gap-3">
        {view === 'dashboard' && <div className="mx-auto flex w-full max-w-4xl flex-col gap-4">
          <p className="text-lg text-slate-300">See how a neural network learns, from one expression to real training, using Karpathy’s micrograd.</p>
          <div className="grid gap-3 md:grid-cols-3">{(['graph', 'playground', 'network', 'learn'] as View[]).map(v => (
            <button key={v} className={card} onClick={() => setView(v)}>{VIEWS[v]} →</button>))}</div>
          <h2 className="font-semibold">Quick start</h2>
          <div className="grid gap-3 md:grid-cols-3">{EXAMPLES.map(x => (
            <button key={x.name} className={card} onClick={() => open(x.expr, x.values, 'playground')}>
              {x.name}<span className="block font-mono text-sm text-slate-400">{x.expr}</span></button>))}</div>
          <h2 className="font-semibold">Recent experiments (this session)</h2>
          {recent.length === 0 && <p className="text-slate-400">Nothing yet.</p>}
          {recent.map(r => <button key={r.expr} className={`${card} font-mono text-sm`} onClick={() => open(r.expr, r.values)}>{r.expr}</button>)}
        </div>}
        {view === 'network' && <NeuralLab />}
        {view === 'learn' && <Learn onOpen={open} />}
        {graphPage && <>
          {view === 'playground' && <Builder field={field} expression={expression} setExpression={setExpression}
            onExample={(expr, vals) => open(expr, vals, 'playground')} />}
          <div className="flex flex-wrap items-center gap-2" onKeyDown={e => e.key === 'Enter' && run()}>
            <input ref={field} aria-label="Expression" className={`${input} w-64`} value={expression} onChange={e => setExpression(e.target.value)} />
            {namesIn(expression).map(n => (
              <label key={n} className="font-mono">{n} = <input className={`${input} w-20`} value={values[n] ?? ''}
                onChange={e => setValues({ ...values, [n]: e.target.value })} /></label>))}
            <button onClick={() => run()} className="rounded-lg bg-indigo-600 px-4 py-2 font-medium">Build graph</button>
          </div>
          {error && <p role="alert" className="text-red-400">{error}</p>}
          {trace && <PlaybackControls key={JSON.stringify(trace.graph)} trace={trace} mode={mode} setMode={setMode} step={step} setStep={setStep}
            duration={duration} setDuration={setDuration} />}
          <div className={`flex gap-3 ${view === 'graph' ? 'h-[68vh]' : 'h-[55vh]'}`}>
            <div className="min-w-0 flex-1 rounded-xl border border-slate-800">
              {trace && <GraphView trace={trace} mode={mode} step={step} duration={duration} onSelect={select} />}
            </div>
            {trace && selected && <Inspector trace={trace} id={selected} mode={mode} step={step} />}
          </div>
          {view === 'playground' && trace && <Results trace={trace} onStep={(m, k) => { setMode(m); setStep(k); }} />}
        </>}
      </motion.div>
    </main>
  );
}
