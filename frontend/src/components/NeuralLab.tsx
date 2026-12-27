import { useEffect, useRef, useState } from 'react';
import { fmt } from '../api';

interface Neuron { w: number[]; b: number; dw: number[]; db: number }
interface State {
  params: number[]; iteration: number; loss: number; accuracy: number; grid: number[]; layers: Neuron[][];
  points: { x: number; y: number; target: number; score: number }[];
}
async function post(url: string, body: object): Promise<State> {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => null);
  if (!res.ok) throw new Error(typeof data?.detail === 'string' ? data.detail : 'Check the settings and that the backend is running.');
  return data;
}
const box = 'rounded-lg border border-slate-700 bg-slate-900 px-2 py-1';
const px = (v: number) => ((v + 1.8) / 3.6) * 300;

export default function NeuralLab() {
  const [cfg, setCfg] = useState({ nin: 2, hidden: '8,8', nout: 1, dataset: 'moons', lr: 0.3, iterations: 100 });
  const [state, setState] = useState<State | null>(null);
  const [losses, setLosses] = useState<number[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState('');
  const active = useRef(false);
  const run = useRef(0); // ignores replies that arrive after a reset

  const stop = () => { active.current = false; setRunning(false); };
  const network = () => ({ nin: cfg.nin, nout: cfg.nout, dataset: cfg.dataset, hidden: cfg.hidden.split(',').map(Number) });
  async function reset() {
    stop();
    const mine = ++run.current;
    setError('');
    try {
      const s = await post('/api/nn', network());
      if (mine === run.current) { setState(s); setLosses([s.loss]); }
    } catch (e) { setState(null); setError((e as Error).message); }
  }
  async function start() {
    if (!state || active.current) return;
    const mine = run.current;
    active.current = true; setRunning(true); setError('');
    let s = state;
    try {
      while (active.current && mine === run.current && s.iteration < cfg.iterations) {
        s = await post('/api/nn/train', { ...network(), params: s.params, iteration: s.iteration, steps: Math.min(2, cfg.iterations - s.iteration), lr: cfg.lr });
        if (mine !== run.current) return;
        setState(s); setLosses(l => [...l, s.loss]);
      }
    } catch (e) { setError((e as Error).message); }
    stop();
  }
  useEffect(() => { reset(); }, [cfg.nin, cfg.hidden, cfg.nout, cfg.dataset]);
  useEffect(() => () => { active.current = false; }, []);

  const num = (key: 'lr' | 'iterations', label: string, step: number) => (
    <label>{label} <input type="number" step={step} min={0} className={`${box} w-24`} value={cfg[key]}
      onChange={e => setCfg({ ...cfg, [key]: Number(e.target.value) })} /></label>
  );
  const pick = (key: 'nin' | 'nout' | 'dataset' | 'hidden', label: string, options: (string | number)[]) => (
    <label>{label} <select className={box} value={cfg[key]}
      onChange={e => setCfg({ ...cfg, [key]: key === 'nin' || key === 'nout' ? Number(e.target.value) : e.target.value })}>
      {options.map(o => <option key={o}>{o}</option>)}</select></label>
  );
  const sizes = state ? [state.layers[0][0].w.length, ...state.layers.map(l => l.length)] : [];
  const at = (layer: number, i: number) => ({ x: 30 + layer * (340 / (sizes.length - 1)), y: ((i + 1) * 300) / (sizes[layer] + 1) });
  const top = Math.max(...losses, 0.001);

  return (
    <div className="flex flex-col gap-3 text-sm">
      <div className="flex flex-wrap items-center gap-3">
        {pick('dataset', 'Dataset', ['moons', 'circles'])}
        {pick('nin', 'Inputs', [2, 3, 4])}
        {pick('hidden', 'Hidden layers', ['4', '8', '8,8', '16,16'])}
        {pick('nout', 'Outputs', [1, 2])}
        {num('lr', 'Learning rate', 0.05)}
        {num('iterations', 'Iterations', 10)}
        <button className={box} disabled={!state} onClick={running ? stop : start}>{running ? 'Pause' : 'Start training'}</button>
        <button className={box} onClick={reset}>Reset</button>
      </div>
      <p className="text-slate-400">Inputs are x, y, x², y² (first 2 to 4). With 2 outputs, the larger one picks the class.</p>
      {error && <p role="alert" className="text-red-400">{error}</p>}
      {state && <>
        <p className="font-mono">Iteration {state.iteration}/{cfg.iterations} · loss {fmt(state.loss)} · accuracy {(state.accuracy * 100).toFixed(1)}%</p>
        <progress className="w-full" value={state.iteration} max={cfg.iterations} />
        <div className="grid gap-3 lg:grid-cols-3">
          <figure><figcaption>Decision boundary</figcaption>
            <svg viewBox="0 0 300 300" className="w-full">
              {state.grid.map((v, i) => <rect key={i} x={(i % 20) * 15} y={285 - Math.floor(i / 20) * 15} width={15} height={15} fill={v > 0 ? '#14532d' : '#1e3a8a'} />)}
              {state.points.map((p, i) => <circle key={i} cx={px(p.x)} cy={300 - px(p.y)} r={4} fill={p.target > 0 ? '#4ade80' : '#60a5fa'} stroke="#fff" />)}
            </svg></figure>
          <figure><figcaption>Loss (highest {fmt(top)})</figcaption>
            <svg viewBox="0 0 300 300" className="w-full border border-slate-800">
              <polyline fill="none" stroke="#f97316" strokeWidth={2} points={losses.map((l, i) => `${(i / Math.max(1, losses.length - 1)) * 300},${295 - (l / top) * 285}`).join(' ')} />
            </svg></figure>
          <figure><figcaption>Network (hover for weights and last update)</figcaption>
            <svg viewBox="0 0 400 300" className="w-full">
              {state.layers.flatMap((layer, l) => layer.flatMap((n, j) => n.w.map((w, i) => (
                <line key={`${l}-${j}-${i}`} x1={at(l, i).x} y1={at(l, i).y} x2={at(l + 1, j).x} y2={at(l + 1, j).y}
                  stroke={w > 0 ? '#a855f7' : '#f472b6'} strokeWidth={Math.min(4, 0.3 + Math.abs(w))} opacity={0.7}>
                  <title>{`weight ${fmt(w)}, update ${fmt(n.dw[i])}`}</title></line>))))}
              {sizes.flatMap((size, l) => Array.from({ length: size }, (_, i) => (
                <circle key={`${l}-${i}`} cx={at(l, i).x} cy={at(l, i).y} r={7} fill="#a855f7">
                  {l > 0 && <title>{`bias ${fmt(state.layers[l - 1][i].b)}, update ${fmt(state.layers[l - 1][i].db)}`}</title>}
                </circle>)))}
            </svg></figure>
        </div>
        <table className="w-full max-w-xl text-left font-mono">
          <thead className="text-slate-400"><tr><th>x</th><th>y</th><th>Target</th><th>Score</th><th>Predicted</th></tr></thead>
          <tbody>{state.points.slice(0, 10).map((p, i) => (
            <tr key={i}><td>{p.x.toFixed(2)}</td><td>{p.y.toFixed(2)}</td><td>{p.target}</td><td>{fmt(p.score)}</td><td>{p.score > 0 ? 1 : -1}</td></tr>
          ))}</tbody>
        </table>
      </>}
    </div>
  );
}
