import { RefObject } from 'react';
import { Trace, fmt } from '../api';
import { Mode, caption } from '../playback';

export const EXAMPLES: { name: string; expr: string; values: Record<string, string> }[] = [
  { name: 'Basics', expr: '(a*b)+c', values: { a: '2', b: '3', c: '4' } },
  { name: 'Neuron', expr: 'tanh(x*w+b)', values: { x: '1.5', w: '-0.8', b: '1' } },
  { name: 'ReLU off', expr: 'relu(a*b)+a', values: { a: '2', b: '-3' } },
  { name: 'Division and power', expr: '(a-b)/c + a**2', values: { a: '3', b: '1', c: '4' } },
  { name: 'Reused input', expr: 'a*a+a', values: { a: '3' } },
];
const KEYS: [string, string, string][] = [ // label, before, after
  ['+', ' + ', ''], ['−', ' - ', ''], ['×', ' * ', ''], ['÷', ' / ', ''], ['x²', '', '**2'],
  ['( )', '(', ')'], ['ReLU', 'relu(', ')'], ['tanh', 'tanh(', ')'], ['a', 'a', ''], ['b', 'b', ''], ['c', 'c', ''],
];
const button = 'rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-sm hover:bg-slate-800';

export function Builder({ field, expression, setExpression, onExample }: {
  field: RefObject<HTMLInputElement>; expression: string; setExpression: (e: string) => void;
  onExample: (expr: string, values: Record<string, string>) => void;
}) {
  // operators go at the cursor; brackets and functions wrap the selected text
  const insert = (before: string, after: string) => {
    const el = field.current!;
    const start = el.selectionStart ?? expression.length, end = el.selectionEnd ?? start;
    const picked = expression.slice(start, end);
    setExpression(expression.slice(0, start) + before + picked + after + expression.slice(end));
    const cursor = start + before.length + picked.length;
    requestAnimationFrame(() => { el.focus(); el.setSelectionRange(cursor, cursor); });
  };
  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap gap-2">
        {KEYS.map(([label, before, after]) => <button key={label} className={button} onClick={() => insert(before, after)}>{label}</button>)}
        <button className={button} onClick={() => setExpression('')}>Clear</button>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-sm">Examples:
        {EXAMPLES.map(x => <button key={x.name} className={button} onClick={() => onExample(x.expr, x.values)}>{x.name}</button>)}
      </div>
    </div>
  );
}

export function Results({ trace, onStep }: { trace: Trace; onStep: (m: Mode, s: number) => void }) {
  const list = (mode: Mode, title: string) => (
    <section>
      <h2 className="mb-1 font-semibold">{title}</h2>
      {trace[mode].map((_, i) => (
        <button key={i} onClick={() => onStep(mode, i + 1)} className="block w-full rounded p-1 text-left font-mono text-xs hover:bg-slate-800">
          {caption(trace, mode, i + 1)}
        </button>
      ))}
    </section>
  );
  return (
    <div className="grid gap-4 rounded-xl border border-slate-800 p-4 md:grid-cols-3">
      <section>
        <h2 className="mb-1 font-semibold">Gradient of each variable</h2>
        <table className="w-full text-left font-mono text-sm">
          <thead className="text-slate-400"><tr><th>Name</th><th>Value</th><th>Gradient</th></tr></thead>
          <tbody>{trace.graph.nodes.filter(n => n.kind === 'input').map(n => (
            <tr key={n.id}><td>{n.label}</td><td>{fmt(n.data)}</td><td className="text-red-400">{fmt(n.grad)}</td></tr>
          ))}</tbody>
        </table>
      </section>
      {list('forward', 'Forward calculations')}
      {list('backward', 'Backward calculations')}
    </div>
  );
}
