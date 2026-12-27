import { Trace, fmt } from '../api';
import { Mode, gradsAt, nameOf, ruleFor } from '../playback';

export default function Inspector({ trace, id, mode, step }: { trace: Trace; id: string; mode: Mode; step: number | null }) {
  const node = trace.graph.nodes.find(n => n.id === id);
  if (!node) return null;
  const forward = mode === 'forward' && step !== null;
  const waiting = forward && trace.forward.slice(step!).some(s => s.node === id);
  const grad = gradsAt(trace, step).get(id)!;
  const done = trace.backward.slice(0, step ?? trace.backward.length);
  const received = forward ? [] : done.flatMap(s => s.updates.filter(u => u.node === id).map(u => ({ ...u, from: s.node })));
  const names = (ids: string[]) => ids.map(i => nameOf(trace, i)).join(', ') || 'none';
  const rows: [string, string][] = [
    ['Node ID', node.id], ['Label', node.label], ['Operation', node.op || 'none'],
    ['Value', waiting ? 'not yet computed' : fmt(node.data)],
    ['Gradient', forward ? 'needs the backward pass' : fmt(grad)],
    ['Parents (inputs)', names(node.parents)], ['Children (used by)', names(node.children)],
  ];
  return (
    <aside className="w-80 shrink-0 overflow-auto rounded-xl border border-slate-800 bg-slate-900 p-4 text-sm">
      <dl>{rows.map(([k, v]) => (
        <div key={k} className="mb-2"><dt className="text-slate-400">{k}</dt><dd className="font-mono">{v}</dd></div>
      ))}</dl>
      {node.op && <p className="mb-3 text-slate-300">{ruleFor(node.op)}</p>}
      {node.kind === 'output' && <p className="text-slate-300">The output gradient starts at 1.</p>}
      {received.map(u => (
        <div key={u.from} className="mb-2 rounded-lg border border-red-900 p-2 font-mono">
          <div className="text-slate-400">from {u.from}</div>
          <div>local derivative: {fmt(u.local)}</div>
          <div>incoming gradient: {fmt(u.incoming)}</div>
          <div>contribution: {fmt(u.incoming)} × {fmt(u.local)} = {fmt(u.contribution)}</div>
          <div>resulting gradient: {fmt(u.total)}</div>
        </div>
      ))}
    </aside>
  );
}
