import { Trace, fmt } from './api';

export type Mode = 'forward' | 'backward';

export const nameOf = (t: Trace, id: string) => {
  const n = t.graph.nodes.find(m => m.id === id)!;
  return n.kind === 'input' || n.kind === 'constant' ? n.label : id;
};

/** Gradient of every node after `step` backward steps (null = finished). */
export function gradsAt(t: Trace, step: number | null) {
  const grads = new Map(t.graph.nodes.map(n => [n.id, n.kind === 'output' ? 1 : 0]));
  for (const s of t.backward.slice(0, step ?? t.backward.length))
    for (const u of s.updates) grads.set(u.node, u.total);
  return grads;
}

export const RULES: Record<string, string> = {
  '+': 'Addition passes the gradient on: local derivative 1 per input.',
  '*': 'Multiplication: the local derivative for one input is the other input.',
  '**': 'Power rule: d(x^k)/dx = k·x^(k−1).',
  ReLU: 'ReLU: local derivative 1 if the output is positive, else 0.',
  tanh: 'tanh: local derivative 1 − output².',
};
export const ruleFor = (op: string) => RULES[op.startsWith('**') ? '**' : op];

export function caption(t: Trace, mode: Mode, step: number | null): string {
  if (step === null) return 'Showing the finished graph. Press Forward Pass or Backward Pass.';
  if (step === 0) {
    return mode === 'forward' ? 'Start: only inputs and constants have values.'
      : 'Start: the output gradient is 1, all others are 0.';
  }
  const total = t[mode].length;
  const head = `Step ${step} of ${total}: `;
  if (mode === 'forward') {
    const s = t.forward[step - 1];
    const write = (v: string[]) => s.op === '+' || s.op === '*' ? v.join(` ${s.op} `)
      : s.op.startsWith('**') ? `(${v[0]}) ** ${s.op.slice(2)}` : `${s.op}(${v[0]})`;
    return head + `${nameOf(t, s.node)} = ${write(s.inputs.map(i => nameOf(t, i.node)))} = ${write(s.inputs.map(i => fmt(i.data)))} = ${fmt(s.result)}`;
  }
  const s = t.backward[step - 1];
  const out = nameOf(t, s.node);
  return head + s.updates.map(u => {
    const x = nameOf(t, u.node);
    return `∂out/∂${x} += ∂out/∂${out} × ∂${out}/∂${x} = ${fmt(u.incoming)} × ${fmt(u.local)} = ${fmt(u.contribution)} (total ${fmt(u.total)})`;
  }).join('  |  ');
}
