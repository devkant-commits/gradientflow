import katex from 'katex';
import 'katex/dist/katex.min.css';

type Open = (expr: string, values: Record<string, string>) => void;
interface Lesson { title: string; text: string; math: string[]; demo?: [string, Record<string, string>] }
const neuron: [string, Record<string, string>] = ['tanh(x*w+b)', { x: '1.5', w: '-0.8', b: '1' }];

const LESSONS: Lesson[] = [
  { title: 'What is a computational graph?', text: 'A calculation broken into small steps. Each box holds a number and each arrow shows what it was made from. With a=2, b=3, c=4:',
    math: ['d = a \\times b = 6', 'L = d + c = 10'], demo: ['a*b+c', { a: '2', b: '3', c: '4' }] },
  { title: 'What is a derivative?', text: 'How fast an output changes when you nudge an input. Take x squared at x=3 and nudge x by 0.001:',
    math: ['\\frac{3.001^2 - 3^2}{0.001} = 6.001 \\approx 6', '\\frac{d}{dx}x^2 = 2x = 6'], demo: ['x**2', { x: '3' }] },
  { title: 'What is the chain rule?', text: 'When steps are linked, multiply their rates of change. Here u = 3x+1 and y is u squared, at x=1 (so u=4):',
    math: ['\\frac{dy}{dx} = \\frac{dy}{du}\\cdot\\frac{du}{dx} = 8 \\times 3 = 24'], demo: ['(3*x+1)**2', { x: '1' }] },
  { title: 'What is automatic differentiation?', text: 'The program remembers every operation and applies its derivative rule for you. If an input is used twice, the contributions add. With x=2, y=5:',
    math: ['z = x y + x', '\\frac{\\partial z}{\\partial x} = y + 1 = 6', '\\frac{\\partial z}{\\partial y} = x = 2'], demo: ['x*y+x', { x: '2', y: '5' }] },
  { title: 'What is forward propagation?', text: 'Computing the output from the inputs, one step at a time. This is a single neuron:',
    math: ['x w = -1.2', 'x w + b = -0.2', '\\tanh(-0.2) \\approx -0.1974'], demo: neuron },
  { title: 'What is backpropagation?', text: 'Starting with gradient 1 at the output, apply the chain rule backwards. For the same neuron:',
    math: ['\\frac{\\partial o}{\\partial s} = 1 - o^2 \\approx 0.961', '\\frac{\\partial o}{\\partial w} = 0.961 \\times 1.5 \\approx 1.442', '\\frac{\\partial o}{\\partial x} = 0.961 \\times (-0.8) \\approx -0.769'], demo: neuron },
  { title: 'How does gradient descent work?', text: 'Move each parameter a small step against its gradient. Start at w=0 with learning rate 0.1:',
    math: ['L = (w-3)^2 = 9, \\quad \\frac{dL}{dw} = -6', 'w \\leftarrow 0 - 0.1(-6) = 0.6', 'L = (0.6-3)^2 = 5.76'], demo: ['(w-3)**2', { w: '0' }] },
  { title: 'How does a neural network learn?', text: 'It repeats four steps: forward pass, measure the loss, backward pass, update weights and biases. For target y=1 and score 0.2, the hinge loss asks for a higher score. Watch it happen in the Neural Network Lab.',
    math: ['L = \\max(0, 1 - y s) = 0.8', '\\frac{dL}{ds} = -y = -1'] },
];

export default function Learn({ onOpen }: { onOpen: Open }) {
  return (
    <div className="mx-auto flex max-w-2xl flex-col gap-3">
      {LESSONS.map((l, i) => (
        <details key={l.title} open={i === 0} className="rounded-xl border border-slate-800 bg-slate-900 p-4">
          <summary className="cursor-pointer font-semibold">{i + 1}. {l.title}</summary>
          <p className="my-2 text-slate-300">{l.text}</p>
          {l.math.map(m => <div key={m} dangerouslySetInnerHTML={{ __html: katex.renderToString(m, { displayMode: true }) }} />)}
          {l.demo && <button className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm" onClick={() => onOpen(...l.demo!)}>Try it in the graph</button>}
        </details>
      ))}
    </div>
  );
}
