# GradientFlow

An interactive visualizer for backpropagation, built on [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).

![Demo GIF placeholder](docs/screenshots/demo.gif)

## Features
- Computational graph with zoom, pan, drag, hover highlighting and a node inspector
- Forward and backward pass animations with play, pause, step, reset and speed
- Math playground: `+ - * / **`, ReLU, tanh
- Neural network lab: live MLP training, decision boundary, loss curve, weights
- Eight short lessons with equations

## Architecture
```mermaid
flowchart LR
  UI[React + D3] -->|/api| API[FastAPI]
  API --> Parser[Safe parser] --> Engine[micrograd Value graph]
  Engine --> NX[NetworkX extraction] --> API
  API --> Train[Training sessions] --> MLP[micrograd MLP]
```

## Stack
Python, micrograd, NetworkX, FastAPI; React, TypeScript, Tailwind CSS, D3, dagre, Framer Motion, KaTeX.

## Run locally
Needs Python 3.9+ and Node.js 18+. No environment variables are required.

    cd backend
    pip install -r requirements.txt
    uvicorn app.main:app --reload

In a second terminal:

    cd frontend
    npm install
    npm run dev

Open http://localhost:5173

## Test
    cd backend && python -m pytest
    cd frontend && npm run build

## Structure
    backend/micrograd/   original engine.py and nn.py
    backend/app/         parser, graph extraction, traces, training, API
    backend/tests/
    frontend/src/        React app
    docs/screenshots/

## The math
Each operation stores a local derivative rule. Backpropagation visits nodes in reverse topological order and accumulates
`grad(input) += grad(output) * d(output)/d(input)`. Training uses hinge loss and gradient descent: `p -= lr * grad(p)`.
Gradients are tested against finite differences.

## Screenshots
_Add `graph.png`, `playground.png` and `network.png` to `docs/screenshots/`._

## Limitations
- `tanh` is an added extension; the original engine does not include it.
- The lab's dataset is 2D: 2-4 inputs are features of x and y, with 1 or 2 outputs.
- Training sessions are kept in memory and reset when the server restarts.

## Attribution and license
micrograd is by Andrej Karpathy, MIT License. This project is MIT licensed, see `LICENSE`.
