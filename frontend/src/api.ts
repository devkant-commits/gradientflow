export interface GNode {
  id: string; label: string; kind: 'input' | 'constant' | 'op' | 'output';
  op: string; data: number; grad: number; parents: string[]; children: string[];
}
export interface Graph { nodes: GNode[]; edges: { source: string; target: string }[] }

export interface Step { node: string; op: string; inputs: { node: string; data: number }[]; result: number }
export interface Update { node: string; local: number; incoming: number; contribution: number; total: number }
export interface BackStep { node: string; op: string; updates: Update[] }
export interface Trace { graph: Graph; forward: Step[]; backward: BackStep[] }

export const fmt = (v: number) => String(Number(v.toPrecision(5)));

export async function fetchGraph(expression: string, variables: Record<string, number>): Promise<Trace> {
  const res = await fetch('/api/graph', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expression, variables }),
  });
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Request failed. Is the backend running?');
  }
  return body;
}
