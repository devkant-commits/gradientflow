import { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import dagre from '@dagrejs/dagre';
import { Graph, Trace, fmt } from '../api';
import { Mode, gradsAt } from '../playback';

const W = 150, H = 64;
const COLORS = { input: '#3b82f6', constant: '#64748b', op: '#f97316', output: '#22c55e' };

interface Props {
  trace: Trace; mode: Mode; step: number | null; duration: number;
  onSelect: (id: string | null) => void;
}

export default function GraphView({ trace, mode, step, duration, onSelect }: Props) {
  const graph = trace.graph;
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const svg = d3.select(ref.current!);
    svg.selectAll('*').remove();

    // dagre arranges the graph left to right without overlapping nodes
    const layout = new dagre.graphlib.Graph();
    layout.setGraph({ rankdir: 'LR', nodesep: 30, ranksep: 70 });
    layout.setDefaultEdgeLabel(() => ({}));
    graph.nodes.forEach(n => layout.setNode(n.id, { width: W, height: H }));
    graph.edges.forEach(e => layout.setEdge(e.source, e.target));
    dagre.layout(layout);
    const pos = new Map(graph.nodes.map(n => [n.id, { x: layout.node(n.id).x, y: layout.node(n.id).y }]));

    svg.append('defs').append('marker').attr('id', 'arrow').attr('viewBox', '0 0 10 10')
      .attr('refX', 9).attr('refY', 5).attr('markerWidth', 7).attr('markerHeight', 7).attr('orient', 'auto')
      .append('path').attr('d', 'M0,0L10,5L0,10Z').attr('fill', '#94a3b8');

    const root = svg.append('g');
    const edges = root.selectAll('path.edge').data(graph.edges).join('path')
      .attr('class', 'edge').attr('fill', 'none').attr('stroke', '#64748b')
      .attr('stroke-width', 1.5).attr('marker-end', 'url(#arrow)');
    const route = () => edges.attr('d', e => {
      const a = pos.get(e.source)!, b = pos.get(e.target)!;
      const x1 = a.x + W / 2, x2 = b.x - W / 2, m = (x1 + x2) / 2;
      return `M${x1},${a.y}C${m},${a.y} ${m},${b.y} ${x2},${b.y}`;
    });

    const nodes = root.selectAll<SVGGElement, Graph['nodes'][number]>('g.node').data(graph.nodes).join('g')
      .attr('class', 'node').style('cursor', 'pointer')
      .attr('transform', n => `translate(${pos.get(n.id)!.x},${pos.get(n.id)!.y})`);
    nodes.append('rect').attr('x', -W / 2).attr('y', -H / 2).attr('width', W).attr('height', H)
      .attr('rx', 12).attr('fill', '#111827').attr('stroke', n => COLORS[n.kind]).attr('stroke-width', 2);
    const text = (cls: string, y: number, fill: string, value: (n: Graph['nodes'][number]) => string) =>
      nodes.append('text').attr('class', cls).attr('y', y).attr('text-anchor', 'middle').attr('font-size', 12).attr('fill', fill).text(value);
    text('label', -12, '#f8fafc', n => (n.op ? `${n.id}  ${n.label}` : n.label));
    text('value', 5, '#cbd5e1', n => `value ${fmt(n.data)}`);
    text('grad', 22, '#f87171', n => `grad ${fmt(n.grad)}`);

    // hover keeps the node and its direct inputs bright
    nodes.on('mouseenter', (_, n) => {
      const near = new Set([n.id, ...n.parents]);
      nodes.attr('opacity', m => (near.has(m.id) ? 1 : 0.25));
      edges.attr('opacity', e => (e.target === n.id ? 1 : 0.15));
    }).on('mouseleave', () => { nodes.attr('opacity', 1); edges.attr('opacity', 1); })
      .on('click', (event, n) => { event.stopPropagation(); onSelect(n.id); });

    nodes.call(d3.drag<SVGGElement, Graph['nodes'][number]>()
      .subject((_, n) => pos.get(n.id)!)
      .on('drag', function (event, n) {
        pos.set(n.id, { x: event.x, y: event.y });
        d3.select(this).attr('transform', `translate(${event.x},${event.y})`);
        route();
      }));
    route();

    const zoom = d3.zoom<SVGSVGElement, unknown>().scaleExtent([0.05, 3])
      .on('zoom', e => root.attr('transform', e.transform));
    svg.call(zoom).on('click', () => onSelect(null));

    const { width = 1, height = 1 } = layout.graph();
    const box = ref.current!.getBoundingClientRect();
    const k = Math.min(1.2, (box.width - 40) / width, (box.height - 40) / height);
    svg.call(zoom.transform, d3.zoomIdentity.translate((box.width - width * k) / 2, (box.height - height * k) / 2).scale(k));
  }, [graph, onSelect]);

  // repaint for the current animation step without redoing the layout
  useEffect(() => {
    const svg = d3.select(ref.current!);
    svg.selectAll('.flow').interrupt().remove();
    const forward = mode === 'forward' && step !== null;
    const back = mode === 'backward' && step !== null;
    const active = step ? trace[mode][step - 1] : undefined;
    const waiting = new Set(forward ? trace.forward.slice(step!).map(s => s.node) : []);
    const grads = gradsAt(trace, step);
    // step 0 of the backward pass highlights the output
    const lit = active?.node ?? (back ? graph.nodes.find(n => n.kind === 'output')!.id : undefined);
    const color = back ? '#ef4444' : '#facc15';
    const nodes = svg.selectAll<SVGGElement, Graph['nodes'][number]>('g.node');
    nodes.select('.value').text(n => (waiting.has(n.id) ? 'value ?' : `value ${fmt(n.data)}`));
    nodes.select('.grad').text(n => (forward ? '' : `grad ${fmt(grads.get(n.id)!)}`));
    nodes.select('rect')
      .attr('stroke-width', n => (n.id === lit ? 6 : 2))
      .attr('stroke-dasharray', n => (waiting.has(n.id) ? '6 4' : null))
      .attr('fill', n => (n.id === lit ? (back ? '#3f1219' : '#1e293b') : '#111827'));

    const edges = svg.selectAll<SVGPathElement, Graph['edges'][number]>('path.edge');
    edges.attr('stroke', e => (e.target === active?.node ? color : '#64748b'))
      .attr('stroke-width', e => (e.target === active?.node ? 3 : 1.5));

    // forward: values flow into the node; backward: gradients flow out to its inputs
    edges.filter(e => e.target === active?.node).each(function (e) {
      const path = this;
      const label = 'updates' in active!
        ? `+${fmt(active.updates.find(u => u.node === e.source)!.contribution)}`
        : fmt(active!.inputs.find(i => i.node === e.source)!.data);
      const dot = d3.select(path.parentNode as SVGGElement).append('g').attr('class', 'flow').style('pointer-events', 'none');
      dot.append('circle').attr('r', 6).attr('fill', color);
      dot.append('text').attr('y', -10).attr('text-anchor', 'middle').attr('font-size', 13).attr('fill', back ? '#fca5a5' : '#fde68a').text(label);
      dot.transition().duration(duration * 0.7).attrTween('transform', () => t => {
        const p = path.getPointAtLength((back ? 1 - t : t) * path.getTotalLength());
        return `translate(${p.x},${p.y})`;
      }).remove();
    });
  }, [trace, mode, step, duration]);

  return <svg ref={ref} className="h-full w-full" />;
}
