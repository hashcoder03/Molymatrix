import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Check, FlaskConical, Info } from 'lucide-react';
import { descriptorSpecs, type Prediction } from '../services/api';
import type { ReactNode } from 'react';

export const card = 'min-w-0 rounded-2xl border border-[#d0d9cc] bg-[#f8f9f2] shadow-[0_3px_12px_#27463303]';
export function Card({ title, eyebrow, children, className = '' }: { title: string; eyebrow?: string; children: ReactNode; className?: string }) {
  return <section className={`${card} p-5 ${className}`}>{eyebrow && <p className="mb-2 text-xs uppercase tracking-[0.15em] text-emerald-800">{eyebrow}</p>}<h2 className="mb-5 text-base font-medium tracking-tight">{title}</h2>{children}</section>;
}
export function Badge({ demo }: { demo?: boolean }) {
  return <span className={`inline-flex rounded-full border px-2.5 py-1 text-xs ${demo ? 'border-[#d6c99e] bg-[#f1ead7] text-[#705c26]' : 'border-[#b5cfbf] bg-[#e3eee4] text-emerald-900'}`}>{demo ? 'Demo data' : 'RDKit calculated'}</span>;
}
export function ProbabilityChart({ result, compact = false }: { result: Prediction | null; compact?: boolean }) {
  if (!result) return <Empty message="Run a prediction to view class probabilities." />;
  return <><div className="mb-3 flex items-center justify-between text-xs text-slate-600"><span>Class probability (%)</span>{result.demonstration && <Badge demo />}</div><div className={compact ? 'h-[190px] w-full' : 'h-[250px] w-full'} role="img" aria-label={`Class probabilities${result.demonstration ? ', demonstration only' : ''}: ${result.probabilities.map(p => `${p.name} ${p.value}%`).join(', ')}`}>
    <ResponsiveContainer width="100%" height="100%">
      <BarChart data={result.probabilities} layout="vertical" margin={{ left: 0, right: 28, bottom: 5 }}>
        <CartesianGrid stroke="#dbe3d7" horizontal={false} strokeDasharray="3 5" />
        <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 12, fill: '#536358' }} tickLine={false} axisLine={false} unit="%" ticks={[0, 50, 100]} />
        <YAxis type="category" dataKey="name" width={106} tick={{ fontSize: 12, fill: '#40534a' }} tickLine={false} axisLine={false} />
        <Tooltip cursor={{ fill: '#e6ece1' }} formatter={v => [`${v}%`, result.demonstration ? 'Demo probability' : 'Probability']} contentStyle={{ borderRadius: 12, borderColor: '#cbd7c8', fontSize: 14, background: '#fafbf6' }} />
        <Bar dataKey="value" radius={[0, 5, 5, 0]} barSize={compact ? 15 : 22} label={{ position: 'right', fill: '#354e40', fontSize: 12, formatter: (v: unknown) => `${v}%` }}>
          {result.probabilities.map(p => <Cell key={p.name} fill={p.name === result.predictedClass ? '#a88c45' : '#497865'} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  </div></>;
}
export function DescriptorChart({ result, compact = false }: { result: Prediction | null; compact?: boolean }) {
  if (!result) return <Empty message="Calculated descriptor profiles will appear here." />;
  const rows = descriptorSpecs.map(d => ({ ...d, value: result.descriptors[d.key], normalized: result.descriptors[d.key] == null ? 0 : Math.min(100, Math.abs(result.descriptors[d.key]!) / d.max * 100) }));
  return <div className="space-y-3">{rows.map(d => <div key={d.key} className="group relative" title={`${d.name}: ${d.value ?? 'unavailable'} ${d.unit}. Independent scale: 0–${d.max}; negative values use absolute magnitude.`}><div className={`mb-1.5 flex items-center justify-between gap-2 ${compact ? 'text-xs' : 'text-sm'}`}><span className="text-slate-600">{d.short}</span><span className="whitespace-nowrap font-medium tabular-nums">{format(d.value)} <span className="text-xs font-normal text-slate-600">{d.unit}</span></span></div><div className="h-1.5 overflow-hidden rounded-full bg-[#e3e9dd]"><div className="h-full rounded-full bg-[#568672] style-transition" style={{ width: `${d.normalized}%` }} /></div></div>)}<p className="pt-2 text-xs leading-5 text-slate-600">Independent reference scales, not a shared physical axis. Hover rows for ranges. “—” means unavailable in this RDKit build.</p></div>;
}
export function Empty({ message }: { message: string }) {
  return <div className="flex min-h-32 flex-col items-center justify-center rounded-xl border border-dashed border-[#c9d5c5] bg-[#edf1e7]/60 p-5 text-center"><FlaskConical className="mb-3 h-6 w-6 text-emerald-800" aria-hidden="true" /><p className="max-w-xs text-sm leading-6 text-slate-600">{message}</p></div>;
}
export function format(value: number | null | undefined) { return value == null ? '—' : Number.isInteger(value) ? String(value) : value.toFixed(2); }
export function Lipinski({ result }: { result: Prediction | null }) {
  const checks = [{ key: 'MolWt', label: 'Molecular weight ≤ 500', limit: 500 }, { key: 'MolLogP', label: 'MolLogP ≤ 5', limit: 5 }, { key: 'NumHAcceptors', label: 'H-bond acceptors ≤ 10', limit: 10 }, { key: 'NumHDonors', label: 'H-bond donors ≤ 5', limit: 5 }];
  return <div className="space-y-4">{checks.map(c => {
    const value = result?.descriptors[c.key], available = value != null;
    return <div key={c.key} className="flex items-center gap-3 text-sm"><span className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full ${available && value <= c.limit ? 'bg-[#e0ecdf] text-emerald-800' : 'bg-[#ececdf] text-slate-600'}`}>{available && value <= c.limit ? <Check size={15} /> : <Info size={15} />}</span><span className="flex-1 text-slate-600">{c.label}</span><span>{available ? `${format(value)} · ${value <= c.limit ? 'Pass' : 'Outside'}` : '—'}</span></div>;
  })}<p className="border-t border-[#dce3d5] pt-4 text-xs leading-5 text-slate-600">Calculated screening rules only. Passing does not establish efficacy, safety, bioavailability, or experimental drug properties.</p></div>;
}
