import { useEffect, useRef, useState } from 'react';
import { ArrowDown, ArrowRight, ArrowUpRight, Check, ChevronDown, CircleHelp, Download, FileSpreadsheet, FlaskConical, LayoutDashboard, LoaderCircle, Microscope, Network, Plus, Upload, X } from 'lucide-react';
import MoleculeViewer from './components/MoleculeViewer';
import { Badge, Card, card, DescriptorChart, Empty, format, Lipinski, ProbabilityChart } from './components/Analytics';
import { batchPredict, compoundDetails, descriptorSpecs, examples, predict, structure, type ApiMode, type BatchRow, type CompoundDetails, type Prediction, type Structure } from './services/api';

const button = 'inline-flex min-h-11 items-center justify-center gap-2 rounded-xl px-4 text-sm transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-emerald-800 focus-visible:ring-offset-2 disabled:cursor-wait disabled:opacity-70';
const primary = `${button} bg-[#28543f] text-white hover:bg-[#193d2b]`;
const nav = ['Predict', 'Batch Analysis', 'Analytics', 'Model Info', 'Help'];

function ModelInfo() {
  return <div className="grid gap-5 md:grid-cols-2"><Card title="Weighted Random Forest" eyebrow="Existing model · unchanged"><p className="text-sm leading-7 text-slate-600">Four-class aqueous drug solubility classification using nine RDKit molecular descriptors. The trained Python model remains separate from this frontend.</p><dl className="mt-5 space-y-4 text-sm">{[['Task', 'Four-class classification'], ['Fingerprint', 'Morgan · radius 2 · 2048 bits'], ['Training compounds', '8,256 (metadata)'], ['Domain threshold', '0.333 (provisional)'], ['Evaluation metrics', 'Not supplied']].map(([k, v]) => <div key={k} className="flex flex-wrap justify-between gap-2 border-b border-[#e0e6d9] pb-3"><dt className="text-slate-600">{k}</dt><dd>{v}</dd></div>)}</dl></Card><Card title="A transparent scientific workflow" eyebrow="Model provenance"><p className="text-sm leading-7 text-slate-600">The original Random Forest is not replaced or reimplemented here. Connect the Python API to obtain trained-model probabilities and nearest-neighbour similarities from the compressed training dataset.</p><div className="mt-5 rounded-xl border border-[#d9cca6] bg-[#f3eedf] p-4 text-sm leading-6 text-[#705c2b]">Demonstration probabilities are fixed interface fixtures. They do not depend on molecular chemistry and must not be interpreted as predictions.</div><p className="mt-5 text-sm leading-7 text-slate-600">Solubility classes are project-defined categories. Computational outputs are not experimental measurements or clinical recommendations.</p></Card></div>;
}

export default function App() {
  const [page, setPage] = useState('Predict');
  const [mode, setMode] = useState<ApiMode>('backend');
  const [smiles, setSmiles] = useState(examples[0].smiles);
  const [result, setResult] = useState<Prediction | null>(null);
  const [molecularData, setMolecularData] = useState<Structure | null>(null);
  const [details, setDetails] = useState<CompoundDetails | null>(null);
  const [space, setSpace] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [batchError, setBatchError] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [rows, setRows] = useState<BatchRow[]>([]);
  const [batchBusy, setBatchBusy] = useState(false);
  const [lastRun, setLastRun] = useState('');
  const [viewerKey, setViewerKey] = useState(0);
  const input = useRef<HTMLTextAreaElement>(null);
  const request = useRef(0);
  const isWorkspace = page === 'Predict' || page === 'Analytics';
  useEffect(() => {
    let active = true;
    setDetails(null);
    const timeout = setTimeout(() => {
      if (smiles.trim()) compoundDetails(smiles.trim(), mode).then(d => { if (active) setDetails(d); }).catch(() => { if (active) setDetails(null); });
    }, 450);
    return () => { active = false; clearTimeout(timeout); };
  }, [smiles, mode]);
  const clearResults = () => { request.current++; setResult(null); setMolecularData(null); setError(''); setBusy(false); setLastRun(''); };
  const changeInput = (value: string) => { setSmiles(value); clearResults(); };
  const run = async () => {
    const id = ++request.current;
    setBusy(true); setError(''); setResult(null); setMolecularData(null);
    try {
      const [prediction, coordinates] = await Promise.all([predict(smiles.trim(), mode), structure(smiles.trim(), mode)]);
      if (id !== request.current) return;
      setResult(prediction); setMolecularData(coordinates); setViewerKey(k => k + 1); setLastRun(new Date().toLocaleTimeString());
    } catch (e) { if (id === request.current) setError(e instanceof Error ? e.message : 'Unable to process this molecule. Please retry.'); }
    finally { if (id === request.current) setBusy(false); }
  };
  const runBatch = async () => {
    if (!file) { setBatchError('Choose a CSV or Excel file first.'); return; }
    setBatchBusy(true); setBatchError(''); setRows([]);
    try { setRows(await batchPredict(file, mode)); } catch (e) { setBatchError(e instanceof Error ? e.message : 'Batch failed.'); }
    finally { setBatchBusy(false); }
  };
  const download = () => {
    const escape = (s: string) => `"${s.replace(/"/g, '""')}"`;
    const csv = ['Molecule,SMILES,Status,Predicted Class', ...rows.map(r => [r.name, r.smiles, r.status, r.predictedClass].map(escape).join(','))].join('\n');
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = `molymatrix-${mode}-results.csv`; anchor.click(); URL.revokeObjectURL(url);
  };
  return <div className="min-h-screen overflow-x-hidden bg-[#e5e9e0] font-sans text-[#284b3e] selection:bg-[#cbdbc3]">
    <header className="border-b border-[#ccd6c6] bg-[#edf0e7]/80 px-5 lg:px-8">
      <div className="mx-auto flex max-w-[1800px] flex-wrap items-center justify-between gap-x-6 gap-y-3 py-5">
        <button onClick={() => setPage('Predict')} className="flex min-h-11 items-center gap-3 text-left focus-visible:ring-2 focus-visible:ring-emerald-800" aria-label="Molymatrix dashboard"><span className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#2e5844] text-[#f2f5e9]"><Network size={27} strokeWidth={1.4} /></span><span><span className="block text-2xl font-semibold tracking-[-0.07em]">molymatrix<span className="text-[#8e9e64]">.</span></span><span className="block text-xs text-slate-600">Molecular intelligence platform</span></span></button>
        <nav aria-label="Main navigation" className="order-3 flex w-full gap-1 overflow-x-auto lg:order-none lg:w-auto">{nav.map(p => <button key={p} onClick={() => { setPage(p); if (p === 'Predict') setTimeout(() => input.current?.focus(), 50); }} aria-current={page === p ? 'page' : undefined} className={`${button} shrink-0 px-3 ${page === p ? 'bg-[#d9e2d0] font-medium text-[#254b39]' : 'text-slate-600 hover:bg-[#e1e7da]'}`}>{p === 'Dashboard' && <LayoutDashboard size={15} />}{p}</button>)}</nav>
        <div className="flex items-center gap-3"><span className="hidden text-xs text-slate-600 xl:block">Research workspace</span><span className="flex h-10 w-10 items-center justify-center rounded-full border border-[#bfcfb6] bg-[#d8e2cf] text-sm">MM</span></div>
      </div>
    </header>
    <main className="mx-auto max-w-[1800px] px-4 pb-7 pt-7 md:px-6 lg:px-8">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4"><div><p className="mb-2 text-xs uppercase tracking-[0.19em] text-[#58745b]">Discover. Understand. Predict.</p><h1 className="text-3xl font-normal tracking-[-0.05em] md:text-[36px]">{isWorkspace ? page === 'Analytics' ? 'Your molecule. Every dimension.' : 'Molecular intelligence, in focus.' : page === 'Batch Analysis' ? 'Big questions. Batch discoveries.' : page === 'Help' ? 'Your guide to molecular discovery.' : 'The science behind the prediction.'}</h1><p className="mt-2 text-sm text-slate-600">{isWorkspace ? 'Explore molecular structures and uncover the properties that matter.' : 'A transparent workflow, built for thoughtful research.'}</p></div><div className="flex items-center gap-2 text-xs"><span className="h-2 w-2 rounded-full bg-[#a68e4d]" />{mode === 'demo' ? 'Demonstration environment' : 'Python API · live model'}<span className="ml-2 rounded-md border border-[#c9d4bf] px-2 py-1">v1.0</span></div></div>
      <div className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#d6cba9] bg-[#f3efdf] px-4 py-3">
        <p className="flex min-w-0 items-start gap-2 text-sm leading-6 text-[#6b5a30]"><FlaskConical className="mt-1 h-4 w-4 shrink-0" aria-hidden="true" /><span>{mode === 'demo' ? <><strong className="font-medium">Demo mode.</strong> Probability results are demonstration data, not model predictions. Available descriptors are calculated locally with RDKit.</> : <><strong className="font-medium">Backend mode.</strong> Requests use the Python API endpoints. No mock results will be substituted if unavailable.</>}</span></p>
        <button disabled={busy || batchBusy} onClick={() => { setMode(mode === 'demo' ? 'backend' : 'demo'); clearResults(); setRows([]); setBatchError(''); }} className={`${button} shrink-0 border border-[#cdbf96] bg-[#faf7ed] text-[#6b5a30] hover:bg-white`} aria-pressed={mode === 'demo'}>{mode === 'demo' ? 'Use Python backend' : 'Enable demo mode'}<ArrowRight size={15} /></button>
      </div>
      {isWorkspace ? <>
        {page === 'Predict' && <div className="grid min-w-0 items-start gap-5 md:grid-cols-2 lg:grid-cols-[minmax(0,22fr)_minmax(0,48fr)_minmax(0,30fr)]">
          <aside className="flex min-w-0 flex-col gap-4">
            <Card title="Molecular input" eyebrow="01 / Define your molecule">
              <div className="mb-2 flex items-center justify-between"><label htmlFor="smiles" className="text-sm text-slate-600">SMILES notation</label><button onClick={() => changeInput('')} className="flex min-h-11 items-center gap-1 text-xs text-slate-600 hover:text-emerald-900" aria-label="Clear SMILES input"><X size={13} />Clear</button></div>
              <textarea ref={input} id="smiles" aria-invalid={!!error} aria-describedby={error ? 'input-error' : 'input-hint'} value={smiles} onChange={e => changeInput(e.target.value)} spellCheck={false} placeholder="Enter a molecular SMILES string…" className="min-h-24 w-full resize-y rounded-xl border border-[#c9d5c1] bg-[#eef2e8] p-3 font-mono text-sm leading-6 text-[#345546] outline-none focus:ring-2 focus:ring-emerald-800" />
              <p id="input-hint" className="mt-3 text-xs text-slate-600">Start with an example</p><div className="mt-1 flex flex-wrap gap-1">{examples.map(e => <button key={e.name} onClick={() => changeInput(e.smiles)} className="min-h-11 rounded-lg px-2 text-xs text-[#3f664d] underline decoration-[#b6c6ae] underline-offset-4 focus-visible:ring-2 focus-visible:ring-emerald-800">{e.name}</button>)}</div>
              <label htmlFor="model" className="mb-2 mt-3 block text-xs text-slate-600">Prediction model</label><div className="relative"><select id="model" className="min-h-11 w-full appearance-none rounded-xl border border-[#ccd7c4] bg-[#f0f3e9] py-2 pl-3 pr-8 text-sm outline-none focus:ring-2 focus:ring-emerald-800"><option>Weighted Random Forest</option></select><ChevronDown className="pointer-events-none absolute right-3 top-3.5 h-4 w-4" /></div>
              <button onClick={run} disabled={busy} className={`${primary} mt-5 w-full justify-between`}>{busy ? 'Processing molecule…' : 'Run Prediction'}{busy ? <LoaderCircle size={17} className="animate-spin motion-reduce:animate-none" /> : <ArrowRight size={17} />}</button>
              {error && <p id="input-error" role="alert" className="mt-3 rounded-lg border border-[#d7b9a8] bg-[#f5e9df] p-3 text-sm leading-6 text-[#844830]">{error}</p>}
              <p className="mt-3 text-xs leading-5 text-slate-600">SMILES validation powered by RDKit.<br />{lastRun ? `Last run · ${lastRun}` : 'Ready when you are.'}</p>
            </Card>
            <Card title="Molecular descriptors" eyebrow="The molecular fingerprint">
              <div className="-mt-2 mb-3"><Badge /></div><dl className="divide-y divide-[#dce3d4]">{descriptorSpecs.map(d => <div key={d.key} className="flex items-center justify-between gap-3 py-2.5 text-sm"><dt className="text-slate-600">{d.name}</dt><dd className="whitespace-nowrap text-right font-medium tabular-nums">{format((result?.descriptors || details?.descriptors)?.[d.key])}<span className="ml-1 text-xs font-normal text-slate-600">{d.unit}</span></dd></div>)}</dl><p className="mt-3 text-xs leading-5 text-slate-600">Local RDKit descriptors. BalabanJ is derived from the RDKit molecular graph. Unavailable values are —.</p>
            </Card>
          </aside>
          <section className="min-w-0 md:row-span-2 lg:row-span-1">
            <div className="overflow-hidden rounded-3xl border border-[#c7d5c1] bg-[#e1e8d9]">
              <MoleculeViewer key={viewerKey} data={molecularData} space={space} details={details} />
              <div className="mx-4 mb-4 rounded-2xl border border-white/70 bg-[#f6f8ee]/85 p-4"><div className="flex flex-wrap items-center justify-between gap-3"><div><h2 className="text-base font-medium">{result?.name || 'Your next discovery'} <span className="ml-2 text-xs font-normal text-slate-600">{molecularData ? `${molecularData.atoms.length} atoms displayed` : 'Molecular exploration'}</span></h2><p className="mt-1 text-xs text-slate-600">{molecularData ? 'Structure generated from the entered SMILES' : 'From a single structure to a world of insight.'}</p></div><div className="flex rounded-lg bg-[#e1e8d8] p-1" role="tablist" aria-label="Representation">{['Ball & stick', 'Space-filling'].map((s, i) => <button key={s} role="tab" aria-selected={space === !!i} onClick={() => setSpace(!!i)} className={`min-h-11 rounded-md px-3 text-xs focus-visible:ring-2 focus-visible:ring-emerald-800 ${space === !!i ? 'bg-[#fafbf4] shadow-sm' : 'text-slate-600'}`}>{s}</button>)}</div></div></div>
            </div>
            <div className="mt-4 flex flex-wrap items-center justify-between gap-3 px-2 text-xs text-slate-600"><span className="flex items-center gap-2"><span className="h-2 w-2 rounded-full bg-[#465854]" />Carbon<span className="ml-2 h-2 w-2 rounded-full bg-[#c65f55]" />Oxygen<span className="ml-2 h-2 w-2 rounded-full bg-[#547ca3]" />Nitrogen</span><span>Conventional element colours</span></div>
            <div className={`${card} mt-5 flex items-start gap-4 p-5`}><span className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#e3ebd9]"><Microscope size={20} strokeWidth={1.5} /></span><div><h3 className="text-sm font-medium">A closer look at your chemistry</h3><p className="mt-2 text-sm leading-6 text-slate-600">{molecularData?.source || 'The capsule is a visual introduction. Run a molecule to reveal its SMILES-derived structure, then rotate, zoom, and explore.'}</p><p className="mt-2 text-xs leading-5 text-slate-600">Touch: one finger rotates; two fingers pan and pinch to zoom. Keyboard: arrow keys rotate, + / − zoom, Home resets.</p></div></div>
          </section>
          <aside className="flex min-w-0 flex-col gap-4">
            <Card title="Prediction summary" eyebrow="02 / Molecular insights">
              <div className="mb-3 flex flex-wrap items-center gap-2"><span className="h-1.5 w-1.5 rounded-full bg-[#a68b45]" /><span className="text-xs uppercase tracking-widest text-[#7a693b]">{result ? 'Aqueous solubility' : 'Awaiting analysis'}</span>{result?.demonstration && <Badge demo />}</div>
              <p className="text-2xl tracking-tight">{result?.predictedClass || 'Ready to discover'}</p><p className="mt-2 text-sm leading-6 text-slate-600">{result ? (result.demonstration ? 'Demonstration classification · not a model prediction.' : 'Classification from the connected Python model.') : 'Enter a SMILES string and run a prediction to explore the results.'}</p>
              <dl className="mt-5 space-y-3 border-t border-[#dce3d4] pt-4 text-sm"><div className="flex flex-wrap justify-between gap-2"><dt className="text-slate-600">Model</dt><dd>Weighted Random Forest</dd></div><div className="flex justify-between gap-2"><dt className="text-slate-600">{result?.demonstration ? 'Demo probability' : 'Prediction probability'}</dt><dd className="font-medium">{result ? `${result.probabilities.find(p => p.name === result.predictedClass)?.value ?? '—'}%` : '—'}</dd></div><div className="flex justify-between gap-2"><dt className="text-slate-600">Structural domain</dt><dd>{result?.applicability.withinDomain == null ? 'Unavailable' : result.applicability.withinDomain ? 'Within domain' : 'Outside domain'}</dd></div></dl>
            </Card>
            <Card title="Solubility class probabilities"><ProbabilityChart result={result} compact /></Card>
            <Card title="Drug-likeness" eyebrow="Lipinski screening"><Lipinski result={result} /></Card>
            <Card title="Descriptor profile"><DescriptorChart result={result} compact /></Card>
          </aside>
        </div>}
        <div className="mb-5 mt-10 flex flex-wrap items-end justify-between gap-3"><div><p className="mb-2 text-xs uppercase tracking-[0.15em] text-[#58745b]">Beyond the structure</p><h2 className="text-2xl tracking-tight">A deeper understanding.</h2></div><span className="flex items-center gap-2 text-xs text-slate-600"><ArrowDown size={14} />Your molecular analysis, in detail</span></div>
        <div className="grid gap-5 md:grid-cols-2">
          <Card title="Prediction probability analysis" eyebrow="01 / Classification"><ProbabilityChart result={result} /></Card>
          <Card title="Molecular descriptor analysis" eyebrow="02 / Molecular properties"><DescriptorChart result={result} /></Card>
          <Card title="Structural applicability domain" eyebrow="03 / Model familiarity">
            <div className="flex items-end justify-between gap-3"><div><p className="text-sm text-slate-600">Nearest-neighbour Tanimoto similarity</p><p className="mt-4 text-4xl font-light tracking-tight">{format(result?.applicability.similarity)}</p></div><span className="rounded-full bg-[#e8ecdf] px-3 py-1.5 text-xs">{result?.applicability.withinDomain == null ? 'Requires Python backend' : result.applicability.withinDomain ? 'Within domain' : 'Outside domain'}</span></div><div className="relative mb-3 mt-6 h-2 rounded-full bg-[#dce5d3]"><span className="absolute -top-1 h-4 border-l-2 border-[#a38b48]" style={{ left: '33.3%' }} />{result?.applicability.similarity != null && <span className="block h-full rounded-full bg-[#497865]" style={{ width: `${result.applicability.similarity * 100}%` }} />}</div><div className="flex justify-between text-xs text-slate-600"><span>0 · Less familiar</span><span>Threshold 0.333</span><span>1 · More familiar</span></div><p className="mt-5 text-sm leading-6 text-slate-600">Structural similarity indicates familiarity with the training data, not a calibrated probability of correctness. No similarity score is fabricated in demo mode.</p>
          </Card>
          <Card title="Drug-likeness assessment" eyebrow="04 / Lipinski Rule of Five"><Lipinski result={result} /></Card>
        </div>
        <div className={`${card} mt-5 flex flex-wrap items-center justify-between gap-5 p-6`}><div className="flex items-start gap-4"><Network className="mt-1 h-6 w-6 shrink-0" /><div><h2 className="text-base font-medium">Built on the original Weighted Random Forest.</h2><p className="mt-2 text-sm text-slate-600">9 descriptors · 4 solubility classes · Morgan fingerprints · Evaluation metrics not supplied</p></div></div><button onClick={() => setPage('Model Info')} className={`${button} border border-[#c5d2ba] hover:bg-[#e9efdf]`}>Explore the model<ArrowUpRight size={16} /></button></div>
      </> : page === 'Model Info' ? <ModelInfo /> : page === 'Batch Analysis' ? <div className="grid items-start gap-5 lg:grid-cols-[1fr_2fr]">
        <Card title="Batch molecular analysis" eyebrow="Scale your exploration"><p className="mb-5 text-sm leading-6 text-slate-600">Upload CSV or Excel with a <code>SMILES</code> column and an optional <code>Molecule</code> column. Demo mode validates rows locally; it does not generate model predictions.</p><label htmlFor="batch-file" className="flex min-h-44 cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-[#aebfa3] bg-[#eaf0e1] p-5 text-center"><Upload size={25} className="mb-3" /><span className="text-sm">{file?.name || 'Choose your molecular dataset'}</span><span className="mt-2 text-xs text-slate-600">CSV, XLSX or XLS · max 5 MB · 100 demo rows</span></label><input id="batch-file" type="file" accept=".csv,.xlsx,.xls" disabled={batchBusy} className="mt-4 w-full text-sm file:mr-3 file:min-h-11 file:rounded-lg file:border-0 file:bg-[#dce6d3] file:px-3 file:text-[#294d3a]" onChange={e => { setFile(e.target.files?.[0] || null); setRows([]); setBatchError(''); }} /><button disabled={batchBusy} onClick={runBatch} className={`${primary} mt-5 w-full`}>{batchBusy ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <FileSpreadsheet size={17} />}{batchBusy ? 'Processing…' : 'Run Batch Analysis'}</button>{batchError && <p role="alert" className="mt-4 text-sm text-[#844830]">{batchError}</p>}</Card>
        <Card title="Batch results" eyebrow={mode === 'demo' ? 'Local validation · no model predictions' : 'Python backend results'}>{rows.length ? <><div className="mb-5 flex items-center justify-between"><p className="text-sm">{rows.length} molecules processed</p><button className={`${button} border border-[#ccd8c3]`} onClick={download}><Download size={16} />Export CSV</button></div><div className="overflow-x-auto"><table className="w-full text-left text-sm"><thead className="border-b border-[#cbd7c0] text-slate-600"><tr>{['Input label','Identified compound','Formula / CID','Status','Prediction','Class probabilities','Max similarity','Domain'].map(h => <th key={h} className="p-3 font-medium">{h}</th>)}</tr></thead><tbody>{rows.map((r, i) => <tr key={i} className="border-b border-[#e0e6d9] align-top"><td className="p-3">{r.name}<div className="mt-1 max-w-48 break-all font-mono text-xs text-slate-500">{r.smiles}</div></td><td className="p-3"><div className="font-medium">{r.identifiedName}</div><div className="mt-1 text-xs text-slate-500">{r.chemicalName}</div></td><td className="p-3">{r.formula}<div className="mt-1 text-xs text-slate-500">{r.pubchemCid ? `PubChem CID ${r.pubchemCid}` : 'No CID match'}</div></td><td className="p-3">{r.status}</td><td className="p-3 font-medium">{r.predictedClass}</td><td className="min-w-48 p-3">{r.probabilities.length ? r.probabilities.map(prob => <div key={prob.name} className="flex justify-between gap-3 text-xs"><span>{prob.name}</span><span className="tabular-nums">{prob.value.toFixed(2)}%</span></div>) : '—'}</td><td className="p-3 tabular-nums">{r.maxSimilarity == null ? '—' : r.maxSimilarity.toFixed(3)}</td><td className="p-3">{r.withinDomain == null ? 'Unavailable' : r.withinDomain ? 'Within domain' : 'Outside domain'}<div className="mt-1 text-xs text-slate-500">{r.domainThreshold == null ? '' : `Threshold ${r.domainThreshold.toFixed(3)}`}</div></td></tr>)}</tbody></table></div></> : <Empty message="Your batch results will appear here after processing a file." />}</Card>
      </div> : <div className="grid gap-5 md:grid-cols-2"><Card title="From SMILES to insight" eyebrow="Getting started"><ol className="space-y-5">{['Enter a valid SMILES string or choose an example.', 'Choose demonstration mode or connect your Python API.', 'Run Prediction and watch the capsule reveal your structure.', 'Rotate, zoom, and review the available scientific analytics.'].map((s, i) => <li key={s} className="flex items-start gap-3 text-sm leading-6"><span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[#e1ead7] text-xs">{i + 1}</span>{s}</li>)}</ol><button onClick={() => setPage('Predict')} className={`${primary} mt-7`}>Start an exploration<ArrowRight size={16} /></button></Card><Card title="Ready for your Python backend" eyebrow="API integration"><p className="text-sm leading-7 text-slate-600">The dedicated service layer in <code>src/services/api.ts</code> separates local demonstration logic from live HTTP requests. Streamlit alone does not expose these REST routes; mount a Python API alongside your existing model.</p><div className="mt-5 space-y-3">{['/api/predict', '/api/batch-predict', '/api/molecule/structure'].map(p => <div key={p} className="flex flex-wrap gap-3 rounded-lg bg-[#eaf0e2] px-3 py-3 font-mono text-sm"><span className="text-emerald-800">POST</span>{p}</div>)}</div><p className="mt-5 text-sm leading-6 text-slate-600">See README.md for request/response contracts, local setup, demo limitations, and deployment integration.</p></Card></div>}
      <footer className="mt-8 flex flex-wrap items-center justify-between gap-4 border-t border-[#cad5c1] pt-5 text-xs text-slate-600"><span className="flex items-center gap-2"><Network size={15} />MOLYMATRIX<span className="mx-2">/</span>Small molecules. Infinite possibilities.</span><span className="flex items-center gap-2"><CircleHelp size={14} />For research exploration. Not for clinical use.</span></footer>
    </main>
  </div>;
}
