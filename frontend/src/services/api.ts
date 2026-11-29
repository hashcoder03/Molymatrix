import initRDKit, { type MainModule } from '@rdkit/rdkit';
import wasmUrl from '@rdkit/rdkit/RDKit_minimal.wasm?url';
import { read, utils } from 'xlsx';

export type ApiMode = 'demo' | 'backend';
export type Structure = {
  atoms: { element: string; position: [number, number, number] }[];
  bonds: { from: number; to: number; order: number }[];
  source: string;
};
export type Prediction = {
  smiles: string;
  name: string;
  demonstration: boolean;
  predictedClass: string;
  probabilities: { name: string; value: number }[];
  descriptors: Record<string, number | null>;
  applicability: { similarity: number | null; threshold: number; withinDomain: boolean | null };
  model: string;
};
export type BatchRow = { smiles: string; name: string; identifiedName: string; chemicalName: string; formula: string; pubchemCid: number | null; identificationSource: string; status: string; predictedClass: string; probabilities: { name: string; value: number }[]; maxSimilarity: number | null; domainThreshold: number | null; withinDomain: boolean | null };
export type CompoundDetails = { name: string; chemicalName: string; formula: string; descriptors: Record<string, number | null>; cid?: number | null; identificationSource?: string };
export const examples = [
  { name: 'Aspirin', chemicalName: 'Acetylsalicylic acid', smiles: 'CC(=O)Oc1ccccc1C(=O)O' },
  { name: 'Caffeine', chemicalName: '1,3,7-Trimethylxanthine', smiles: 'Cn1c(=O)c2c(ncn2C)n(C)c1=O' },
  { name: 'Ethanol', chemicalName: 'Ethanol', smiles: 'CCO' },
  { name: 'Ibuprofen', chemicalName: '2-(4-Isobutylphenyl)propanoic acid', smiles: 'CC(C)Cc1ccc(C(C)C(=O)O)cc1' },
];
export const descriptorSpecs = [
  { key: 'MolWt', name: 'Molecular weight', short: 'Mol. weight', unit: 'g/mol', max: 500 },
  { key: 'MolLogP', name: 'MolLogP', short: 'MolLogP', unit: '', max: 5 },
  { key: 'BalabanJ', name: 'BalabanJ', short: 'BalabanJ', unit: '', max: 5 },
  { key: 'TPSA', name: 'TPSA', short: 'TPSA', unit: 'Å²', max: 140 },
  { key: 'NumHeteroatoms', name: 'Heteroatoms', short: 'Heteroatoms', unit: '', max: 15 },
  { key: 'NumAromaticRings', name: 'Aromatic rings', short: 'Aromatic rings', unit: '', max: 6 },
  { key: 'NumRotatableBonds', name: 'Rotatable bonds', short: 'Rotatable bonds', unit: '', max: 10 },
  { key: 'NumHAcceptors', name: 'H-bond acceptors', short: 'H-bond acceptors', unit: '', max: 10 },
  { key: 'NumHDonors', name: 'H-bond donors', short: 'H-bond donors', unit: '', max: 5 },
];
let toolkit: Promise<MainModule> | undefined;
const rdkit = () => toolkit ??= initRDKit({ locateFile: () => wasmUrl }).catch(e => { toolkit = undefined; throw e; });

async function molecule(smiles: string) {
  if (!smiles.trim()) throw new Error('Enter a SMILES string before running a prediction.');
  if (smiles.length > 2000) throw new Error('Please use a SMILES string under 2,000 characters.');
  let kit: MainModule;
  try { kit = await rdkit(); } catch { throw new Error('The local chemistry engine could not load. Please retry.'); }
  let mol;
  try { mol = kit.get_mol(smiles); } catch { throw new Error('Invalid SMILES. Check atom symbols, brackets, and ring closures.'); }
  if (!mol || !mol.is_valid()) { mol?.delete(); throw new Error('Invalid SMILES. Check atom symbols, brackets, and ring closures.'); }
  return mol;
}
export async function validateSmiles(smiles: string) {
  const mol = await molecule(smiles);
  mol.delete();
}

// Balaban J uses bond-order-weighted shortest-path distance sums.
// Disconnected structures have no single connected-graph index here.
function balaban(molblock: string): number | null {
  const lines = molblock.split('\n');
  const n = Number(lines[3].slice(0, 3)), m = Number(lines[3].slice(3, 6));
  if (!n || !m) return n > 1 ? null : 0;
  if (n > 256) return null; // Bound cubic graph work in the browser.
  const distance = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => i === j ? 0 : Infinity));
  const edges = lines.slice(4 + n, 4 + n + m).map(line => {
    const a = Number(line.slice(0, 3)) - 1, b = Number(line.slice(3, 6)) - 1;
    const order = Number(line.slice(6, 9));
    distance[a][b] = distance[b][a] = 1 / (order === 4 ? 1.5 : order);
    return [a, b];
  });
  for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    distance[i][j] = Math.min(distance[i][j], distance[i][k] + distance[k][j]);
  }
  const sums = distance.map(row => row.reduce((sum, x) => sum + x, 0));
  if (sums.some(s => !Number.isFinite(s))) return null;
  return m / (m - n + 2) * edges.reduce((sum, [a, b]) => sum + 1 / Math.sqrt(sums[a] * sums[b]), 0);
}

export async function compoundDetails(smiles: string, mode: ApiMode = 'demo'): Promise<CompoundDetails> {
  const mol = await molecule(smiles);
  try {
    const calculated = JSON.parse(mol.get_descriptors()) as Record<string, number>;
    const aliases: Record<string, string[]> = {
      MolWt: ['amw', 'MolWt'], MolLogP: ['CrippenClogP', 'MolLogP'],
      TPSA: ['tpsa', 'TPSA'], NumHAcceptors: ['NumHBA', 'NumHAcceptors'],
      NumHDonors: ['NumHBD', 'NumHDonors'],
    };
    const descriptors = Object.fromEntries(descriptorSpecs.map(d => {
      const key = (aliases[d.key] || [d.key]).find(k => Number.isFinite(calculated[k]));
      return [d.key, key ? calculated[key] : null];
    }));
    // MinimalLib does not expose BalabanJ: derive it from RDKit's aromatic graph.
    if (descriptors.BalabanJ == null) {
      mol.convert_to_aromatic_form();
      descriptors.BalabanJ = balaban(mol.get_molblock(JSON.stringify({ kekulize: false })));
    }
    const json = JSON.parse(mol.get_json());
    const defaults = json.defaults?.atom || { z: 6, impHs: 0 };
    const symbols = 'H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og'.split(' ');
    const counts: Record<string, number> = {};
    for (const atom of json.molecules[0].atoms) {
      const symbol = symbols[(atom.z ?? defaults.z) - 1] || '?';
      counts[symbol] = (counts[symbol] || 0) + 1;
      counts.H = (counts.H || 0) + (atom.impHs ?? defaults.impHs ?? 0);
    }
    const ordered = Object.keys(counts).filter(s => counts[s] > 0).sort((a, b) => {
      const rank = (s: string) => s === 'C' && counts.C ? 0 : s === 'H' && counts.C ? 1 : 2;
      return rank(a) - rank(b) || a.localeCompare(b);
    });
    const formula = ordered.map(s => s + (counts[s] > 1 ? counts[s] : '')).join('');
    const example = examples.find(e => e.smiles === smiles);
    const local: CompoundDetails = { name: example?.name || 'Custom molecule', chemicalName: example?.chemicalName || 'SMILES-derived compound', formula, descriptors };
    if (mode === 'backend') {
      try {
        const identified = await post<{ name: string; chemicalName: string; formula: string; cid: number | null; source: string }>('/api/molecule/identify', { smiles });
        return { ...local, name: identified.name || local.name, chemicalName: identified.chemicalName || local.chemicalName, formula: identified.formula || local.formula, cid: identified.cid, identificationSource: identified.source };
      } catch {
        // Keep locally calculated descriptors and a transparent fallback if PubChem is unavailable.
      }
    }
    return local;
  } finally { mol.delete(); }
}

// Same-origin by default. Set baseUrl when mounting behind a different API gateway.
const baseUrl = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
async function post<T>(path: string, body: object | FormData): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      method: 'POST',
      headers: body instanceof FormData ? undefined : { 'Content-Type': 'application/json' },
      body: body instanceof FormData ? body : JSON.stringify(body),
      signal: AbortSignal.timeout(30000),
    });
  } catch { throw new Error('Python backend unavailable. Connect your API or enable demonstration mode.'); }
  if (!response.ok || !response.headers.get('content-type')?.includes('application/json')) {
    throw new Error(response.status === 422 ? 'The backend rejected this SMILES or file. Check your input.' : 'Python backend unavailable. No prediction has been generated.');
  }
  return response.json() as Promise<T>;
}

export async function predict(smiles: string, mode: ApiMode): Promise<Prediction> {
  await validateSmiles(smiles);
  if (mode === 'backend') return post<Prediction>('/api/predict', { smiles, model: 'weighted_random_forest' });
  const details = await compoundDetails(smiles);
    // Fixed UI fixtures, deliberately NOT model inference or chemical estimates.
    const probabilities = [
      { name: 'Highly soluble', value: 8 }, { name: 'Soluble', value: 18 },
      { name: 'Slightly soluble', value: 62 }, { name: 'Poorly soluble', value: 12 },
    ];
    return {
      smiles, name: examples.find(e => e.smiles === smiles)?.name || 'Custom molecule',
      demonstration: true, predictedClass: 'Slightly soluble', probabilities, descriptors: details.descriptors,
      applicability: { similarity: null, threshold: 0.333, withinDomain: null },
      model: 'Weighted Random Forest',
    };
}

export async function structure(smiles: string, mode: ApiMode): Promise<Structure> {
  if (mode === 'backend') return post<Structure>('/api/molecule/structure', { smiles });
  const mol = await molecule(smiles);
  try {
    mol.set_new_coords();
    const lines = mol.get_molblock().split('\n');
    const count = Number(lines[3].slice(0, 3)), bondCount = Number(lines[3].slice(3, 6));
    const atoms: Structure['atoms'] = lines.slice(4, 4 + count).map(l => ({
      element: l.slice(31, 34).trim(),
      position: [Number(l.slice(0, 10)), Number(l.slice(10, 20)), Number(l.slice(20, 30))],
    }));
    const bonds = lines.slice(4 + count, 4 + count + bondCount).map(l => ({
      from: Number(l.slice(0, 3)) - 1, to: Number(l.slice(3, 6)) - 1, order: Number(l.slice(6, 9)),
    }));
    return { atoms, bonds, source: 'RDKit planar coordinates · interactive 3D rendering; not an optimized conformer' };
  } finally { mol.delete(); }
}

export async function batchPredict(file: File, mode: ApiMode): Promise<BatchRow[]> {
  if (!/\.(csv|xlsx|xls)$/i.test(file.name)) throw new Error('Choose a CSV or Excel file.');
  if (file.size > 5 * 1024 * 1024) throw new Error('Please upload a file smaller than 5 MB.');
  if (mode === 'backend') {
    const form = new FormData(); form.append('file', file);
    return post<BatchRow[]>('/api/batch-predict', form);
  }
  const workbook = read(await file.arrayBuffer(), { type: 'array' });
  const rows = utils.sheet_to_json<Record<string, unknown>>(workbook.Sheets[workbook.SheetNames[0]]);
  if (!rows.length || !Object.keys(rows[0]).some(k => k.trim().toLowerCase() === 'smiles')) throw new Error('The file must contain a SMILES column and at least one data row.');
  if (rows.length > 100) throw new Error('Demonstration batches support up to 100 rows.');
  return Promise.all(rows.map(async row => {
    const key = Object.keys(row).find(k => k.trim().toLowerCase() === 'smiles')!;
    const smiles = String(row[key] || '');
    try {
      await validateSmiles(smiles);
      return { smiles, name: String(row.Molecule || 'Unnamed'), identifiedName: 'Not identified · demo mode', chemicalName: '—', formula: '—', pubchemCid: null, identificationSource: 'Demo mode', status: 'Valid · demo only', predictedClass: 'Not predicted', probabilities: [], maxSimilarity: null, domainThreshold: null, withinDomain: null };
    } catch (e) { return { smiles, name: String(row.Molecule || 'Unnamed'), identifiedName: 'Not identified · demo mode', chemicalName: '—', formula: '—', pubchemCid: null, identificationSource: 'Demo mode', status: e instanceof Error ? e.message : 'Invalid input', predictedClass: 'Not predicted', probabilities: [], maxSimilarity: null, domainThreshold: null, withinDomain: null }; }
  }));
}
