import os
import json
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, AllChem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "aqueous_solubility_model.joblib"
METADATA_PATH = BASE_DIR / "applicability_domain_metadata.json"
TRAINING_PATH = BASE_DIR / "training_dataset.csv.xz"

app = FastAPI(
    title="Molymatrix API",
    version="1.0.0",
    description="Python prediction API for the Molymatrix molecular property platform.",
)

# Set FRONTEND_ORIGINS to a comma-separated list of trusted frontend origins
# when deploying (for example: https://your-molymatrix-site.vercel.app).
origins = [
    origin.strip()
    for origin in os.getenv("FRONTEND_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

FEATURE_NAMES = [
    "MolLogP",
    "MolWt",
    "BalabanJ",
    "TPSA",
    "NumHeteroatoms",
    "NumAromaticRings",
    "NumRotatableBonds",
    "NumHAcceptors",
    "NumHDonors",
]
MODEL_NAME = "Weighted Random Forest"
MAX_SMILES_LENGTH = 2000
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_BATCH_ROWS = 500


class PredictRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES_LENGTH)
    model: str = "weighted_random_forest"


class StructureRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES_LENGTH)


class IdentifyRequest(BaseModel):
    smiles: str = Field(min_length=1, max_length=MAX_SMILES_LENGTH)


@lru_cache(maxsize=1)
def load_resources():
    for path in (MODEL_PATH, METADATA_PATH, TRAINING_PATH):
        if not path.exists():
            raise RuntimeError(f"Required backend file is missing: {path.name}")

    bundle = joblib.load(MODEL_PATH)
    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    training_df = pd.read_csv(TRAINING_PATH, compression="xz")

    if not isinstance(bundle, dict) or not {
        "model", "label_encoder", "feature_names"
    }.issubset(bundle):
        raise RuntimeError("The model bundle is missing required objects.")

    smiles_column = next(
        (c for c in training_df.columns if c.strip().lower() in {"smiles", "canonical smiles"}),
        None,
    )
    if smiles_column is None:
        raise RuntimeError("Training data has no SMILES column.")

    generator = GetMorganGenerator(
        radius=int(metadata.get("radius", 2)),
        fpSize=int(metadata.get("fingerprint_size", 2048)),
    )
    fingerprints = []
    for value in training_df[smiles_column].dropna().astype(str):
        mol = Chem.MolFromSmiles(value)
        if mol is not None:
            fingerprints.append(generator.GetFingerprint(mol))

    if not fingerprints:
        raise RuntimeError("No valid training fingerprints could be generated.")

    return bundle, metadata, generator, fingerprints


def parse_molecule(smiles: str):
    if not isinstance(smiles, str) or not smiles.strip():
        raise HTTPException(status_code=422, detail="Please provide a non-empty SMILES string.")
    if len(smiles) > MAX_SMILES_LENGTH:
        raise HTTPException(status_code=422, detail="SMILES string exceeds the 2,000-character limit.")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        raise HTTPException(status_code=422, detail="Invalid SMILES string.")
    return mol


def calculate_descriptors(mol):
    values = {
        "MolLogP": float(Descriptors.MolLogP(mol)),
        "MolWt": float(Descriptors.MolWt(mol)),
        "BalabanJ": float(Descriptors.BalabanJ(mol)),
        "TPSA": float(rdMolDescriptors.CalcTPSA(mol)),
        "NumHeteroatoms": int(Lipinski.NumHeteroatoms(mol)),
        "NumAromaticRings": int(Lipinski.NumAromaticRings(mol)),
        "NumRotatableBonds": int(Lipinski.NumRotatableBonds(mol)),
        "NumHAcceptors": int(Lipinski.NumHAcceptors(mol)),
        "NumHDonors": int(Lipinski.NumHDonors(mol)),
    }
    return values


def compound_name(smiles: str) -> str:
    examples = {
        "CC(=O)Oc1ccccc1C(=O)O": "Aspirin",
        "Cn1c(=O)c2c(ncn2C)n(C)c1=O": "Caffeine",
        "CCO": "Ethanol",
        "CC(C)Cc1ccc(C(C)C(=O)O)cc1": "Ibuprofen",
    }
    return examples.get(smiles, "Custom molecule")


@lru_cache(maxsize=512)
def pubchem_identify(canonical_smiles: str) -> dict[str, Any]:
    """Resolve a canonical SMILES against PubChem PUG REST. Returns None-like fallback on no match."""
    endpoint = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/IUPACName,MolecularFormula/JSON"
    payload = urllib.parse.urlencode({"smiles": canonical_smiles}).encode("utf-8")
    request = urllib.request.Request(
        endpoint, data=payload,
        headers={"Content-Type": "application/x-www-form-urlencoded", "User-Agent": "Molymatrix/1.0 (chemical identification)"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=6) as response:
            properties = json.loads(response.read().decode("utf-8"))["PropertyTable"]["Properties"][0]
        cid = int(properties["CID"])
        iupac_name = str(properties.get("IUPACName") or "")
        formula = str(properties.get("MolecularFormula") or "")
        common_name = ""
        synonyms_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/synonyms/JSON"
        synonyms_request = urllib.request.Request(
            synonyms_url, headers={"User-Agent": "Molymatrix/1.0 (chemical identification)"}
        )
        try:
            with urllib.request.urlopen(synonyms_request, timeout=5) as response:
                synonym_data = json.loads(response.read().decode("utf-8"))
            synonyms = synonym_data["InformationList"]["Information"][0].get("Synonym", [])
            # PubChem's synonym list commonly places the preferred/common name near the top.
            candidates = [str(value).strip() for value in synonyms if str(value).strip()]
            common_name = next((value for value in candidates if len(value) <= 80 and not value.upper().startswith(("CID", "CHEBI:")) and "=" not in value), "")
        except Exception:
            pass
        if not common_name:
            common_name = iupac_name or "Custom molecule"
        return {"name": common_name, "chemicalName": iupac_name or common_name, "formula": formula, "cid": cid, "source": "PubChem"}
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 404):
            return {}
        raise


def identify_compound(smiles: str) -> dict[str, Any]:
    mol = parse_molecule(smiles)
    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    try:
        return pubchem_identify(canonical)
    except Exception:
        # Compound naming is an enrichment feature; prediction remains independent of PubChem uptime.
        return {}


def applicability(mol):
    _, metadata, generator, training_fps = load_resources()
    query_fp = generator.GetFingerprint(mol)
    similarities = DataStructs.BulkTanimotoSimilarity(query_fp, training_fps)
    max_similarity = float(max(similarities)) if similarities else 0.0
    threshold = float(metadata["provisional_threshold"])
    return {
        "similarity": max_similarity,
        "threshold": threshold,
        "withinDomain": max_similarity >= threshold,
    }


def run_prediction(smiles: str) -> dict[str, Any]:
    mol = parse_molecule(smiles)
    bundle, _, _, _ = load_resources()
    descriptors = calculate_descriptors(mol)
    feature_names = bundle.get("feature_names", FEATURE_NAMES)
    row = pd.DataFrame([[descriptors[name] for name in feature_names]], columns=feature_names)

    model = bundle["model"]
    encoder = bundle["label_encoder"]
    probabilities = model.predict_proba(row)[0]
    labels = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))

    probability_items = [
        {"name": str(label), "value": float(probability * 100.0)}
        for label, probability in zip(labels, probabilities)
    ]
    # Sort only for display; preserve all actual class probabilities.
    probability_items.sort(key=lambda item: item["value"], reverse=True)

    domain = applicability(mol)
    return {
        "smiles": smiles,
        "name": compound_name(smiles),
        "demonstration": False,
        "predictedClass": probability_items[0]["name"],
        "probabilities": probability_items,
        "descriptors": descriptors,
        "applicability": domain,
        "model": str(bundle.get("model_name", MODEL_NAME)),
    }


@app.get("/health")
def health():
    try:
        load_resources()
        return {"status": "ok", "model": MODEL_NAME}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Backend resources unavailable: {exc}")


@app.post("/api/molecule/identify")
def molecule_identify(request: IdentifyRequest):
    mol = parse_molecule(request.smiles.strip())
    formula = rdMolDescriptors.CalcMolFormula(mol)
    result = identify_compound(request.smiles.strip())
    if result:
        # RDKit's formula is calculated from the exact submitted structure.
        result["formula"] = formula
        return result
    return {
        "name": "Custom molecule",
        "chemicalName": "Unidentified compound",
        "formula": formula,
        "cid": None,
        "source": "RDKit fallback",
    }


@app.post("/api/predict")
def predict(request: PredictRequest):
    try:
        return run_prediction(request.smiles.strip())
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


@app.post("/api/molecule/structure")
def molecule_structure(request: StructureRequest):
    mol = parse_molecule(request.smiles)
    # Add explicit hydrogens for geometry generation, then optimize a conformer.
    mol_with_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    status = AllChem.EmbedMolecule(mol_with_h, params)
    if status != 0:
        raise HTTPException(status_code=422, detail="Could not generate a 3D conformer for this molecule.")

    optimization = "ETKDGv3 conformer"
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_with_h):
            AllChem.MMFFOptimizeMolecule(mol_with_h, maxIters=300)
            optimization = "RDKit ETKDGv3 + MMFF94 optimization"
        else:
            AllChem.UFFOptimizeMolecule(mol_with_h, maxIters=300)
            optimization = "RDKit ETKDGv3 + UFF optimization"
    except Exception:
        # Keep the valid embedded conformer if force-field optimization is unavailable.
        optimization = "RDKit ETKDGv3 conformer (unoptimized)"

    conformer = mol_with_h.GetConformer()
    atoms = []
    for atom in mol_with_h.GetAtoms():
        position = conformer.GetAtomPosition(atom.GetIdx())
        atoms.append({
            "element": atom.GetSymbol(),
            "position": [float(position.x), float(position.y), float(position.z)],
        })

    bonds = [
        {
            "from": bond.GetBeginAtomIdx(),
            "to": bond.GetEndAtomIdx(),
            "order": float(bond.GetBondTypeAsDouble()),
        }
        for bond in mol_with_h.GetBonds()
    ]
    return {"atoms": atoms, "bonds": bonds, "source": optimization}


@app.post("/api/batch-predict")
async def batch_predict(file: UploadFile = File(...)):
    filename = (file.filename or "").lower()
    if not filename.endswith((".csv", ".xlsx", ".xls")):
        raise HTTPException(status_code=415, detail="Upload a CSV or Excel file.")
    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 5 MB upload limit.")

    try:
        from io import BytesIO
        buffer = BytesIO(raw)
        if filename.endswith(".csv"):
            df = pd.read_csv(buffer)
        else:
            df = pd.read_excel(buffer)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not read the uploaded file: {exc}")

    smiles_column = next(
        (c for c in df.columns if str(c).strip().lower() == "smiles"),
        None,
    )
    name_column = next(
        (c for c in df.columns if str(c).strip().lower() == "molecule"),
        None,
    )
    if smiles_column is None:
        raise HTTPException(status_code=422, detail="The input file must contain a SMILES column.")
    if len(df) == 0:
        raise HTTPException(status_code=422, detail="The uploaded file contains no data rows.")
    if len(df) > MAX_BATCH_ROWS:
        raise HTTPException(status_code=413, detail=f"Batch limit is {MAX_BATCH_ROWS} rows.")

    results = []
    for _, row in df.iterrows():
        smiles = "" if pd.isna(row[smiles_column]) else str(row[smiles_column]).strip()
        name = "Unnamed" if name_column is None or pd.isna(row[name_column]) else str(row[name_column])
        try:
            result = run_prediction(smiles)
            # Compound identification is enrichment only: prediction remains available
            # even if PubChem is slow or unavailable.
            identity = identify_compound(smiles)
            results.append({
                "smiles": smiles,
                "name": name,
                "identifiedName": identity.get("name") or "Custom molecule",
                "chemicalName": identity.get("chemicalName") or "Unidentified compound",
                "formula": rdMolDescriptors.CalcMolFormula(parse_molecule(smiles)),
                "pubchemCid": identity.get("cid"),
                "identificationSource": identity.get("source") or "RDKit fallback",
                "status": "Success",
                "predictedClass": result["predictedClass"],
                "probabilities": result["probabilities"],
                "maxSimilarity": result["applicability"]["similarity"],
                "domainThreshold": result["applicability"]["threshold"],
                "withinDomain": result["applicability"]["withinDomain"],
            })
        except Exception as exc:
            detail = exc.detail if isinstance(exc, HTTPException) else str(exc)
            results.append({
                "smiles": smiles,
                "name": name,
                "identifiedName": "Unidentified",
                "chemicalName": "—",
                "formula": "—",
                "pubchemCid": None,
                "identificationSource": "Unavailable",
                "status": str(detail),
                "predictedClass": "Not predicted",
                "probabilities": [],
                "maxSimilarity": None,
                "domainThreshold": None,
                "withinDomain": None,
            })
    return results
