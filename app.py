import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolDescriptors
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

BASE = Path(__file__).parent

st.set_page_config(
    page_title="Molymatrix | Molecular Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------- Futuristic dark UI -------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root {
 --bg:#080b13; --surface:#111725; --surface2:#151e2e; --line:rgba(255,255,255,.085);
 --cyan:#63e6dc; --lime:#c8f169; --purple:#a78bfa; --muted:#8d9aaf; --text:#f4f6fb;
}
html,body,[data-testid="stAppViewContainer"] {
 background:
  radial-gradient(ellipse at 8% 2%,rgba(99,230,220,.10),transparent 28%),
  radial-gradient(ellipse at 94% 8%,rgba(167,139,250,.11),transparent 26%),
  #080b13;
 color:var(--text);font-family:'DM Sans',sans-serif;
}
[data-testid="stHeader"]{background:rgba(8,11,19,.76);backdrop-filter:blur(14px)}
[data-testid="stSidebar"]{
 background:linear-gradient(180deg,#111827,#0a0f19);
 border-right:1px solid var(--line);
}
[data-testid="stSidebar"] *{font-family:'DM Sans',sans-serif}
.block-container{max-width:1480px;padding-top:2.1rem;padding-bottom:3rem}
.hero{
 position:relative;overflow:hidden;padding:34px 38px;border:1px solid rgba(99,230,220,.18);
 border-radius:26px;
 background:linear-gradient(115deg,rgba(22,38,51,.98),rgba(24,25,46,.96) 62%,rgba(31,25,53,.96));
 margin:0 0 26px;box-shadow:0 18px 60px rgba(0,0,0,.22),inset 0 1px rgba(255,255,255,.05);
}
.hero:after{
 content:"";position:absolute;width:290px;height:290px;right:-80px;top:-150px;border-radius:50%;
 border:1px solid rgba(99,230,220,.22);box-shadow:0 0 0 28px rgba(99,230,220,.035),0 0 0 58px rgba(167,139,250,.035);
}
.eyebrow{color:var(--cyan);font-size:.69rem;letter-spacing:.19em;font-weight:700;text-transform:uppercase}
.hero h1{font-family:'Space Grotesk',sans-serif;font-size:clamp(2.5rem,5vw,4rem);font-weight:700;
 letter-spacing:-.055em;color:#fff;margin:.45rem 0 .25rem}
.hero p{color:#b3bdcc;font-size:1.02rem;margin:0;max-width:650px}
.hero .hero-chip{display:inline-block;margin-top:18px;padding:7px 12px;border-radius:999px;
 background:rgba(99,230,220,.09);border:1px solid rgba(99,230,220,.22);color:#aaf6ee;
 font-size:.72rem;letter-spacing:.08em}
.metric{background:linear-gradient(145deg,#172335,#111827);border:1px solid var(--line);
 border-radius:19px;padding:19px;margin:8px 0;box-shadow:0 10px 30px rgba(0,0,0,.12)}
.metric small{color:#a0aec0;letter-spacing:.11em;font-size:.67rem}
.metric strong{display:block;color:var(--lime);font-family:'Space Grotesk',sans-serif;
 font-size:1.55rem;margin-top:7px;letter-spacing:-.03em}
div[data-testid="stTextInput"] input{
 background:#101827;color:#f4f6fb;border:1px solid rgba(99,230,220,.24);
 border-radius:13px;min-height:48px
}
div[data-testid="stTextInput"] input:focus{border-color:var(--cyan);box-shadow:0 0 0 2px rgba(99,230,220,.10)}
div.stButton>button,div.stDownloadButton>button{
 background:linear-gradient(105deg,#6ce4d7,#b9ed75);color:#081116;border:0;
 border-radius:12px;font-weight:700;min-height:46px;transition:all .2s ease;
 box-shadow:0 8px 24px rgba(99,230,220,.13)
}
div.stButton>button:hover,div.stDownloadButton>button:hover{
 transform:translateY(-2px);box-shadow:0 12px 30px rgba(99,230,220,.22);color:#081116
}
[data-testid="stTabs"]{border-bottom:1px solid var(--line)}
[data-testid="stTabs"] button{color:#9ca9bb;font-weight:600;padding-bottom:13px}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--cyan);border-bottom:2px solid var(--cyan)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:14px;overflow:hidden}
[data-testid="stFileUploader"] section{background:#101827;border:1px dashed rgba(99,230,220,.3);border-radius:16px}
[data-testid="stMetric"]{background:#121b2a;border:1px solid var(--line);border-radius:16px;padding:13px}
.stAlert{border-radius:14px}
h1,h2,h3{font-family:'Space Grotesk',sans-serif;letter-spacing:-.035em}
hr{border-color:var(--line)}
footer{visibility:hidden}
</style>
""", unsafe_allow_html=True)


# ------------------------- Model and dataset -------------------------
@st.cache_resource
def load_resources():
    bundle = joblib.load(BASE / "aqueous_solubility_model.joblib")
    training = pd.read_csv(BASE / "training_dataset.csv")
    with open(BASE / "applicability_domain_metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    return bundle, training, metadata


try:
    bundle, training_df, metadata = load_resources()
    model = bundle["model"]
    encoder = bundle["label_encoder"]
    feature_names = list(bundle["feature_names"])
    threshold = float(metadata["provisional_threshold"])
except Exception as exc:
    st.error(f"Could not load model resources: {exc}")
    st.stop()


# ------------------------- Descriptors -------------------------
def calc_descriptors(smiles):
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        raise ValueError("Invalid SMILES string.")
    values = {
        "MolLogP": Descriptors.MolLogP(mol),
        "MolWt": Descriptors.MolWt(mol),
        "BalabanJ": Descriptors.BalabanJ(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "NumHeteroatoms": Lipinski.NumHeteroatoms(mol),
        "NumAromaticRings": Lipinski.NumAromaticRings(mol),
        "NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
        "NumHAcceptors": Lipinski.NumHAcceptors(mol),
        "NumHDonors": Lipinski.NumHDonors(mol),
    }
    missing = [name for name in feature_names if name not in values]
    if missing:
        raise ValueError(f"Missing descriptor definitions: {missing}")
    frame = pd.DataFrame([[values[name] for name in feature_names],], columns=feature_names)
    return mol, frame


# ------------------------- Applicability domain -------------------------
smiles_col = next(
    (c for c in training_df.columns if c.strip().lower() in {"smiles", "canonical smiles"}),
    None,
)
if smiles_col is None:
    st.error("No SMILES column found in training_dataset.csv.")
    st.stop()


@st.cache_resource
def build_fingerprints(smiles_values):
    generator = GetMorganGenerator(radius=2, fpSize=2048)
    fingerprints = []
    for smi in smiles_values:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fingerprints.append(generator.GetFingerprint(mol))
    if not fingerprints:
        raise ValueError("No valid training SMILES found.")
    return generator, fingerprints


try:
    generator, training_fps = build_fingerprints(
        tuple(training_df[smiles_col].dropna().astype(str))
    )
except Exception as exc:
    st.error(f"Could not prepare structural reference fingerprints: {exc}")
    st.stop()


def predict(smiles):
    mol, descriptors = calc_descriptors(smiles)
    probabilities = model.predict_proba(descriptors)[0]
    labels = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))
    probability_df = pd.DataFrame({
        "Solubility Class": labels,
        "Probability (%)": probabilities * 100,
    }).sort_values("Probability (%)", ascending=False).reset_index(drop=True)

    fingerprint = generator.GetFingerprint(mol)
    similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, training_fps)
    max_similarity = float(max(similarities)) if similarities else 0.0

    return {
        "mol": mol,
        "canonical": Chem.MolToSmiles(mol),
        "descriptors": descriptors,
        "probabilities": probability_df,
        "predicted": str(probability_df.iloc[0]["Solubility Class"]),
        "similarity": max_similarity,
        "domain": "Within structural domain" if max_similarity >= threshold else "Outside structural domain",
    }


# ------------------------- 3D conformer and viewer -------------------------
def render_3d(mol, height=440):
    """Generate an RDKit conformer and show it in an interactive 3Dmol.js viewer."""
    mol3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol3d, params) != 0:
        raise ValueError("RDKit could not generate a 3D conformer.")
    if AllChem.MMFFHasAllMoleculeParams(mol3d):
        AllChem.MMFFOptimizeMolecule(mol3d, maxIters=300)
    else:
        AllChem.UFFOptimizeMolecule(mol3d, maxIters=300)

    molblock_js = json.dumps(Chem.MolToMolBlock(mol3d))
    return f"""
    <div style="height:{height}px;border:1px solid #28536d;border-radius:15px;
      overflow:hidden;background:radial-gradient(circle at 50% 35%,#17314b,#08111e 75%);">
      <div style="position:absolute;z-index:2;padding:12px;color:#65e4ff;
        font:600 11px Arial;letter-spacing:2px;">3D MOLECULAR VIEWER</div>
      <div id="mmviewer" style="width:100%;height:100%;"></div>
    </div>
    <script src="https://3Dmol.org/build/3Dmol-min.js"></script>
    <script>
      const el=document.getElementById('mmviewer');
      const v=$3Dmol.createViewer(el,{{backgroundColor:'0x08111e',antialias:true}});
      v.addModel({molblock_js},'mol');
      v.setStyle({{}},{{stick:{{radius:0.16,colorscheme:'Jmol'}},
                       sphere:{{scale:0.24,colorscheme:'Jmol'}}}});
      v.zoomTo(); v.zoom(1.15); v.render();
      window.addEventListener('resize',()=>v.resize());
    </script>
    """


# ------------------------- Sidebar and hero -------------------------
with st.sidebar:
    st.markdown("## 🧬 MOLYMATRIX")
    st.markdown('<p class="eyebrow">SYSTEM CONSOLE</p>', unsafe_allow_html=True)
    st.success("Weighted Random Forest loaded")
    st.caption("Aqueous solubility classification")
    st.caption(f"{len(feature_names)} molecular descriptors")
    st.caption(f"{len(training_fps):,} valid training fingerprints")
    st.metric("Provisional similarity threshold", f"{threshold:.3f}")
    st.divider()
    st.caption("Research prototype · Computational estimates only")

st.markdown("""
<div class="hero">
  <div class="eyebrow">MOLECULAR INTELLIGENCE PLATFORM &nbsp; / &nbsp; RESEARCH EDITION</div>
  <h1>MOLYMATRIX<span style="color:#63e6dc">.</span></h1>
  <p>Explore molecular space. Predict properties. Turn chemical structures into actionable insight.</p>
  <span class="hero-chip">✦ AI-POWERED MOLECULAR ANALYSIS &nbsp; · &nbsp; 3D STRUCTURE VIEWER</span>
</div>
""", unsafe_allow_html=True)

single, batch, insights, about = st.tabs([
    "◈  Molecular Lab", "▦  Batch Screening", "◉  Model Insights", "ⓘ  About"
])


# ------------------------- Single prediction -------------------------
with single:
    st.markdown('<p class="eyebrow">01 / SINGLE MOLECULE ANALYSIS</p>', unsafe_allow_html=True)
    st.header("Molecular prediction workspace")
    st.markdown(
        '<p class="muted">Enter a SMILES string to estimate solubility and inspect a generated 3D conformer.</p>',
        unsafe_allow_html=True,
    )

    with st.form("predict_form"):
        smiles = st.text_input("MOLECULAR SMILES", placeholder="Example: CCO")
        run = st.form_submit_button("▶  RUN MOLECULAR ANALYSIS", use_container_width=True)

    if run:
        try:
            result = predict(smiles)
            left, right = st.columns([1.1, 0.9], gap="large")
            with left:
                st.markdown("### 3D molecular geometry")
                try:
                    components.html(render_3d(result["mol"]), height=450, scrolling=False)
                except Exception as exc:
                    st.warning(f"3D viewer could not be generated: {exc}")
                st.caption("Computed conformer, not an experimentally determined structure.")
                st.markdown("**Canonical SMILES**")
                st.code(result["canonical"])
            with right:
                st.markdown("### Model output")
                st.markdown(
                    f'<div class="metric"><small>PREDICTED SOLUBILITY CLASS</small>'
                    f'<strong>{result["predicted"]}</strong></div>',
                    unsafe_allow_html=True,
                )
                st.metric("Maximum Tanimoto similarity", f'{result["similarity"]:.3f}')
                if result["similarity"] >= threshold:
                    st.success(result["domain"])
                else:
                    st.warning("Outside structural domain. Prediction may be less reliable.")

            st.markdown("### Class probability distribution")
            st.dataframe(
                result["probabilities"].style.format({"Probability (%)": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("### Molecular descriptors")
            st.dataframe(
                result["descriptors"].T.rename(columns={0: "Value"}),
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")


# ------------------------- Batch prediction -------------------------
with batch:
    st.markdown('<p class="eyebrow">02 / HIGH-THROUGHPUT SCREENING</p>', unsafe_allow_html=True)
    st.header("Batch molecular screening")
    st.caption("Upload CSV or Excel with a SMILES column. An optional Molecule or Name column is supported.")
    uploaded = st.file_uploader("UPLOAD COMPOUND LIBRARY", type=["csv", "xlsx"])

    if uploaded:
        try:
            df = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
            st.dataframe(df.head(), use_container_width=True)
            if "SMILES" not in df.columns:
                st.error("The input file must contain a column named SMILES.")
            elif st.button("▶  SCREEN COMPOUND LIBRARY", use_container_width=True):
                rows = []
                progress = st.progress(0)
                for i, row in df.iterrows():
                    name = row.get("Molecule", row.get("Name", f"Compound {i + 1}"))
                    try:
                        result = predict(row["SMILES"])
                        record = {
                            "Molecule": name,
                            "SMILES": row["SMILES"],
                            "Predicted Class": result["predicted"],
                            "Max Similarity": round(result["similarity"], 3),
                            "Domain Status": result["domain"],
                            "Status": "Success",
                        }
                        for _, p in result["probabilities"].iterrows():
                            record[f'{p["Solubility Class"]} (%)'] = round(float(p["Probability (%)"]), 2)
                    except Exception as exc:
                        record = {
                            "Molecule": name,
                            "SMILES": str(row["SMILES"]),
                            "Predicted Class": "Not predicted",
                            "Status": str(exc),
                        }
                    rows.append(record)
                    progress.progress((i + 1) / max(len(df), 1))

                results = pd.DataFrame(rows)
                st.dataframe(results, use_container_width=True, hide_index=True)
                st.download_button(
                    "↓  DOWNLOAD CSV RESULTS",
                    results.to_csv(index=False).encode("utf-8"),
                    file_name="molymatrix_batch_predictions.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        except Exception as exc:
            st.error(f"Could not read uploaded file: {exc}")


# ------------------------- Model insights -------------------------
with insights:
    st.markdown('<p class="eyebrow">03 / MODEL TRANSPARENCY</p>', unsafe_allow_html=True)
    st.header("Model insights")
    c1, c2, c3 = st.columns(3)
    c1.metric("Model", "Weighted RF")
    c2.metric("Input features", len(feature_names))
    c3.metric("Training compounds", f"{len(training_df):,}")

    st.markdown("### Molecular descriptors")
    st.dataframe(pd.DataFrame({"Descriptor": feature_names}), use_container_width=True, hide_index=True)

    st.markdown("### Applicability-domain reference")
    st.write(
        f"Morgan radius: **{metadata.get('radius', 2)}** · "
        f"Fingerprint size: **{metadata.get('fingerprint_size', 2048)} bits**"
    )
    st.write(f"Provisional similarity threshold: **{threshold:.3f}**")
    st.warning(
        "This threshold is a structural-familiarity heuristic, not a validated boundary "
        "of prediction accuracy or a calibrated confidence score."
    )

    evaluation_path = BASE / "model_evaluation.json"
    if evaluation_path.exists():
        try:
            with open(evaluation_path, encoding="utf-8") as f:
                st.markdown("### Saved evaluation summary")
                st.json(json.load(f))
        except Exception:
            st.info("Evaluation summary could not be displayed.")
    else:
        st.info("Add model_evaluation.json to the repository to display evaluation metrics.")


# ------------------------- About -------------------------
with about:
    st.markdown('<p class="eyebrow">04 / PLATFORM INFORMATION</p>', unsafe_allow_html=True)
    st.header("About Molymatrix")
    st.write(
        "Molymatrix is a machine-learning research prototype for molecular property prediction. "
        "Its first application estimates aqueous drug-solubility classes from nine RDKit-derived "
        "molecular descriptors."
    )
    st.markdown("""
    **Current capabilities**
    - SMILES validation and canonicalization
    - RDKit molecular descriptor calculation
    - Weighted Random Forest classification
    - Four project-defined solubility classes
    - Morgan-fingerprint structural similarity screening
    - Generated 3D conformer visualization
    - CSV and Excel batch screening
    """)
    st.warning(
        "Research-use prototype. Predictions are computational estimates, not experimental "
        "measurements or clinical recommendations. The model does not explicitly account for "
        "pH, temperature, salt form, polymorphism, or other experimental conditions."
    )

st.markdown("---")
st.markdown(
    '<p style="text-align:center;color:#71869d;font-size:.78rem;">'
    'MOLYMATRIX · MOLECULAR INTELLIGENCE PLATFORM · RESEARCH PROTOTYPE</p>',
    unsafe_allow_html=True,
)
