
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, Draw
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Molymatrix | Molecular Intelligence",
    page_icon="🧬",
    layout="wide"
)

st.title("🧬 MOLYMATRIX")
st.caption("Molecular Intelligence Platform")
st.markdown("### AI-powered Aqueous Drug Solubility Prediction")

BASE_DIR = Path(__file__).parent


# --------------------------------------------------
# LOAD MODEL AND SUPPORTING FILES
# --------------------------------------------------

@st.cache_resource
def load_resources():

    bundle = joblib.load(BASE_DIR / "aqueous_solubility_model.joblib")

    with open(
        BASE_DIR / "applicability_domain_metadata.json",
        "r"
    ) as file:
        metadata = json.load(file)

    training_df = pd.read_csv(BASE_DIR / "training_dataset.csv")

    return bundle, metadata, training_df


try:
    bundle, metadata, training_df = load_resources()

    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    feature_names = bundle["feature_names"]

    similarity_threshold = metadata["provisional_threshold"]

except Exception as error:
    st.error(f"Could not load project files: {error}")
    st.stop()


# --------------------------------------------------
# MOLECULAR DESCRIPTOR CALCULATION
# --------------------------------------------------

def calculate_descriptors(smiles):

    mol = Chem.MolFromSmiles(str(smiles))

    if mol is None:
        raise ValueError("Invalid SMILES string.")

    descriptors = {
        "MolLogP": Descriptors.MolLogP(mol),
        "MolWt": Descriptors.MolWt(mol),
        "BalabanJ": Descriptors.BalabanJ(mol),
        "TPSA": rdMolDescriptors.CalcTPSA(mol),
        "NumHeteroatoms": Lipinski.NumHeteroatoms(mol),
        "NumAromaticRings": Lipinski.NumAromaticRings(mol),
        "NumRotatableBonds": Lipinski.NumRotatableBonds(mol),
        "NumHAcceptors": Lipinski.NumHAcceptors(mol),
        "NumHDonors": Lipinski.NumHDonors(mol)
    }

    descriptor_df = pd.DataFrame(
        [[descriptors[name] for name in feature_names]],
        columns=feature_names
    )

    return mol, descriptor_df


# --------------------------------------------------
# APPLICABILITY DOMAIN
# --------------------------------------------------

@st.cache_resource
def load_training_fingerprints(smiles_values):

    generator = GetMorganGenerator(
        radius=2,
        fpSize=2048
    )

    fingerprints = []

    for smiles in smiles_values:

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is not None:
            fingerprints.append(generator.GetFingerprint(mol))

    return generator, fingerprints


smiles_column = next(
    (
        col for col in training_df.columns
        if col.strip().lower() in ["smiles", "canonical smiles"]
    ),
    None
)

if smiles_column is None:
    st.error("No SMILES column found in training_dataset.csv.")
    st.stop()

generator, training_fingerprints = load_training_fingerprints(
    tuple(training_df[smiles_column].dropna().astype(str))
)


def assess_applicability_domain(mol):

    query_fp = generator.GetFingerprint(mol)

    similarities = DataStructs.BulkTanimotoSimilarity(
        query_fp,
        training_fingerprints
    )

    max_similarity = max(similarities)

    return max_similarity, (
        "Within structural domain"
        if max_similarity >= similarity_threshold
        else "Outside structural domain"
    )


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_solubility(smiles):

    mol, descriptor_df = calculate_descriptors(smiles)

    probabilities = model.predict_proba(descriptor_df)[0]

    class_labels = label_encoder.inverse_transform(
        model.classes_.astype(int)
    )

    probability_df = pd.DataFrame({
        "Solubility Class": class_labels,
        "Probability (%)": probabilities * 100
    }).sort_values(
        "Probability (%)",
        ascending=False
    ).reset_index(drop=True)

    max_similarity, domain_status = assess_applicability_domain(mol)

    return {
        "Molecule": mol,
        "Canonical SMILES": Chem.MolToSmiles(mol),
        "Predicted Class": probability_df.iloc[0]["Solubility Class"],
        "Probabilities": probability_df,
        "Descriptors": descriptor_df,
        "Similarity": max_similarity,
        "Domain Status": domain_status
    }


# --------------------------------------------------
# APPLICATION INTERFACE
# --------------------------------------------------

tab1, tab2, tab3 = st.tabs([
    "Single Prediction",
    "Batch Prediction",
    "About Molymatrix"
])


# --------------------------------------------------
# SINGLE MOLECULE PREDICTION
# --------------------------------------------------

with tab1:

    st.subheader("Predict Molecular Solubility")

    smiles_input = st.text_input(
        "Enter molecular SMILES",
        placeholder="Example: CCO"
    )

    if st.button("Predict Solubility", type="primary"):

        if not smiles_input.strip():
            st.warning("Please enter a SMILES string.")

        else:

            try:

                result = predict_solubility(smiles_input)

                col1, col2 = st.columns(2)

                with col1:

                    st.markdown("#### Molecular Structure")

                    image = Draw.MolToImage(
                        result["Molecule"],
                        size=(400, 300)
                    )

                    st.image(image, width="stretch")

                    st.write("Canonical SMILES:")
                    st.code(result["Canonical SMILES"])

                with col2:

                    st.markdown("#### Prediction Result")

                    st.success(
                        f"Predicted class: {result['Predicted Class']}"
                    )

                    st.metric(
                        "Maximum structural similarity",
                        f"{result['Similarity']:.3f}"
                    )

                    if result["Similarity"] >= similarity_threshold:
                        st.success(result["Domain Status"])
                    else:
                        st.warning(
                            "Outside structural domain. "
                            "Prediction may be less reliable."
                        )

                st.markdown("#### Class Probabilities")

                st.dataframe(
                    result["Probabilities"],
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    result["Probabilities"].set_index(
                        "Solubility Class"
                    )
                )

                st.markdown("#### Molecular Descriptors")

                st.dataframe(
                    result["Descriptors"].T.rename(
                        columns={0: "Value"}
                    ),
                    use_container_width=True
                )

            except Exception as error:

                st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

with tab2:

    st.subheader("Batch Molecular Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV or Excel file",
        type=["csv", "xlsx"]
    )

    st.caption(
        "Your input file must contain a column named SMILES. "
        "An optional Molecule column can contain compound names."
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.endswith(".csv"):
                input_df = pd.read_csv(uploaded_file)
            else:
                input_df = pd.read_excel(uploaded_file)

            st.write("Uploaded dataset preview:")
            st.dataframe(input_df.head())

            if st.button("Run Batch Prediction"):

                if "SMILES" not in input_df.columns:
                    st.error("The input file needs a SMILES column.")

                else:

                    results = []

                    for _, row in input_df.iterrows():

                        smiles = row["SMILES"]

                        name = row.get("Molecule", "Unknown")

                        try:

                            result = predict_solubility(smiles)

                            output = {
                                "Molecule": name,
                                "SMILES": smiles,
                                "Predicted Class": result["Predicted Class"],
                                "Structural Similarity": round(
                                    result["Similarity"], 3
                                ),
                                "Domain Status": result["Domain Status"],
                                "Status": "Success"
                            }

                            for _, p in result["Probabilities"].iterrows():

                                output[
                                    p["Solubility Class"] + " Probability (%)"
                                ] = round(p["Probability (%)"], 2)

                            results.append(output)

                        except Exception as error:

                            results.append({
                                "Molecule": name,
                                "SMILES": str(smiles),
                                "Predicted Class": "Not predicted",
                                "Status": str(error)
                            })

                    results_df = pd.DataFrame(results)

                    st.markdown("#### Batch Results")
                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    csv_data = results_df.to_csv(index=False)

                    st.download_button(
                        "Download Prediction Results",
                        data=csv_data,
                        file_name="molymatrix_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as error:

            st.error(f"Could not process uploaded file: {error}")


# --------------------------------------------------
# ABOUT
# --------------------------------------------------

with tab3:

    st.subheader("About Molymatrix")

    st.write(
        "Molymatrix is a machine-learning platform for "
        "molecular property prediction. Its first application "
        "classifies aqueous drug solubility using molecular "
        "descriptors calculated from SMILES."
    )

    st.markdown("#### Model Information")

    st.write("Model: Weighted Random Forest")
    st.write("Molecular descriptors: 9")
    st.write("Fingerprint: Morgan radius 2, 2048 bits")
    st.write("Applicability-domain threshold:", similarity_threshold)

    st.warning(
        "Solubility classes are project-defined categories. "
        "Predictions are computational estimates, not experimental "
        "measurements or clinical recommendations. Structural "
        "similarity is a heuristic, not a guarantee of prediction accuracy."
    )
