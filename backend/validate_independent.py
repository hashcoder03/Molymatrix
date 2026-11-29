"""Evaluate Molymatrix on a genuinely external labelled dataset.

Input CSV must contain SMILES and Solubility_Class columns. Labels must use
Molymatrix's four existing class names. Rows whose canonical SMILES occur in
the model's AqSolDB training set are excluded and reported as leakage.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)

from api import load_resources, run_prediction


def canonicalize(value):
    if not isinstance(value, str) or not value.strip():
        return None
    mol = Chem.MolFromSmiles(value.strip())
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) if mol else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="External labelled CSV file")
    parser.add_argument("--source", required=True, help="Dataset citation/source name")
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--label-column", default="Solubility_Class")
    parser.add_argument("--output", default="model_evaluation.json")
    args = parser.parse_args()

    source_lower = args.source.lower()
    if "aqsoldb" in source_lower or "delaney esol" in source_lower:
        parser.error("This is not an independent source for this AqSolDB-trained model. Supply a separate dataset.")

    bundle, _, _, _ = load_resources()
    encoder = bundle["label_encoder"]
    labels = [str(x) for x in encoder.classes_]
    train = pd.read_csv(Path(__file__).resolve().parent / "training_dataset.csv.xz", compression="xz")
    train_col = next(c for c in train.columns if c.strip().lower() == "smiles")
    train_keys = {canonicalize(x) for x in train[train_col].dropna().astype(str)}

    df = pd.read_csv(args.dataset)
    if args.smiles_column not in df or args.label_column not in df:
        parser.error(f"CSV must contain columns '{args.smiles_column}' and '{args.label_column}'.")

    y_true, y_pred, kept_smiles = [], [], []
    excluded_invalid = excluded_overlap = excluded_label = 0
    for _, row in df.iterrows():
        smi = str(row[args.smiles_column]).strip()
        label = str(row[args.label_column]).strip()
        key = canonicalize(smi)
        if key is None:
            excluded_invalid += 1
            continue
        if key in train_keys:
            excluded_overlap += 1
            continue
        if label not in labels:
            excluded_label += 1
            continue
        try:
            pred = run_prediction(smi)["predictedClass"]
        except Exception:
            excluded_invalid += 1
            continue
        y_true.append(label)
        y_pred.append(pred)
        kept_smiles.append(smi)

    if not y_true:
        parser.error("No eligible external rows remain after validation and training-overlap checks.")

    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    result = {
        "evaluation_type": "external_independent_holdout",
        "source": args.source,
        "model": str(bundle.get("model_name", "Weighted Random Forest")),
        "n_evaluated": len(y_true),
        "n_input": len(df),
        "excluded_invalid_or_prediction_error": excluded_invalid,
        "excluded_training_overlap": excluded_overlap,
        "excluded_unknown_label": excluded_label,
        "class_order": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class": {k: report[k] for k in labels},
        "confusion_matrix": matrix,
        "confusion_matrix_axis": "rows=true labels; columns=predicted labels",
        "warning": "External validity depends on dataset provenance, measurement comparability and consistent class-label definitions.",
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({"SMILES": kept_smiles, "true_class": y_true, "predicted_class": y_pred}).to_csv("independent_validation_predictions.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
