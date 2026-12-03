
from pathlib import Path

import pandas as pd

from rdkit import Chem
from rdkit.Chem import Descriptors, QED, Lipinski


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "drug_discovery_v2"

GENERATED_PATH = PROJECT_DIR / "generated_molecules_v2.csv"
DATASET_PATH = PROJECT_DIR / "chembl_selfies_dataset.csv"

SCREENED_PATH = PROJECT_DIR / "molecular_screening_v2.csv"
CANDIDATES_PATH = PROJECT_DIR / "top_drug_like_candidates_v2.csv"


# ==========================================
# SCREENING CRITERIA
# ==========================================

MAX_MOLECULAR_WEIGHT = 500
MAX_LOGP = 5
MAX_HBD = 5
MAX_HBA = 10
MAX_TPSA = 140
MIN_QED = 0.50


# ==========================================
# LOAD COMPLETE DATASET
# ==========================================

def load_known_molecules():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Original dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    known_smiles = set()

    for smiles in df["smiles"].dropna():

        mol = Chem.MolFromSmiles(str(smiles))

        if mol is not None:

            canonical = Chem.MolToSmiles(
                mol,
                canonical=True
            )

            known_smiles.add(canonical)

    return known_smiles


# ==========================================
# SCREEN GENERATED MOLECULES
# ==========================================

def screen_molecules():

    if not GENERATED_PATH.exists():
        raise FileNotFoundError(
            "Generated molecules not found. "
            "Run generator.py first."
        )

    generated_df = pd.read_csv(GENERATED_PATH)

    known_smiles = load_known_molecules()

    screened = []

    for _, row in generated_df.iterrows():

        # Skip invalid generated molecules
        if not (
            str(row.get("valid", "")).strip().lower()
            in ["true", "1"]
        ):
            continue

        smiles = row.get("canonical_smiles")

        if not isinstance(smiles, str) or not smiles.strip():
            continue

        mol = Chem.MolFromSmiles(smiles)

        if mol is None:
            continue

        # Molecular properties
        mw = Descriptors.MolWt(mol)
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        qed_score = QED.qed(mol)

        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)

        rotatable_bonds = Lipinski.NumRotatableBonds(mol)

        # Lipinski violations
        violations = sum([
            mw > MAX_MOLECULAR_WEIGHT,
            logp > MAX_LOGP,
            hbd > MAX_HBD,
            hba > MAX_HBA
        ])

        # Novelty against full original dataset
        is_novel = smiles not in known_smiles

        # Drug-likeness screening
        passes_screen = (
            mw <= MAX_MOLECULAR_WEIGHT
            and logp <= MAX_LOGP
            and hbd <= MAX_HBD
            and hba <= MAX_HBA
            and tpsa <= MAX_TPSA
            and qed_score >= MIN_QED
        )

        screened.append({

            "canonical_smiles": smiles,

            "molecular_weight": round(mw, 3),

            "logP": round(logp, 3),

            "TPSA": round(tpsa, 3),

            "HBD": hbd,

            "HBA": hba,

            "rotatable_bonds": rotatable_bonds,

            "QED": round(qed_score, 4),

            "lipinski_violations": violations,

            "novel_vs_full_dataset": is_novel,

            "passes_screen": passes_screen

        })

    screened_df = pd.DataFrame(screened)

    # Create an empty dataframe with expected columns if no
    # valid molecules passed RDKit processing.
    if screened_df.empty:

        screened_df = pd.DataFrame(columns=[
            "canonical_smiles",
            "molecular_weight",
            "logP",
            "TPSA",
            "HBD",
            "HBA",
            "rotatable_bonds",
            "QED",
            "lipinski_violations",
            "novel_vs_full_dataset",
            "passes_screen"
        ])

    # Shortlist novel candidates passing all criteria
    candidates = screened_df[
        (screened_df["passes_screen"] == True)
        & (screened_df["novel_vs_full_dataset"] == True)
    ].copy()

    # Rank candidates by QED
    candidates = candidates.sort_values(
        by="QED",
        ascending=False
    ).reset_index(drop=True)

    # Save results
    screened_df.to_csv(
        SCREENED_PATH,
        index=False
    )

    candidates.to_csv(
        CANDIDATES_PATH,
        index=False
    )

    # Summary
    total_valid = len(screened_df)

    novel_count = (
        int(screened_df["novel_vs_full_dataset"].sum())
        if total_valid else 0
    )

    passing_count = (
        int(screened_df["passes_screen"].sum())
        if total_valid else 0
    )

    print("\n========== SCREENING RESULTS ==========")

    print("Valid molecules screened:", total_valid)

    print("Novel molecules:", novel_count)

    print(
        "Novelty rate:",
        round(100 * novel_count / max(total_valid, 1), 2),
        "%"
    )

    print("Candidates passing screening:", passing_count)

    print("Novel candidates shortlisted:", len(candidates))

    print("\n========== TOP CANDIDATES ==========")

    if len(candidates):

        print(
            candidates.head(10).to_string(index=False)
        )

    else:

        print(
            "No candidates passed all screening criteria."
        )

    print("\nSaved screening results:", SCREENED_PATH)

    print("Saved candidate shortlist:", CANDIDATES_PATH)

    return screened_df, candidates


# ==========================================
# TEST SCREENING
# ==========================================

if __name__ == "__main__":

    screened_df, candidates = screen_molecules()
