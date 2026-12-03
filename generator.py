
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import selfies as sf

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator

from model import load_model, DEVICE


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "drug_discovery_v2"

TOKENIZER_PATH = PROJECT_DIR / "tokenizer.json"
DATASET_PATH = PROJECT_DIR / "chembl_selfies_dataset.csv"
OUTPUT_PATH = PROJECT_DIR / "generated_molecules_v2.csv"


# ==========================================
# LOAD TOKENIZER
# ==========================================

with open(TOKENIZER_PATH, "r") as file:
    tokenizer = json.load(file)

vocab = tokenizer["vocab"]

token_to_id = {
    token: index for index, token in enumerate(vocab)
}

id_to_token = {
    index: token for index, token in enumerate(vocab)
}

PAD_ID = tokenizer["pad_id"]
BOS_ID = tokenizer["bos_id"]
EOS_ID = tokenizer["eos_id"]

PAD = "<PAD>"
BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"

MAX_LEN = tokenizer["max_len"]
VOCAB_SIZE = len(vocab)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model, config = load_model()


# ==========================================
# GENERATION SETTINGS
# ==========================================

TEMPERATURE = 0.8
TOP_K = 10
GENERATION_LENGTH = 120


# ==========================================
# GENERATE SELFIES SEQUENCES
# ==========================================

@torch.no_grad()
def generate_selfies(
    num_samples=200,
    temperature=TEMPERATURE,
    top_k=TOP_K,
    generation_length=GENERATION_LENGTH
):

    if num_samples < 1:
        raise ValueError("Number of samples must be positive.")

    if temperature <= 0:
        raise ValueError("Temperature must be greater than zero.")

    if top_k < 1:
        raise ValueError("Top-K must be at least 1.")

    model.eval()

    generated = torch.full(
        (num_samples, 1),
        BOS_ID,
        dtype=torch.long,
        device=DEVICE
    )

    finished = torch.zeros(
        num_samples,
        dtype=torch.bool,
        device=DEVICE
    )

    for step in range(generation_length):

        inputs = generated[:, -MAX_LEN:]

        # No mixed precision is required for local MPS/CPU inference.
        logits = model(inputs)

        next_logits = (
            logits[:, -1, :].float() / temperature
        )

        # Prevent PAD and BOS generation
        next_logits[:, PAD_ID] = float("-inf")
        next_logits[:, BOS_ID] = float("-inf")

        # Top-K sampling
        k = min(top_k, VOCAB_SIZE)

        top_values, top_indices = torch.topk(
            next_logits,
            k=k,
            dim=-1
        )

        probabilities = torch.softmax(
            top_values,
            dim=-1
        )

        selected = torch.multinomial(
            probabilities,
            num_samples=1
        )

        next_tokens = top_indices.gather(
            1,
            selected
        ).squeeze(1)

        # Keep completed sequences padded
        next_tokens = torch.where(
            finished,
            torch.full_like(next_tokens, PAD_ID),
            next_tokens
        )

        generated = torch.cat(
            [generated, next_tokens.unsqueeze(1)],
            dim=1
        )

        finished |= next_tokens.eq(EOS_ID)

        if finished.all():
            break

    return generated.cpu().tolist()


# ==========================================
# CONVERT TOKENS TO MOLECULES
# ==========================================

def decode_generated_sequences(sequences):

    results = []

    for sequence in sequences:

        tokens = []

        for token_id in sequence[1:]:

            token = id_to_token[int(token_id)]

            if token in [EOS, PAD]:
                break

            if token in [BOS, UNK]:
                continue

            tokens.append(token)

        selfies_string = "".join(tokens)

        smiles = None
        canonical_smiles = None
        valid = False

        try:

            if selfies_string:

                smiles = sf.decoder(selfies_string)

                mol = Chem.MolFromSmiles(smiles)

                if mol is not None:

                    canonical_smiles = Chem.MolToSmiles(
                        mol,
                        canonical=True
                    )

                    valid = True

        except Exception:
            pass

        results.append({
            "selfies": selfies_string,
            "smiles": smiles,
            "canonical_smiles": canonical_smiles,
            "valid": valid
        })

    return results


# ==========================================
# CALCULATE MOLECULAR PROPERTIES
# ==========================================

def calculate_properties(results):

    for item in results:

        item["unique"] = False
        item["novel"] = False
        item["molecular_weight"] = np.nan
        item["logP"] = np.nan
        item["TPSA"] = np.nan
        item["QED"] = np.nan

        if not item["valid"]:
            continue

        mol = Chem.MolFromSmiles(
            item["canonical_smiles"]
        )

        if mol is None:
            item["valid"] = False
            continue

        item["molecular_weight"] = Descriptors.MolWt(mol)
        item["logP"] = Descriptors.MolLogP(mol)
        item["TPSA"] = Descriptors.TPSA(mol)
        item["QED"] = QED.qed(mol)

    return results


# ==========================================
# CHECK UNIQUENESS
# ==========================================

def mark_unique_molecules(results):

    valid_smiles = [
        item["canonical_smiles"]
        for item in results
        if item["valid"]
    ]

    counts = Counter(valid_smiles)

    for item in results:

        if item["valid"]:

            item["unique"] = (
                counts[item["canonical_smiles"]] == 1
            )

    return results


# ==========================================
# MOLECULAR DIVERSITY
# ==========================================

def calculate_diversity(results):

    unique_smiles = list(dict.fromkeys(
        item["canonical_smiles"]
        for item in results
        if item["valid"]
    ))

    valid_mols = [
        Chem.MolFromSmiles(smiles)
        for smiles in unique_smiles
    ]

    valid_mols = [
        mol for mol in valid_mols
        if mol is not None
    ]

    fingerprint_generator = (
        rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=2048
        )
    )

    fingerprints = [
        fingerprint_generator.GetFingerprint(mol)
        for mol in valid_mols[:100]
    ]

    similarities = []

    for i in range(len(fingerprints)):

        for j in range(i + 1, len(fingerprints)):

            similarities.append(
                DataStructs.TanimotoSimilarity(
                    fingerprints[i],
                    fingerprints[j]
                )
            )

    if not similarities:
        return None

    return float(1 - np.mean(similarities))


# ==========================================
# MAIN GENERATION FUNCTION
# ==========================================

def generate_molecules(
    num_samples=200,
    temperature=TEMPERATURE,
    top_k=TOP_K
):

    print("Generating molecular candidates...")
    print("Device:", DEVICE)
    print("Requested molecules:", num_samples)

    sequences = generate_selfies(
        num_samples=num_samples,
        temperature=temperature,
        top_k=top_k
    )

    results = decode_generated_sequences(sequences)

    results = calculate_properties(results)

    results = mark_unique_molecules(results)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    valid_df = results_df[
        results_df["valid"] == True
    ]

    valid_count = len(valid_df)

    unique_count = valid_df[
        "canonical_smiles"
    ].nunique()

    diversity = calculate_diversity(results)

    print("\n========== GENERATION RESULTS ==========")

    print("Total generated:", len(results_df))

    print(
        "Valid molecules:",
        valid_count
    )

    print(
        "Validity rate:",
        round(100 * valid_count / max(len(results_df), 1), 2),
        "%"
    )

    print(
        "Unique valid molecules:",
        unique_count
    )

    print(
        "Average molecular diversity:",
        round(diversity, 4) if diversity is not None
        else "Not available"
    )

    if valid_count:

        print("\nAverage molecular properties:")

        print(
            valid_df[
                [
                    "molecular_weight",
                    "logP",
                    "TPSA",
                    "QED"
                ]
            ].mean().round(3)
        )

    print("\nSaved results:", OUTPUT_PATH)

    return results_df


# ==========================================
# TEST GENERATION
# ==========================================

if __name__ == "__main__":

    generated_df = generate_molecules(
        num_samples=5,
        temperature=0.8,
        top_k=10
    )

    print("\n========== SAMPLE GENERATED MOLECULES ==========")

    valid_samples = generated_df[
        generated_df["valid"] == True
    ]

    if len(valid_samples):

        print(
            valid_samples[
                [
                    "canonical_smiles",
                    "molecular_weight",
                    "logP",
                    "TPSA",
                    "QED"
                ]
            ].to_string(index=False)
        )

    else:
        print("No valid molecules generated in this test.")
