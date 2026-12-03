cat > README.md <<'EOF'
# NEXUS — Generative AI for Drug Discovery

A custom Transformer-based generative AI research prototype that learns molecular representations and generates new molecular structures using SELFIES.

## Project Overview

NEXUS explores how generative AI can support early-stage computational drug discovery by generating molecular structures and evaluating their physicochemical properties.

The project uses a Transformer trained from scratch on molecular data rather than relying on external generative AI APIs.

## Key Features

- Custom PyTorch Transformer architecture
- Molecular sequence representation using SELFIES
- ChEMBL-based molecular training dataset
- Autoregressive molecular generation
- Molecular validity checking using RDKit
- Drug-likeness screening
- Novelty comparison against the reference dataset
- Molecular property analysis and 2D visualization
- Interactive Streamlit research dashboard

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Transformer training and inference |
| SELFIES | Molecular representation |
| ChEMBL | Molecular dataset |
| RDKit | Molecular validation and analysis |
| Pandas | Data processing |
| Plotly | Interactive charts |
| Streamlit | Web application |

## Model Architecture

The trained Transformer uses the following architecture:

- Vocabulary size: 92
- Embedding dimension: 256
- Attention heads: 8
- Transformer layers: 4
- Feed-forward dimension: 1024
- Dropout: 0.15
- Trainable parameters: approximately 3.22 million

## Evaluation Results

Results from the model evaluation run:

| Metric | Result |
|---|---:|
| Validation token accuracy | 74.70% |
| Generated molecules | 200 |
| Valid molecular structures | 200 (100%) |
| Unique valid structures | 200 (100%) |
| Novel structures against reference dataset | 198 (99%) |
| Candidates passing drug-likeness screening | 79 |
| Novel candidates passing screening | 78 |

Token accuracy measures next-token prediction performance. It is not a measure of therapeutic or drug-discovery accuracy.

## Project Structure

```text
Drug_Discovery_Final/
├── app.py
├── app-v2.py
├── model.py
├── generator.py
├── screening.py
├── requirements.txt
├── README.md
├── .gitignore
└── drug_discovery_v2/
    ├── best_transformer_v2.pt
    ├── chembl_selfies_dataset.csv
    ├── tokenizer.json
    ├── model_config.json
    ├── generated_molecules_v2.csv
    ├── molecular_screening_v2.csv
    ├── top_drug_like_candidates_v2.csv
    ├── training_history.csv
    ├── final_metrics.json
    └── evaluation visualizations and reports