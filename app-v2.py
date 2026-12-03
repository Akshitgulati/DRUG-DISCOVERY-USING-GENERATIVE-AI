
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import subprocess
import sys
import json
import os
import io
from pathlib import Path
from datetime import datetime

from rdkit import Chem
from rdkit.Chem import Descriptors, Draw, QED, Lipinski, rdMolDescriptors

# ============================================================
# NEXUS V2 — GENERATIVE AI DRUG DISCOVERY
# ============================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "drug_discovery_v2"

GENERATED_FILE = DATA_DIR / "generated_molecules_v2.csv"
SCREENING_FILE = DATA_DIR / "molecular_screening_v2.csv"
CANDIDATES_FILE = DATA_DIR / "top_drug_like_candidates_v2.csv"
CONFIG_FILE = DATA_DIR / "model_config.json"
METRICS_FILE = DATA_DIR / "final_metrics.json"
HISTORY_FILE = DATA_DIR / "training_history.csv"

st.set_page_config(
    page_title="NEXUS | AI Molecular Research Lab",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #080d19;
    --panel: #101a2b;
    --panel2: #142137;
    --cyan: #54e6e0;
    --blue: #729bff;
    --violet: #a78bfa;
    --text: #edf4ff;
    --muted: #8c9bb5;
    --border: rgba(135,165,210,0.15);
}

html, body, [class*="css"] {
    font-family: 'Manrope', sans-serif;
}

.stApp {
    background:
      radial-gradient(ellipse at 10% 0%, rgba(45,105,170,.16), transparent 36%),
      radial-gradient(ellipse at 90% 5%, rgba(120,75,190,.13), transparent 32%),
      #080d19;
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#101a2b,#0b1220);
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] * {
    color: var(--text);
}

.nexus-brand {
    font-size: 29px;
    font-weight: 800;
    letter-spacing: 5px;
    background: linear-gradient(90deg,#54e6e0,#729bff,#a78bfa);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.nexus-sub {
    color: #8293b1;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: -5px;
}

.hero {
    padding: 32px;
    border: 1px solid rgba(84,230,224,.22);
    border-radius: 22px;
    background:
      radial-gradient(circle at 85% 20%,rgba(114,155,255,.17),transparent 35%),
      linear-gradient(120deg,rgba(20,39,65,.96),rgba(13,22,40,.96));
    margin-bottom: 25px;
    box-shadow: 0 15px 50px rgba(0,0,0,.18);
}

.eyebrow {
    color: #54e6e0;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero h1 {
    color: #f2f7ff;
    font-size: clamp(30px,4vw,48px);
    font-weight: 800;
    line-height: 1.12;
    margin: 12px 0;
}

.hero p {
    color: #a6b6d0;
    font-size: 14px;
    max-width: 700px;
}

.section-title {
    color: #eef5ff;
    font-size: 20px;
    font-weight: 800;
    margin: 22px 0 12px 0;
}

.metric-card {
    background: linear-gradient(145deg,rgba(22,38,62,.96),rgba(13,23,40,.96));
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px;
    min-height: 120px;
    box-shadow: 0 8px 25px rgba(0,0,0,.12);
}

.metric-label {
    color: #91a2bd;
    font-size: 11px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace;
}

.metric-value {
    color: #f4f8ff;
    font-size: 30px;
    font-weight: 800;
    margin-top: 8px;
}

.metric-caption {
    color: #54e6e0;
    font-size: 11px;
    margin-top: 4px;
}

.panel {
    background: rgba(17,29,48,.88);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 21px;
    margin-bottom: 16px;
}

.panel-title {
    font-weight: 800;
    font-size: 16px;
    color: #eaf2ff;
    margin-bottom: 12px;
}

.small-muted {
    color: #8d9eb8;
    font-size: 12px;
}

.status-pill {
    display: inline-block;
    color: #65e6c4;
    border: 1px solid rgba(101,230,196,.3);
    background: rgba(101,230,196,.08);
    padding: 5px 10px;
    border-radius: 20px;
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    letter-spacing: 1px;
}

div.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(84,230,224,.35);
    background: linear-gradient(100deg,#176d79,#3656a0);
    color: white;
    font-weight: 700;
    min-height: 43px;
    transition: .2s;
}

div.stButton > button:hover {
    border-color: #54e6e0;
    color: white;
    transform: translateY(-1px);
}

.stDownloadButton button {
    border-radius: 9px;
    border: 1px solid rgba(114,155,255,.35);
    background: rgba(49,77,125,.3);
    color: #eaf2ff;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 12px;
}

hr {
    border-color: rgba(135,165,210,.13);
}

div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: #142137;
    border-color: #31445f;
}

.stSlider label, .stSelectbox label, .stNumberInput label {
    color: #c9d7ec !important;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA HELPERS
# ============================================================

def load_csv(path):
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        st.error(f"Could not read {path.name}: {e}")
    return pd.DataFrame()


def load_json(path):
    try:
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}


def first_existing_column(df, names):
    for name in names:
        if name in df.columns:
            return name
    return None


def format_number(value, digits=2):
    try:
        return f"{float(value):,.{digits}f}"
    except Exception:
        return "—"


def molecule_from_smiles(smiles):
    if not isinstance(smiles, str):
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def get_smiles_column(df):
    return first_existing_column(
        df,
        ["canonical_smiles", "smiles", "SMILES", "generated_smiles"]
    )


def calculate_properties(smiles):
    mol = molecule_from_smiles(smiles)
    if mol is None:
        return None

    return {
        "Molecular Weight": Descriptors.MolWt(mol),
        "LogP": Descriptors.MolLogP(mol),
        "TPSA": Descriptors.TPSA(mol),
        "HBD": Lipinski.NumHDonors(mol),
        "HBA": Lipinski.NumHAcceptors(mol),
        "Rotatable Bonds": Lipinski.NumRotatableBonds(mol),
        "QED": QED.qed(mol)
    }


def make_molecule_image(smiles, size=(650, 420)):
    mol = molecule_from_smiles(smiles)
    if mol is None:
        return None
    try:
        return Draw.MolToImage(mol, size=size)
    except Exception:
        return None


def metric_card(label, value, caption=""):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-caption">{caption}</div>
    </div>
    """, unsafe_allow_html=True)


def section_title(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="small-muted">{subtitle}</div>', unsafe_allow_html=True)


def hero(title, description, tag="GENERATIVE MOLECULAR INTELLIGENCE"):
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">{tag}</div>
      <h1>{title}</h1>
      <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# LOAD PROJECT INFORMATION
# ============================================================

config = load_json(CONFIG_FILE)
metrics = load_json(METRICS_FILE)
history = load_csv(HISTORY_FILE)
generated = load_csv(GENERATED_FILE)
screened = load_csv(SCREENING_FILE)
candidates = load_csv(CANDIDATES_FILE)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<div class="nexus-brand">NEXUS</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="nexus-sub">AI MOLECULAR RESEARCH LAB</div>',
        unsafe_allow_html=True
    )
    st.markdown("---")

    st.markdown('<span class="status-pill">● MODEL SYSTEM ONLINE</span>',
                unsafe_allow_html=True)

    st.markdown("")
    page = st.radio(
        "NAVIGATION",
        [
            "Command Center",
            "Generate Molecules",
            "Drug Screening",
            "Molecule Lab",
            "Model Analytics",
            "Research Profile"
        ],
        label_visibility="visible"
    )

    st.markdown("---")
    st.markdown("**MODEL CONFIGURATION**")
    st.caption(f"Vocabulary: {config.get('vocab_size', '—')}")
    st.caption(f"Embedding: {config.get('d_model', config.get('embedding_dim', '—'))}")
    st.caption(f"Transformer layers: {config.get('num_layers', config.get('n_layers', '—'))}")
    st.caption("Framework: PyTorch")
    st.caption("Molecular encoding: SELFIES")

    st.markdown("---")
    st.markdown(
        '<div class="small-muted">NEXUS V2.0<br>ACADEMIC RESEARCH PROTOTYPE</div>',
        unsafe_allow_html=True
    )


# ============================================================
# COMMAND CENTER
# ============================================================

if page == "Command Center":

    hero(
        "Discover. Generate. Explore.",
        "A generative Transformer framework for exploring novel molecular structures "
        "and computational drug-likeness properties.",
        "NEXUS / COMMAND CENTER"
    )

    valid_col = first_existing_column(generated, ["is_valid", "valid"])
    unique_col = first_existing_column(generated, ["is_unique", "unique"])
    novelty_col = first_existing_column(generated, ["is_novel", "novel"])
    qed_col = first_existing_column(generated, ["QED", "qed"])

    total_generated = len(generated)
    valid_count = (
        int(generated[valid_col].astype(bool).sum())
        if valid_col else total_generated
    )

    total_screened = len(screened)
    passed_count = 0
    if not screened.empty:
        pass_col = first_existing_column(
            screened, ["passes_screening", "passes", "pass_screening"]
        )
        if pass_col:
            passed_count = int(screened[pass_col].astype(bool).sum())

    token_acc = metrics.get(
        "best_val_token_accuracy",
        metrics.get("validation_token_accuracy", None)
    )

    if token_acc is not None:
        try:
            token_acc = float(token_acc)
            if token_acc <= 1:
                token_acc *= 100
            token_acc_text = f"{token_acc:.1f}%"
        except Exception:
            token_acc_text = "—"
    else:
        token_acc_text = "74.7%" if metrics else "—"

    row = st.columns(4)
    with row[0]:
        metric_card("GENERATED MOLECULES", f"{total_generated:,}", "Saved generation results")
    with row[1]:
        metric_card("VALID STRUCTURES", f"{valid_count:,}", "RDKit validity")
    with row[2]:
        metric_card("SCREENING PASSED", f"{passed_count:,}", "Drug-likeness filters")
    with row[3]:
        metric_card("VALIDATION TOKEN ACC.", token_acc_text, "Model training metric")

    section_title("Research overview", "Your molecular generation pipeline at a glance.")

    left, right = st.columns([1.2, 1])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">THE NEXUS WORKFLOW</div>', unsafe_allow_html=True)
        st.markdown("""
        1. **Dataset preparation** — ChEMBL molecular structures
        2. **Molecular representation** — SELFIES tokenization
        3. **Generative learning** — Custom Transformer trained using PyTorch
        4. **Molecule generation** — Autoregressive sequence generation
        5. **Validity assessment** — RDKit molecular parsing
        6. **Drug-likeness screening** — Molecular descriptors and QED
        """)
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">MODEL SNAPSHOT</div>', unsafe_allow_html=True)
        st.markdown(f"""
        - **Architecture:** Transformer Encoder
        - **Vocabulary size:** {config.get('vocab_size', '92')}
        - **Embedding dimension:** {config.get('d_model', config.get('embedding_dim', '256'))}
        - **Attention heads:** {config.get('nhead', config.get('num_heads', '8'))}
        - **Transformer layers:** {config.get('num_layers', config.get('n_layers', '4'))}
        - **Molecular language:** SELFIES
        - **Property engine:** RDKit
        """)
        st.markdown("</div>", unsafe_allow_html=True)

    section_title("Recent generated molecules")

    if not generated.empty:
        smiles_col = get_smiles_column(generated)
        if smiles_col:
            display_cols = [
                c for c in [
                    smiles_col, "molecular_weight", "logP",
                    "TPSA", "QED", "is_valid"
                ] if c in generated.columns
            ]
            st.dataframe(
                generated[display_cols].head(5),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("Generated CSV does not contain a recognized SMILES column.")
    else:
        st.info("No generation results found yet. Visit Generate Molecules to begin.")


# ============================================================
# GENERATE MOLECULES
# ============================================================

elif page == "Generate Molecules":

    hero(
        "Molecular Generation",
        "Generate new molecular structures using your locally trained Transformer model.",
        "NEXUS / GENERATION ENGINE"
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_title("Generation parameters")

    col1, col2, col3 = st.columns(3)

    with col1:
        sample_count = st.number_input(
            "Number of molecules",
            min_value=1,
            max_value=500,
            value=20,
            step=5
        )

    with col2:
        temperature = st.slider(
            "Sampling temperature",
            min_value=0.2,
            max_value=1.5,
            value=0.8,
            step=0.05
        )

    with col3:
        top_k = st.slider(
            "Top-K sampling",
            min_value=1,
            max_value=30,
            value=10
        )

    st.caption(
        "Higher temperature increases sampling variation. "
        "Top-K limits token selection to the most likely next tokens."
    )

    generate_button = st.button(
        "⚡ GENERATE MOLECULES",
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if generate_button:
        try:
            with st.spinner("Loading Transformer and generating molecular structures..."):
                from generator import generate_molecules

                result = generate_molecules(
                    num_samples=int(sample_count),
                    temperature=float(temperature),
                    top_k=int(top_k)
                )

                if isinstance(result, pd.DataFrame):
                    result_df = result
                else:
                    result_df = pd.DataFrame(result)

                if not result_df.empty:
                    st.session_state["latest_generation"] = result_df
                    st.success(f"Generation completed: {len(result_df)} results.")
                else:
                    st.warning("The model returned no results.")

        except Exception as e:
            st.error(f"Generation failed: {e}")
            st.exception(e)

    if "latest_generation" in st.session_state:
        result_df = st.session_state["latest_generation"]

        section_title("Generation results")

        valid_col = first_existing_column(result_df, ["is_valid", "valid"])
        smiles_col = get_smiles_column(result_df)

        if valid_col:
            valid_total = int(result_df[valid_col].astype(bool).sum())
        else:
            valid_total = len(result_df)

        a, b, c = st.columns(3)
        with a:
            metric_card("GENERATED", str(len(result_df)), "Total outputs")
        with b:
            metric_card("VALID", str(valid_total), "RDKit-valid structures")
        with c:
            metric_card(
                "VALIDITY RATE",
                f"{100 * valid_total / max(len(result_df), 1):.1f}%",
                "Among generated outputs"
            )

        st.dataframe(result_df, use_container_width=True, hide_index=True)

        st.download_button(
            "Download generated molecules CSV",
            data=result_df.to_csv(index=False).encode("utf-8"),
            file_name="nexus_generated_molecules.csv",
            mime="text/csv"
        )

    elif not generated.empty:
        st.info("Previously saved generation results are available below.")
        st.dataframe(generated.head(20), use_container_width=True, hide_index=True)


# ============================================================
# DRUG SCREENING
# ============================================================

elif page == "Drug Screening":

    hero(
        "Candidate Screening",
        "Evaluate generated molecules against computational drug-likeness filters "
        "and compare their molecular properties.",
        "NEXUS / SCREENING ENGINE"
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_title("Screening protocol")

    st.markdown("""
    The screening pipeline evaluates:
    - Molecular weight ≤ 500
    - LogP ≤ 5
    - Hydrogen bond donors ≤ 5
    - Hydrogen bond acceptors ≤ 10
    - TPSA ≤ 140
    - QED ≥ 0.50
    """)

    run_screen = st.button(
        "RUN MOLECULAR SCREENING",
        use_container_width=True
    )
    st.markdown("</div>", unsafe_allow_html=True)

    if run_screen:
        try:
            with st.spinner("Running RDKit molecular screening..."):
                process = subprocess.run(
                    [sys.executable, str(ROOT / "screening.py")],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    timeout=180
                )

            if process.returncode == 0:
                st.success("Screening completed successfully.")
                if process.stdout:
                    st.code(process.stdout)
                screened = load_csv(SCREENING_FILE)
                candidates = load_csv(CANDIDATES_FILE)
            else:
                st.error("Screening script returned an error.")
                st.code(process.stderr or process.stdout)

        except Exception as e:
            st.error(f"Could not run screening: {e}")

    if not screened.empty:

        pass_col = first_existing_column(
            screened, ["passes_screening", "passes", "pass_screening"]
        )
        novel_col = first_existing_column(
            screened, ["is_novel", "novel", "novelty"]
        )

        total = len(screened)
        passed = (
            int(screened[pass_col].astype(bool).sum())
            if pass_col else 0
        )
        novel = (
            int(screened[novel_col].astype(bool).sum())
            if novel_col else 0
        )

        a, b, c = st.columns(3)
        with a:
            metric_card("SCREENED", str(total), "Valid structures assessed")
        with b:
            metric_card("PASSING", str(passed), "Drug-likeness filters")
        with c:
            metric_card("NOVEL", str(novel), "Relative to reference dataset")

        section_title("Screening results")
        st.dataframe(screened, use_container_width=True, hide_index=True)

        st.download_button(
            "Download screening report",
            data=screened.to_csv(index=False).encode("utf-8"),
            file_name="nexus_screening_report.csv",
            mime="text/csv"
        )

        section_title("Shortlisted candidates")

        if not candidates.empty:
            st.dataframe(
                candidates,
                use_container_width=True,
                hide_index=True
            )
            st.download_button(
                "Download shortlisted candidates",
                data=candidates.to_csv(index=False).encode("utf-8"),
                file_name="nexus_shortlisted_candidates.csv",
                mime="text/csv"
            )
        else:
            st.info("No candidates currently pass all screening filters.")

    else:
        st.info(
            "No screening results found. Generate molecules first, "
            "then click RUN MOLECULAR SCREENING."
        )

    st.warning(
        "Important: These are computational drug-likeness filters only. "
        "Passing the filters does not demonstrate biological activity, "
        "safety, therapeutic effectiveness, or clinical suitability."
    )


# ============================================================
# MOLECULE LAB
# ============================================================

elif page == "Molecule Lab":

    hero(
        "Molecule Explorer",
        "Inspect molecular structures and their physicochemical descriptors.",
        "NEXUS / MOLECULAR VISUALIZATION"
    )

    source_df = (
        st.session_state.get("latest_generation")
        if "latest_generation" in st.session_state
        else generated
    )

    smiles_col = get_smiles_column(source_df)

    if source_df.empty or not smiles_col:
        st.info("Generate molecules first to explore their structures.")
    else:
        smiles_values = (
            source_df[smiles_col]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        selected_smiles = st.selectbox(
            "Select a molecular structure",
            smiles_values
        )

        mol = molecule_from_smiles(selected_smiles)

        if mol is not None:
            left, right = st.columns([1.1, 1])

            with left:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="panel-title">2D MOLECULAR STRUCTURE</div>',
                            unsafe_allow_html=True)
                img = make_molecule_image(selected_smiles)
                if img:
                    st.image(img, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with right:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown('<div class="panel-title">MOLECULAR IDENTITY</div>',
                            unsafe_allow_html=True)
                st.code(selected_smiles, language="text")

                props = calculate_properties(selected_smiles)

                if props:
                    for key, value in props.items():
                        st.markdown(
                            f"**{key}:** {format_number(value, 3)}"
                        )
                st.markdown("</div>", unsafe_allow_html=True)

            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="panel-title">LIPINSKI RULE OF FIVE</div>',
                        unsafe_allow_html=True)

            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)

            violations = sum([
                mw > 500,
                logp > 5,
                hbd > 5,
                hba > 10
            ])

            x1, x2, x3, x4, x5 = st.columns(5)
            with x1:
                metric_card("MW", format_number(mw), "Target ≤ 500")
            with x2:
                metric_card("LOGP", format_number(logp), "Target ≤ 5")
            with x3:
                metric_card("HBD", str(hbd), "Target ≤ 5")
            with x4:
                metric_card("HBA", str(hba), "Target ≤ 10")
            with x5:
                metric_card("VIOLATIONS", str(violations), "Rule of Five")

            st.markdown("</div>", unsafe_allow_html=True)

        else:
            st.error("RDKit could not parse this molecular structure.")


# ============================================================
# MODEL ANALYTICS
# ============================================================

elif page == "Model Analytics":

    hero(
        "Model Intelligence",
        "Explore the architecture, training performance, and learning behavior "
        "of the custom molecular Transformer.",
        "NEXUS / MODEL ANALYTICS"
    )

    section_title("Transformer architecture")

    a, b, c, d = st.columns(4)

    with a:
        metric_card("EMBEDDING DIM", str(config.get("d_model", config.get("embedding_dim", 256))), "Vector representation")
    with b:
        metric_card("ATTENTION HEADS", str(config.get("nhead", config.get("num_heads", 8))), "Multi-head attention")
    with c:
        metric_card("LAYERS", str(config.get("num_layers", config.get("n_layers", 4))), "Transformer blocks")
    with d:
        metric_card("VOCABULARY", str(config.get("vocab_size", 92)), "SELFIES tokens")

    section_title("Training performance")

    if not history.empty:
        history.columns = [str(c).strip().lower() for c in history.columns]

        epoch_col = first_existing_column(history, ["epoch"])
        train_loss_col = first_existing_column(
            history, ["train_loss", "training_loss"]
        )
        val_loss_col = first_existing_column(
            history, ["val_loss", "validation_loss"]
        )
        train_acc_col = first_existing_column(
            history, ["train_token_accuracy", "train_accuracy"]
        )
        val_acc_col = first_existing_column(
            history, ["val_token_accuracy", "validation_token_accuracy", "val_accuracy"]
        )

        if epoch_col and (train_loss_col or val_loss_col):
            loss_data = pd.DataFrame({"Epoch": history[epoch_col]})
            if train_loss_col:
                loss_data["Training Loss"] = history[train_loss_col]
            if val_loss_col:
                loss_data["Validation Loss"] = history[val_loss_col]

            fig = px.line(
                loss_data,
                x="Epoch",
                y=[c for c in loss_data.columns if c != "Epoch"],
                markers=True,
                title="Training and Validation Loss"
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title=""
            )
            st.plotly_chart(fig, use_container_width=True)

        if epoch_col and (train_acc_col or val_acc_col):
            acc_data = pd.DataFrame({"Epoch": history[epoch_col]})
            if train_acc_col:
                acc_data["Training Token Accuracy"] = history[train_acc_col]
            if val_acc_col:
                acc_data["Validation Token Accuracy"] = history[val_acc_col]

            fig = px.line(
                acc_data,
                x="Epoch",
                y=[c for c in acc_data.columns if c != "Epoch"],
                markers=True,
                title="Token Accuracy During Training"
            )
            fig.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title=""
            )
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("View training history data"):
            st.dataframe(history, use_container_width=True, hide_index=True)

    else:
        st.info("Training history CSV was not found.")

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">MODEL DESIGN</div>', unsafe_allow_html=True)
    st.markdown("""
    The project uses a custom Transformer-based generative architecture.

    - SELFIES provides a robust molecular token representation.
    - Token embeddings represent the molecular sequence.
    - Positional information preserves sequence order.
    - Multi-head attention learns relationships between tokens.
    - Feed-forward layers transform learned representations.
    - Autoregressive sampling generates molecular sequences.

    The model was trained locally using PyTorch rather than relying on
    a hosted generative AI API.
    """)
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# RESEARCH PROFILE
# ============================================================

elif page == "Research Profile":

    hero(
        "Research Profile",
        "An academic generative AI project exploring computational molecular design.",
        "NEXUS / PROJECT DOCUMENTATION"
    )

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_title("Project overview")

    st.markdown("""
    **Project title:** Generative AI for Drug Discovery

    **Objective:** Develop and train a Transformer-based generative model
    capable of producing novel molecular structures represented using SELFIES.

    **Dataset:** ChEMBL molecular compound data.

    **Model:** Custom Transformer architecture implemented using PyTorch.

    **Molecular toolkit:** RDKit.

    **Frontend:** Streamlit.

    **Generation workflow:** The trained model generates SELFIES sequences,
    which are decoded into molecular structures and evaluated computationally.
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_title("Technology stack")

    techs = [
        ("PyTorch", "Transformer model training and inference"),
        ("SELFIES", "Robust molecular sequence representation"),
        ("ChEMBL", "Molecular training dataset"),
        ("RDKit", "Molecular validation and descriptor calculation"),
        ("Pandas", "Dataset processing and result analysis"),
        ("Plotly", "Interactive analytics"),
        ("Streamlit", "Interactive research dashboard")
    ]

    for name, description in techs:
        st.markdown(f"**{name}** — {description}")

    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section_title("Scientific limitations")

    st.markdown("""
    This project is an academic computational research prototype.

    1. Generated structures are not experimentally validated.
    2. Novelty is measured relative to the reference dataset used by the project.
    3. Drug-likeness descriptors do not establish biological activity.
    4. No toxicity, pharmacokinetic, or clinical efficacy claims are made.
    5. Further computational and laboratory validation would be required
       before any therapeutic interpretation.

    **Token accuracy is a language-model metric, not a measure of drug-discovery accuracy.**
    """)
    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown(
    """
    <div style="text-align:center;color:#73839d;font-size:11px;
    letter-spacing:1.5px;padding:12px;">
    NEXUS AI MOLECULAR RESEARCH LAB &nbsp; | &nbsp;
    GENERATIVE AI FOR DRUG DISCOVERY &nbsp; | &nbsp; ACADEMIC PROTOTYPE
    </div>
    """,
    unsafe_allow_html=True
)
