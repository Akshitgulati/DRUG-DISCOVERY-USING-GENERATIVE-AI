
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from rdkit import Chem
from rdkit.Chem import Draw, Descriptors, Crippen, rdMolDescriptors, QED

from generator import generate_molecules


# =========================================================
# CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "drug_discovery_v2"

GENERATED_FILE = DATA / "generated_molecules_v2.csv"
SCREENING_FILE = DATA / "molecular_screening_v2.csv"
CANDIDATES_FILE = DATA / "top_drug_like_candidates_v2.csv"
HISTORY_FILE = DATA / "training_history.csv"
CONFIG_FILE = DATA / "model_config.json"
METRICS_FILE = DATA / "final_metrics.json"

st.set_page_config(
    page_title="NEXUS | Molecular Intelligence",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# FUTURISTIC DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>

/* Main application */
.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(0, 214, 230, 0.09), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(132, 80, 255, 0.10), transparent 35%),
        #080D18;
    color: #E8EDF7;
}

/* Remove Streamlit branding */
#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1525 0%, #090F1C 100%);
    border-right: 1px solid rgba(110, 160, 200, 0.13);
}

section[data-testid="stSidebar"] > div {
    padding-top: 2rem;
}

section[data-testid="stSidebar"] * {
    color: #DCE7F5;
}

/* Navigation */
div[role="radiogroup"] {
    gap: 9px;
}

div[role="radiogroup"] label {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(255,255,255,0.055);
    border-radius: 11px;
    padding: 12px 14px;
    transition: 0.2s ease;
}

div[role="radiogroup"] label:hover {
    background: rgba(0, 214, 230, 0.08);
    border-color: rgba(0, 214, 230, 0.3);
}

/* Typography */
h1, h2, h3 {
    color: #F2F6FF !important;
    letter-spacing: -0.7px;
}

p, label, li {
    color: #A9B8CD;
}

.eyebrow {
    color: #4ADCE8;
    text-transform: uppercase;
    letter-spacing: 3px;
    font-size: 0.72rem;
    font-weight: 700;
    margin-bottom: 12px;
}

.hero-title {
    font-size: clamp(2.2rem, 5vw, 3.8rem);
    line-height: 1.05;
    font-weight: 800;
    letter-spacing: -2px;
    color: #F5F8FF;
    margin-bottom: 14px;
}

.gradient-text {
    background: linear-gradient(90deg, #48E0E8, #8E8BFF);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.subtitle {
    color: #91A3BC;
    font-size: 1rem;
    line-height: 1.7;
}

/* Hero panel */
.hero-panel {
    background:
        linear-gradient(115deg, rgba(17, 37, 57, 0.96), rgba(23, 24, 51, 0.92));
    border: 1px solid rgba(88, 210, 225, 0.22);
    border-radius: 22px;
    padding: 36px;
    position: relative;
    overflow: hidden;
    margin-bottom: 25px;
    box-shadow: 0 15px 55px rgba(0,0,0,0.2);
}

.hero-panel:after {
    content: "";
    position: absolute;
    width: 300px;
    height: 300px;
    right: -90px;
    top: -130px;
    border-radius: 50%;
    background: rgba(49, 212, 228, 0.08);
    filter: blur(30px);
}

/* Metric cards */
.metric-card {
    background: linear-gradient(145deg, #121E30, #0D1726);
    border: 1px solid rgba(126, 164, 198, 0.14);
    border-radius: 17px;
    padding: 20px 21px;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.12);
}

.metric-label {
    color: #8FA4BD;
    font-size: 0.77rem;
    text-transform: uppercase;
    letter-spacing: 1.3px;
    margin-bottom: 13px;
}

.metric-value {
    font-size: 2rem;
    font-weight: 750;
    letter-spacing: -1px;
    color: #F1F7FF;
}

.metric-note {
    font-size: 0.76rem;
    color: #4ADCE8;
    margin-top: 5px;
}

/* Content panels */
.panel {
    background: rgba(16, 27, 43, 0.88);
    border: 1px solid rgba(126, 164, 198, 0.13);
    border-radius: 18px;
    padding: 23px;
    margin-bottom: 18px;
}

.panel-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #EAF2FF;
    margin-bottom: 5px;
}

.panel-subtitle {
    color: #8398B3;
    font-size: 0.82rem;
    margin-bottom: 18px;
}

/* Section headings */
.section-heading {
    font-size: 1.35rem;
    font-weight: 750;
    color: #F0F5FF;
    margin-top: 25px;
    margin-bottom: 5px;
}

.section-description {
    font-size: 0.86rem;
    color: #879BB5;
    margin-bottom: 20px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(100deg, #16BFCB, #6679F5);
    color: #06111C !important;
    font-weight: 750;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 1.3rem;
    min-height: 44px;
    transition: 0.2s ease;
}

.stButton > button:hover {
    border: none;
    box-shadow: 0 0 22px rgba(37, 204, 220, 0.25);
    transform: translateY(-1px);
}

/* Inputs */
.stTextInput input,
.stNumberInput input,
.stSelectbox div[data-baseweb="select"],
.stSlider {
    background: #111E30 !important;
    border-radius: 9px;
}

.stSlider [data-baseweb="slider"] {
    color: #35D1DC;
}

/* Dataframes */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(126, 164, 198, 0.15);
    border-radius: 12px;
    overflow: hidden;
}

/* Dividers */
hr {
    border-color: rgba(126, 164, 198, 0.13);
}

/* Molecule display */
.molecule-card {
    background: #111D2E;
    border: 1px solid rgba(75, 210, 220, 0.17);
    border-radius: 15px;
    padding: 16px;
}

/* Status pill */
.status-pill {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 30px;
    color: #58E4D2;
    background: rgba(42, 211, 180, 0.10);
    border: 1px solid rgba(42, 211, 180, 0.22);
    font-size: 0.72rem;
    letter-spacing: 0.5px;
}

/* Download buttons */
.stDownloadButton > button {
    background: rgba(24, 192, 204, 0.09);
    color: #58DDE5 !important;
    border: 1px solid rgba(60, 207, 220, 0.3);
    border-radius: 9px;
}

.stDownloadButton > button:hover {
    border-color: #45DCE5;
    background: rgba(24, 192, 204, 0.17);
}

/* Captions */
.stCaption {
    color: #8499B4;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def read_csv(path):
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


def read_json(path):
    if path.exists():
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def section(title, description=""):
    st.markdown(f"""
    <div class="section-heading">{title}</div>
    <div class="section-description">{description}</div>
    """, unsafe_allow_html=True)


def styled_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#AFC0D6"),
        margin=dict(l=10, r=10, t=35, b=10),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#AFC0D6")
        ),
        xaxis=dict(
            gridcolor="rgba(140,170,200,0.10)",
            zerolinecolor="rgba(140,170,200,0.10)"
        ),
        yaxis=dict(
            gridcolor="rgba(140,170,200,0.10)",
            zerolinecolor="rgba(140,170,200,0.10)"
        )
    )
    return fig


# =========================================================
# SIDEBAR BRANDING AND NAVIGATION
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="padding: 0 5px 22px 5px;">
        <div style="font-size:2rem; margin-bottom:7px;">🧬</div>
        <div style="font-size:1.35rem; font-weight:850; letter-spacing:2px;">
            NEXUS<span style="color:#43D8E2;">.</span>
        </div>
        <div style="font-size:0.68rem; letter-spacing:2px; color:#7890AA;">
            MOLECULAR INTELLIGENCE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "WORKSPACE",
        [
            "Overview",
            "Molecule Generation",
            "Drug Screening",
            "Molecule Explorer",
            "Model Insights",
            "About Project"
        ],
        label_visibility="visible"
    )

    st.markdown("---")

    st.markdown("""
    <div style="font-size:0.72rem; color:#7790AA; letter-spacing:1px;">
        SYSTEM STATUS
    </div>
    <div style="margin-top:10px;">
        <span class="status-pill">● MODEL READY</span>
    </div>
    <div style="font-size:0.72rem; color:#7489A3; margin-top:13px;">
        Transformer V2<br>
        PyTorch · SELFIES · RDKit
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("NEXUS Research Platform · Academic Project")


# =========================================================
# LOAD PROJECT DATA
# =========================================================

generated = read_csv(GENERATED_FILE)
screening = read_csv(SCREENING_FILE)
candidates = read_csv(CANDIDATES_FILE)
history = read_csv(HISTORY_FILE)
config = read_json(CONFIG_FILE)
metrics = read_json(METRICS_FILE)


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    st.markdown("""
    <div class="hero-panel">
        <div class="eyebrow">GENERATIVE AI · DRUG DISCOVERY</div>
        <div class="hero-title">
            Discover the next<br>
            <span class="gradient-text">molecular possibility.</span>
        </div>
        <div class="subtitle">
            An intelligent molecular research workspace powered by a
            custom-trained Transformer model. Generate, analyze and
            screen novel molecular structures.
        </div>
        <br>
        <span class="status-pill">● TRANSFORMER V2 ONLINE</span>
    </div>
    """, unsafe_allow_html=True)

    total = len(generated)

    if not generated.empty and "is_valid" in generated.columns:
        valid = int(generated["is_valid"].fillna(False).sum())
    else:
        valid = total

    validity = (valid / total * 100) if total else 0

    shortlisted = len(candidates)

    unique = (
        generated["canonical_smiles"].nunique()
        if not generated.empty and "canonical_smiles" in generated.columns
        else 0
    )

    cols = st.columns(4)

    with cols[0]:
        metric_card("Molecules Generated", total, "Total generation output")

    with cols[1]:
        metric_card("Valid Structures", valid, f"{validity:.1f}% validity")

    with cols[2]:
        metric_card("Unique Structures", unique, "Distinct valid molecules")

    with cols[3]:
        metric_card("Shortlisted", shortlisted, "Passed screening filters")

    section(
        "Research overview",
        "A snapshot of the molecular generation pipeline."
    )

    left, right = st.columns([1.2, 0.8])

    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Generation pipeline</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-subtitle">From molecular data to computational screening</div>', unsafe_allow_html=True)

        steps = [
            ("01", "ChEMBL Dataset", "Molecular training data"),
            ("02", "SELFIES Encoding", "Molecular tokenization"),
            ("03", "Transformer V2", "Custom generative model"),
            ("04", "Molecule Generation", "New molecular structures"),
            ("05", "RDKit Validation", "Structure validation"),
            ("06", "Drug-Likeness Screen", "Property-based filtering")
        ]

        for number, title, desc in steps:
            st.markdown(f"""
            <div style="display:flex; gap:15px; align-items:center;
                        padding:12px 0; border-bottom:1px solid rgba(130,160,190,.10);">
                <div style="color:#4ADCE8; font-weight:800; font-size:0.85rem;">{number}</div>
                <div>
                    <div style="color:#E8F0FC; font-weight:650;">{title}</div>
                    <div style="color:#8298B2; font-size:0.77rem;">{desc}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Model configuration</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-subtitle">Transformer architecture</div>', unsafe_allow_html=True)

        architecture = [
            ("Embedding dimension", config.get("d_model", 256)),
            ("Attention heads", config.get("nhead", 8)),
            ("Transformer layers", config.get("num_layers", 4)),
            ("Feed-forward dimension", config.get("dim_feedforward", 1024)),
            ("Vocabulary size", config.get("vocab_size", 92)),
            ("Maximum sequence length", config.get("max_len", 160))
        ]

        for label, value in architecture:
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between;
                        padding:10px 0; border-bottom:1px solid rgba(130,160,190,.10);">
                <span style="color:#8DA2BA; font-size:0.82rem;">{label}</span>
                <span style="color:#4ADCE8; font-weight:700;">{value}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

    section("Training performance", "Monitor the model's learning progression.")

    if not history.empty:

        numeric = history.select_dtypes(include="number").columns.tolist()

        if numeric:
            selected = st.selectbox(
                "Training metric",
                numeric,
                index=0
            )

            fig = px.line(
                history,
                y=selected,
                markers=True,
                title=selected.replace("_", " ").title()
            )

            fig.update_traces(line=dict(width=3), marker=dict(size=7))
            st.plotly_chart(styled_chart(fig), use_container_width=True)

    else:
        st.info("Training history is not available.")

    graph1, graph2 = st.columns(2)

    with graph1:
        path = DATA / "training_loss.png"
        if path.exists():
            st.image(str(path), caption="Training and validation loss", use_container_width=True)

    with graph2:
        path = DATA / "token_accuracy.png"
        if path.exists():
            st.image(str(path), caption="Token accuracy", use_container_width=True)


# =========================================================
# MOLECULE GENERATION
# =========================================================

elif page == "Molecule Generation":

    st.markdown("""
    <div class="eyebrow">GENERATIVE ENGINE</div>
    <div class="hero-title" style="font-size:2.7rem;">
        Molecular <span class="gradient-text">generation.</span>
    </div>
    <div class="subtitle">
        Configure the Transformer sampling process and generate new
        molecular structures.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    section("Generation parameters", "Control the number and diversity of generated molecules.")

    col1, col2, col3 = st.columns(3)

    with col1:
        number = st.number_input(
            "Number of molecules",
            min_value=1,
            max_value=500,
            value=10,
            step=5
        )

    with col2:
        temperature = st.slider(
            "Temperature",
            min_value=0.1,
            max_value=1.5,
            value=0.8,
            step=0.1
        )

    with col3:
        top_k = st.number_input(
            "Top-K sampling",
            min_value=1,
            max_value=50,
            value=10
        )

    st.caption(
        "Higher temperature generally increases sampling randomness. "
        "Top-K limits token selection to the most likely options."
    )

    generate_clicked = st.button(
        "✦  Generate molecular structures",
        type="primary",
        use_container_width=True
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if generate_clicked:

        with st.spinner("Transformer is generating molecular structures..."):

            try:
                result = generate_molecules(
                    num_samples=int(number),
                    temperature=float(temperature),
                    top_k=int(top_k)
                )

                if isinstance(result, pd.DataFrame):
                    result_df = result
                else:
                    result_df = read_csv(GENERATED_FILE)

                if result_df.empty:
                    st.warning("No molecules were returned.")
                else:
                    st.session_state["latest_generated"] = result_df
                    st.success(f"Generation complete · {len(result_df)} molecules")

            except Exception as error:
                st.error(f"Generation failed: {error}")

    result_df = st.session_state.get(
        "latest_generated",
        read_csv(GENERATED_FILE)
    )

    if not result_df.empty:

        section("Generation results", "Inspect the latest generated molecular structures.")

        st.dataframe(result_df, use_container_width=True)

        st.download_button(
            "↓ Download generated molecules",
            data=result_df.to_csv(index=False),
            file_name="nexus_generated_molecules.csv",
            mime="text/csv"
        )

        if "is_valid" in result_df.columns:
            valid_count = int(result_df["is_valid"].fillna(False).sum())
        else:
            valid_count = len(result_df)

        a, b, c = st.columns(3)

        with a:
            metric_card("Generated", len(result_df))

        with b:
            metric_card("Valid", valid_count)

        with c:
            rate = valid_count / len(result_df) * 100
            metric_card("Validity", f"{rate:.1f}%")


# =========================================================
# DRUG SCREENING
# =========================================================

elif page == "Drug Screening":

    st.markdown("""
    <div class="eyebrow">MOLECULAR EVALUATION</div>
    <div class="hero-title" style="font-size:2.7rem;">
        Drug-likeness <span class="gradient-text">screening.</span>
    </div>
    <div class="subtitle">
        Evaluate generated molecules using physicochemical properties
        and Lipinski-inspired screening criteria.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    section("Screening criteria", "Molecules are evaluated against the following thresholds.")

    criteria = [
        ("Molecular weight", "≤ 500 Da"),
        ("LogP", "≤ 5"),
        ("Hydrogen bond donors", "≤ 5"),
        ("Hydrogen bond acceptors", "≤ 10"),
        ("TPSA", "≤ 140 Å²"),
        ("QED", "≥ 0.50")
    ]

    cols = st.columns(3)

    for i, (name, value) in enumerate(criteria):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="background:#101D2D; border-radius:11px;
                        padding:13px; margin-bottom:10px;">
                <div style="color:#8298B2; font-size:0.75rem;">{name}</div>
                <div style="color:#50DCE4; font-weight:750; font-size:1.15rem;">
                    {value}
                </div>
            </div>
            """, unsafe_allow_html=True)

    run_screening = st.button(
        "⌕  Run molecular screening",
        type="primary",
        use_container_width=True
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if run_screening:

        if not GENERATED_FILE.exists():
            st.warning("Generate molecules before running screening.")

        else:
            with st.spinner("Evaluating molecular properties..."):

                try:
                    process = subprocess.run(
                        [sys.executable, str(ROOT / "screening.py")],
                        cwd=str(ROOT),
                        capture_output=True,
                        text=True
                    )

                    if process.returncode == 0:
                        st.success("Screening completed.")
                        st.code(process.stdout)
                        st.session_state["screening_completed"] = True
                    else:
                        st.error("Screening failed.")
                        st.code(process.stderr)

                except Exception as error:
                    st.error(str(error))

    candidates = read_csv(CANDIDATES_FILE)
    screening_data = read_csv(SCREENING_FILE)

    section("Shortlisted candidates", "Molecules that passed the configured screening filters.")

    if not candidates.empty:

        cols = st.columns(3)

        with cols[0]:
            metric_card("Shortlisted", len(candidates))

        with cols[1]:
            if "QED" in candidates.columns:
                metric_card("Best QED", f"{candidates['QED'].max():.3f}")
            else:
                metric_card("Best QED", "N/A")

        with cols[2]:
            if "novel_vs_full_dataset" in candidates.columns:
                novel_count = int(candidates["novel_vs_full_dataset"].sum())
                metric_card("Novel candidates", novel_count)
            else:
                metric_card("Novel candidates", "N/A")

        st.dataframe(candidates, use_container_width=True)

        st.download_button(
            "↓ Download shortlisted candidates",
            data=candidates.to_csv(index=False),
            file_name="nexus_shortlisted_candidates.csv",
            mime="text/csv"
        )

    else:
        st.info("No shortlisted candidates are available yet.")

    if not screening_data.empty:
        section("Complete screening report", "All molecules and their screening outcomes.")
        st.dataframe(screening_data, use_container_width=True)


# =========================================================
# MOLECULE EXPLORER
# =========================================================

elif page == "Molecule Explorer":

    st.markdown("""
    <div class="eyebrow">STRUCTURAL ANALYSIS</div>
    <div class="hero-title" style="font-size:2.7rem;">
        Molecule <span class="gradient-text">explorer.</span>
    </div>
    <div class="subtitle">
        Inspect molecular structures and explore their predicted
        physicochemical properties.
    </div>
    """, unsafe_allow_html=True)

    molecules = read_csv(GENERATED_FILE)

    if molecules.empty or "canonical_smiles" not in molecules.columns:

        st.info("No molecular structures available. Generate molecules first.")

    else:

        smiles_values = molecules["canonical_smiles"].dropna().unique().tolist()

        selected_smiles = st.selectbox(
            "Select molecular structure",
            smiles_values
        )

        mol = Chem.MolFromSmiles(str(selected_smiles))

        if mol is not None:

            left, right = st.columns([1.1, 0.9])

            with left:

                st.markdown('<div class="panel">', unsafe_allow_html=True)
                section("2D molecular structure", "RDKit molecular visualization.")

                image = Draw.MolToImage(mol, size=(650, 480))
                st.image(image, use_container_width=True)

                st.markdown('</div>', unsafe_allow_html=True)

            with right:

                st.markdown('<div class="panel">', unsafe_allow_html=True)
                section("Physicochemical properties", "Calculated using RDKit.")

                properties = [
                    ("Molecular weight", f"{Descriptors.MolWt(mol):.3f} Da"),
                    ("LogP", f"{Crippen.MolLogP(mol):.3f}"),
                    ("TPSA", f"{rdMolDescriptors.CalcTPSA(mol):.2f} Å²"),
                    ("QED", f"{QED.qed(mol):.4f}"),
                    ("H-bond donors", rdMolDescriptors.CalcNumHBD(mol)),
                    ("H-bond acceptors", rdMolDescriptors.CalcNumHBA(mol)),
                    ("Rotatable bonds", rdMolDescriptors.CalcNumRotatableBonds(mol)),
                    ("Number of atoms", mol.GetNumAtoms())
                ]

                for name, value in properties:
                    st.markdown(f"""
                    <div style="display:flex; justify-content:space-between;
                                padding:12px 0; border-bottom:1px solid rgba(130,160,190,.10);">
                        <span style="color:#91A5BD; font-size:0.83rem;">{name}</span>
                        <span style="color:#4ADCE8; font-weight:750;">{value}</span>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

            section("Canonical molecular representation", "SELFIES model output converted to canonical SMILES.")

            st.code(selected_smiles, language="text")

            st.download_button(
                "↓ Export molecular representation",
                data=selected_smiles,
                file_name="nexus_molecule.smi",
                mime="text/plain"
            )


# =========================================================
# MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    st.markdown("""
    <div class="eyebrow">MODEL INTELLIGENCE</div>
    <div class="hero-title" style="font-size:2.7rem;">
        Transformer <span class="gradient-text">insights.</span>
    </div>
    <div class="subtitle">
        Explore the architecture and training performance of the
        custom molecular generation model.
    </div>
    """, unsafe_allow_html=True)

    config = read_json(CONFIG_FILE)
    history = read_csv(HISTORY_FILE)
    metrics = read_json(METRICS_FILE)

    section("Architecture specifications", "Core configuration of Transformer V2.")

    architecture = [
        ("Vocabulary size", config.get("vocab_size", 92)),
        ("Embedding dimension", config.get("d_model", 256)),
        ("Attention heads", config.get("nhead", 8)),
        ("Transformer layers", config.get("num_layers", 4)),
        ("Feed-forward dimension", config.get("dim_feedforward", 1024)),
        ("Maximum sequence length", config.get("max_len", 160))
    ]

    cols = st.columns(3)

    for i, (name, value) in enumerate(architecture):
        with cols[i % 3]:
            metric_card(name, value)

    section("Training history", "Review recorded training metrics.")

    if not history.empty:

        st.dataframe(history, use_container_width=True)

        numeric = history.select_dtypes(include="number").columns.tolist()

        if numeric:

            chosen = st.multiselect(
                "Metrics to visualize",
                numeric,
                default=numeric[:2]
            )

            if chosen:
                plot_data = history[chosen].copy()
                fig = go.Figure()

                for column in chosen:
                    fig.add_trace(go.Scatter(
                        x=list(range(1, len(plot_data) + 1)),
                        y=plot_data[column],
                        mode="lines+markers",
                        name=column
                    ))

                fig.update_layout(
                    title="Training progression",
                    xaxis_title="Recorded epoch",
                    yaxis_title="Metric value"
                )

                st.plotly_chart(styled_chart(fig), use_container_width=True)

    else:
        st.info("Training history file not found.")

    section("Saved training visualizations", "Plots exported from the training process.")

    c1, c2 = st.columns(2)

    with c1:
        path = DATA / "training_loss.png"
        if path.exists():
            st.image(str(path), use_container_width=True)

    with c2:
        path = DATA / "token_accuracy.png"
        if path.exists():
            st.image(str(path), use_container_width=True)

    st.caption(
        "Token accuracy measures next-token prediction performance. "
        "It is not equivalent to biological activity or drug-discovery accuracy."
    )


# =========================================================
# ABOUT PROJECT
# =========================================================

elif page == "About Project":

    st.markdown("""
    <div class="eyebrow">RESEARCH PROFILE</div>
    <div class="hero-title" style="font-size:2.7rem;">
        About <span class="gradient-text">NEXUS.</span>
    </div>
    <div class="subtitle">
        Generative AI for molecular discovery and computational
        drug-likeness evaluation.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)

    section("Project overview", "The research problem and proposed computational approach.")

    st.markdown("""
    This project investigates the use of generative deep learning
    for creating new molecular structures.

    A custom Transformer model is trained on molecular data represented
    using SELFIES. The trained model learns patterns in molecular
    sequences and generates new candidate structures.

    Generated structures are then validated and analyzed using RDKit.
    Molecular properties are used to perform an initial drug-likeness
    screening.
    """)

    st.markdown('</div>', unsafe_allow_html=True)

    section("Technology stack", "Tools and libraries used in this implementation.")

    technologies = [
        ("PyTorch", "Deep learning framework"),
        ("Transformer", "Generative neural architecture"),
        ("ChEMBL", "Molecular training dataset"),
        ("SELFIES", "Molecular string representation"),
        ("RDKit", "Chemical structure validation and analysis"),
        ("Streamlit", "Interactive application interface"),
        ("Pandas", "Data processing and analysis"),
        ("Plotly", "Interactive data visualization")
    ]

    for name, description in technologies:
        st.markdown(f"""
        <div class="panel" style="padding:14px 18px; margin-bottom:9px;">
            <span style="color:#4ADCE8; font-weight:750;">{name}</span>
            <span style="color:#91A5BD; margin-left:12px; font-size:0.85rem;">
                {description}
            </span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
        <div class="panel-title">Scientific limitations</div>
        <p>
        Generated molecules and drug-likeness scores are computational
        predictions. They do not demonstrate biological activity,
        therapeutic effectiveness, toxicity, safety, or clinical
        suitability. Experimental validation and further scientific
        evaluation are necessary.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.caption("NEXUS Molecular Intelligence · Academic Research Project")


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.markdown("""
<div style="text-align:center; padding:15px 0 5px 0;">
    <div style="font-size:0.8rem; color:#8298B2; letter-spacing:2px;">
        N E X U S · MOLECULAR INTELLIGENCE
    </div>
    <div style="font-size:0.7rem; color:#536A84; margin-top:7px;">
        GENERATIVE AI FOR DRUG DISCOVERY · RESEARCH INTERFACE
    </div>
</div>
""", unsafe_allow_html=True)
