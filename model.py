
import json
import math
from pathlib import Path

import torch
import torch.nn as nn


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR / "drug_discovery_v2"

CONFIG_PATH = PROJECT_DIR / "model_config.json"
CHECKPOINT_PATH = PROJECT_DIR / "best_transformer_v2.pt"
TOKENIZER_PATH = PROJECT_DIR / "tokenizer.json"


# ==========================================
# DEVICE
# ==========================================

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")


# ==========================================
# TRANSFORMER V2 ARCHITECTURE
# ==========================================

class DrugDiscoveryTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        d_model,
        n_heads,
        n_layers,
        ffn_dim,
        max_len,
        pad_id,
        dropout=0.15
    ):
        super().__init__()

        self.d_model = d_model
        self.max_len = max_len
        self.pad_id = pad_id

        # Token embeddings
        self.token_embedding = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id
        )

        # Positional embeddings
        self.position_embedding = nn.Embedding(
            max_len,
            d_model
        )

        self.embedding_dropout = nn.Dropout(dropout)

        # Transformer encoder with causal masking
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False
        )

        self.final_norm = nn.LayerNorm(d_model)

        self.output_layer = nn.Linear(
            d_model,
            vocab_size,
            bias=False
        )

        # Tie input and output embedding weights
        self.output_layer.weight = self.token_embedding.weight

        self._initialize_weights()

    def _initialize_weights(self):

        nn.init.normal_(
            self.token_embedding.weight,
            mean=0.0,
            std=0.02
        )

        nn.init.normal_(
            self.position_embedding.weight,
            mean=0.0,
            std=0.02
        )

    def forward(self, input_ids):

        batch_size, seq_len = input_ids.shape

        if seq_len > self.max_len:
            raise ValueError(
                "Input exceeds maximum sequence length."
            )

        positions = torch.arange(
            seq_len,
            device=input_ids.device
        ).unsqueeze(0)

        # Embeddings
        x = (
            self.token_embedding(input_ids)
            * math.sqrt(self.d_model)
        )

        x = x + self.position_embedding(positions)
        x = self.embedding_dropout(x)

        # Causal attention mask
        causal_mask = torch.triu(
            torch.ones(
                seq_len,
                seq_len,
                device=input_ids.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        # Ignore padding tokens
        padding_mask = input_ids.eq(self.pad_id)

        # Transformer processing
        x = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=padding_mask
        )

        x = self.final_norm(x)

        logits = self.output_layer(x)

        return logits


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

def load_model():

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Model configuration not found: {CONFIG_PATH}"
        )

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Trained checkpoint not found: {CHECKPOINT_PATH}"
        )

    with open(CONFIG_PATH, "r") as file:
        config = json.load(file)

    model = DrugDiscoveryTransformer(
        vocab_size=config["vocab_size"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_layers"],
        ffn_dim=config["ffn_dim"],
        max_len=config["max_len"],
        pad_id=config["pad_id"],
        dropout=config["dropout"]
    )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    return model, config


# ==========================================
# TEST MODEL LOADING
# ==========================================

if __name__ == "__main__":

    print("Loading Drug Discovery Transformer V2...")

    model, config = load_model()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    print("\n========== MODEL LOADED SUCCESSFULLY ==========")
    print("Device:", DEVICE)
    print("Vocabulary size:", config["vocab_size"])
    print("Embedding dimension:", config["d_model"])
    print("Attention heads:", config["n_heads"])
    print("Transformer layers:", config["n_layers"])
    print("Feed-forward dimension:", config["ffn_dim"])
    print("Maximum sequence length:", config["max_len"])
    print("Trainable parameters:", f"{total_parameters:,}")

    # Test a sample forward pass
    sample_input = torch.tensor(
        [[config["bos_id"], 4, 5, 6]],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():
        output = model(sample_input)

    print("Test input shape:", tuple(sample_input.shape))
    print("Test output shape:", tuple(output.shape))
    print("Checkpoint epoch:", checkpoint_epoch if False else "Loaded")
