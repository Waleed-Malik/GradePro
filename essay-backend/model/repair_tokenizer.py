import torch
import json
from pathlib import Path

MODEL_PATH = "training/artifacts/model.pt"
TOKENIZER_PATH = "training/artifacts/tokenizer.json"

checkpoint = torch.load(MODEL_PATH, map_location="cpu")

if "vocab" not in checkpoint:
    raise RuntimeError("Checkpoint does not contain vocab. Training script must be updated.")

vocab = checkpoint["vocab"]

print(f"Extracted vocab size from model.pt: {len(vocab)}")

# Save tokenizer JSON in correct format
out = {"word2idx": vocab}

with open(TOKENIZER_PATH, "w") as f:
    json.dump(out, f, indent=2)

print(f"Tokenizer rebuilt → {TOKENIZER_PATH}")
