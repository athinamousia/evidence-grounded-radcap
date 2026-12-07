"""Image embeddings with BiomedCLIP (via open_clip). Override with EMBED_MODEL."""
import os
from functools import lru_cache

import numpy as np
import torch
import open_clip
from PIL import Image

MODEL_ID = os.environ.get("EMBED_MODEL", "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-224")


@lru_cache(maxsize=1)
def _load():
    model, preprocess = open_clip.create_model_from_pretrained(MODEL_ID)
    model.eval()
    return model, preprocess


def embed_image(path: str) -> np.ndarray:
    model, preprocess = _load()
    x = preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        v = model.encode_image(x)[0].numpy()
    return v / (np.linalg.norm(v) + 1e-8)
