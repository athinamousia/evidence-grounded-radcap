"""Similar-image retrieval over the ROCOv2 index.

Build once:  python -m tools.retrieve        (reads data/index.json)
"""
import json
import os
from functools import lru_cache

import numpy as np

from tools.embed import embed_image

META_PATH = "data/index.json"
VEC_PATH = "data/index_vecs.npy"


def build_index() -> None:
    meta = json.load(open(META_PATH))
    vecs = np.stack([embed_image(r["path"]) for r in meta])
    np.save(VEC_PATH, vecs)
    print(f"Indexed {len(meta)} images -> {VEC_PATH}")


@lru_cache(maxsize=1)
def _load():
    return json.load(open(META_PATH)), np.load(VEC_PATH)


def retrieve(path: str, k: int = 3) -> dict:
    meta, vecs = _load()
    sims = vecs @ embed_image(path)
    out = []
    for i in np.argsort(-sims):
        if os.path.abspath(meta[i]["path"]) == os.path.abspath(path):
            continue
        out.append({"rank": len(out) + 1, "id": meta[i]["id"],
                    "similarity": round(float(sims[i]), 4), "caption": meta[i]["caption"]})
        if len(out) == k:
            break
    return {"similar_cases": out}


if __name__ == "__main__":
    build_index()
