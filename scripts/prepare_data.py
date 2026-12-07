"""Download a ROCOv2 subset and save images + captions locally.

    python -m scripts.prepare_data --n-index 3000 --n-test 100

Writes data/index.json (retrieval pool, from the train split) and
data/test.json (held-out eval cases, from a different split). Keep them separate.
NOTE: field names (image, image_id, caption, cui) match the HF dataset
'eltorio/ROCOv2-radiology' as I know it; verify against the dataset card.
"""
import argparse
import json
import os

from datasets import load_dataset

DATASET = "eltorio/ROCOv2-radiology"


def dump(split: str, n: int, img_dir: str, meta_path: str) -> None:
    os.makedirs(img_dir, exist_ok=True)
    ds = load_dataset(DATASET, split=split).shuffle(seed=0).select(range(n))
    records = []
    for ex in ds:
        path = os.path.join(img_dir, f"{ex['image_id']}.jpg")
        ex["image"].convert("RGB").save(path, quality=90)
        records.append({"id": ex["image_id"], "path": path, "caption": ex["caption"], "cui": ex.get("cui")})
    with open(meta_path, "w") as f:
        json.dump(records, f)
    print(f"{split}: saved {len(records)} -> {meta_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-index", type=int, default=3000)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--index-split", default="train")
    ap.add_argument("--test-split", default="validation")
    a = ap.parse_args()
    dump(a.index_split, a.n_index, "data/images/index", "data/index.json")
    dump(a.test_split, a.n_test, "data/images/test", "data/test.json")
