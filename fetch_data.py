#!/usr/bin/env python3
"""Fetches the pre-built DuckDB + ChromaDB data from the public HF dataset
NaiaLo/madtraffic-data if it isn't already present locally.

Used as a startup step for deployments (e.g. Render) that don't bundle the
(large, generated) data/ directory in the image or git repo. No-op if the
data is already there, so it's safe to run on every container start.
"""
import os
from huggingface_hub import hf_hub_download, snapshot_download

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
DB_PATH = os.path.abspath(os.environ.get("DB_PATH", os.path.join(DATA_DIR, "trafico_madrid.duckdb")))
CHROMA_PATH = os.path.abspath(os.environ.get("CHROMA_PATH", os.path.join(DATA_DIR, "chroma_db")))
HF_DATASET_REPO = os.environ.get("HF_DATASET_REPO", "NaiaLo/madtraffic-data")
HF_DB_FILENAME = os.environ.get("HF_DB_FILENAME", "trafico_madrid_light.duckdb")
HF_CHROMA_PREFIX = "chroma_db"  # the folder name as actually stored in the HF dataset repo

# Downloads always land relative to each target's own parent dir, so a
# custom DB_PATH/CHROMA_PATH (not just the "data/" default) is respected.
DB_DIR = os.path.dirname(DB_PATH)
CHROMA_PARENT = os.path.dirname(CHROMA_PATH)


def main():
    os.makedirs(DB_DIR, exist_ok=True)
    os.makedirs(CHROMA_PARENT, exist_ok=True)

    if os.path.exists(DB_PATH):
        print(f"[fetch_data] {DB_PATH} already present, skipping download.")
    else:
        print(f"[fetch_data] Downloading {HF_DB_FILENAME} from {HF_DATASET_REPO} ...")
        downloaded = hf_hub_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            filename=HF_DB_FILENAME,
            local_dir=DB_DIR,
        )
        if os.path.abspath(downloaded) != DB_PATH:
            os.replace(downloaded, DB_PATH)
        print(f"[fetch_data] Saved to {DB_PATH}")

    if os.path.isdir(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        print(f"[fetch_data] {CHROMA_PATH} already present, skipping download.")
    else:
        print(f"[fetch_data] Downloading {HF_CHROMA_PREFIX}/ from {HF_DATASET_REPO} ...")
        snapshot_download(
            repo_id=HF_DATASET_REPO,
            repo_type="dataset",
            allow_patterns=[f"{HF_CHROMA_PREFIX}/*"],
            local_dir=CHROMA_PARENT,
        )
        downloaded_chroma = os.path.join(CHROMA_PARENT, HF_CHROMA_PREFIX)
        if os.path.abspath(downloaded_chroma) != CHROMA_PATH:
            os.replace(downloaded_chroma, CHROMA_PATH)
        print(f"[fetch_data] Saved to {CHROMA_PATH}")


if __name__ == "__main__":
    main()
