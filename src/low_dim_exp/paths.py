import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def embeddings_root() -> Path:
    value = os.environ.get("EMBEDDINGS_ROOT")
    if not value:
        raise RuntimeError("EMBEDDINGS_ROOT is not set. Add it to .env")
    return Path(value)

def index_csv() -> Path:
    value = os.environ.get("INDEX_CSV")
    if not value:
        raise RuntimeError("INDEX_CSV is not set. Add it to .env")
    return Path(value)