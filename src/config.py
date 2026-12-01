"""Chargement de la configuration et des chemins du projet."""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def data_dir() -> Path:
    p = Path(os.getenv("DATA_DIR", "data"))
    return p if p.is_absolute() else (ROOT / p).resolve()


def load_config(name: str) -> dict:
    with open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
