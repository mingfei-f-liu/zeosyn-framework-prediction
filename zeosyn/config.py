"""Paths within the project checkout."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "reports" / "experiments"
MODELS = ROOT / "models"
