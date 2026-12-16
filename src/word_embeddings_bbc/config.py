"""Constantes partagées par le notebook, les scripts et les tests."""

from pathlib import Path

RANDOM_STATE = 75006

BBC_URL = "https://cifre.s3.eu-north-1.amazonaws.com/BBC_complete.csv"
PRETRAINED_MODEL = "word2vec-google-news-300"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
