"""Chemins partagés par les scripts et l'application."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
CSV_BRUT = RACINE / "recipes.csv"               # Food.com complet (700 Mo, téléchargé sur Kaggle, non versionné)
RECETTES = RACINE / "data" / "recettes.csv"     # échantillon tiré de recipes.csv
FICHES = RACINE / "data" / "fiches_llm.jsonl"   # fiches extraites par le LLM (prompt sans exemple)
FICHES_FEW_SHOT = RACINE / "data" / "fiches_llm_few_shot.jsonl"
MODELE = RACINE / "modeles" / "clustering.joblib"
RESULTATS = RACINE / "resultats"
GRAINE = 42
