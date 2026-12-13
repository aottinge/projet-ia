"""Chemins partagés par les scripts et l'application."""
from pathlib import Path

RACINE = Path(__file__).resolve().parent
CSV_BRUT = RACINE / "recipes.csv"
RECETTES = RACINE / "data" / "recettes.csv"
FICHES = RACINE / "data" / "fiches_llm.jsonl"
FICHES_FEW_SHOT = RACINE / "data" / "fiches_llm_few_shot.jsonl"
MODELE = RACINE / "modeles" / "clustering.joblib"
RESULTATS = RACINE / "resultats"
GRAINE = 42
