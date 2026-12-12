"""Étape 1 : tirer un échantillon de recettes de recipes.csv et écrire chaque recette en texte libre.

    python 1_preparer_donnees.py

Entrée  : recipes.csv (Kaggle « Food.com - Recipes and Reviews », CC0), à placer à la racine du projet
Sortie  : data/recettes.csv (500 recettes : environ 400 d'entraînement, 100 de test)
"""
import re

import numpy as np
import pandas as pd

from config import CSV_BRUT, GRAINE, RECETTES

N_RECETTES = 500
PART_TEST = 1 / 6

# Mots-clés Food.com qui indiquent le mode de cuisson : ils servent de vérité pour évaluer le LLM.
MOTS_CLES_CUISSON = {"Oven": "four", "Stove Top": "plaque de cuisson", "Stir Fry": "plaque de cuisson",
                     "Broil/Grill": "grill ou barbecue", "Deep Fried": "friture",
                     "Pressure Cooker": "mijoteuse ou autocuiseur", "Microwave": "micro-ondes",
                     "No Cook": "sans cuisson"}


def vecteur_r(valeur):
    """Food.com stocke les listes au format R : 'c("a", "b")' -> ['a', 'b']."""
    if not isinstance(valeur, str):
        return []
    if not valeur.startswith("c("):
        return [valeur.strip('"')]
    return [m.group(1) for m in re.finditer(r'"((?:[^"\\]|\\.)*)"|NA', valeur[2:-1])]


def duree_minutes(iso):
    """Durée ISO 8601 : 'PT1H30M' -> 90. Renvoie None si le format est inconnu."""
    if not isinstance(iso, str):
        return None
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?", iso)   # groupe 1 = heures, groupe 2 = minutes
    if m is None or (m.group(1) is None and m.group(2) is None):
        return None
    heures = int(m.group(1) or 0)
    minutes = int(m.group(2) or 0)
    return heures * 60 + minutes


def mode_cuisson(mots_cles):
    """Mode de cuisson d'après les mots-clés, seulement s'il n'y en a qu'un (sinon inconnu)."""
    modes = {MOTS_CLES_CUISSON[m] for m in mots_cles if m in MOTS_CLES_CUISSON}
    return modes.pop() if len(modes) == 1 else None


def texte_libre(nom, ingredients, quantites, instructions):
    """La recette telle qu'un utilisateur la collerait : nom, ingrédients, étapes.
    Ni la durée ni les mots-clés : c'est au LLM de les retrouver."""
    lignes = [f"- {q} {i}" if q else f"- {i}" for q, i in zip(quantites, ingredients)]
    etapes = [f"{n}. {e.strip()}" for n, e in enumerate(instructions, 1) if e]
    return f"{nom}\n\nIngredients:\n" + "\n".join(lignes) + "\n\nInstructions:\n" + "\n".join(etapes)


print("Lecture de recipes.csv (une minute environ)…")
df = pd.read_csv(CSV_BRUT, usecols=["RecipeId", "Name", "TotalTime", "RecipeCategory", "Keywords", "ReviewCount",
                                    "RecipeIngredientQuantities", "RecipeIngredientParts", "RecipeInstructions"])
print(f"{len(df):,} recettes")

# Nettoyage : recettes notées au moins 3 fois, durée plausible, catégorie qui décrit un plat
df = df[df["ReviewCount"] >= 3]
df = df[~df["RecipeCategory"].fillna("<").str.startswith("<")]   # écarte « < 30 Mins », etc.
df["temps_reel_minutes"] = df["TotalTime"].map(duree_minutes)
df = df[df["temps_reel_minutes"].between(1, 48 * 60)]
# Food.com perd parfois des ingrédients (la liste des noms est plus courte que celle des quantités) :
# on garde les recettes où les deux listes sont alignées, pour que le texte soit complet.
df = df[df["RecipeIngredientParts"].map(lambda v: len(vecteur_r(v)))
        == df["RecipeIngredientQuantities"].map(lambda v: len(vecteur_r(v)))]
df = df[df["RecipeIngredientParts"].notna()]
df = df[df["RecipeCategory"].isin(df["RecipeCategory"].value_counts().head(20).index)]
print(f"{len(df):,} recettes après nettoyage")

ech = df.sample(n=N_RECETTES, random_state=GRAINE).reset_index(drop=True)
ingredients = ech["RecipeIngredientParts"].map(vecteur_r)
sortie = pd.DataFrame({
    "RecipeId": ech["RecipeId"],
    "nom": ech["Name"],
    "categorie": ech["RecipeCategory"],
    "temps_reel_minutes": ech["temps_reel_minutes"].astype(int),
    "mode_cuisson_mots_cles": ech["Keywords"].map(vecteur_r).map(mode_cuisson),
    "ingredients_reels": [" | ".join(i for i in ing if i) for ing in ingredients],
    "texte": [texte_libre(n, i, vecteur_r(q), vecteur_r(e)) for n, i, q, e in
              zip(ech["Name"], ingredients, ech["RecipeIngredientQuantities"], ech["RecipeInstructions"])],
})
# Séparation entraînement / test : le test sert à évaluer le clustering et le LLM sur des recettes non vues
sortie["split"] = np.where(np.random.default_rng(GRAINE).random(len(sortie)) < PART_TEST, "test", "train")

RECETTES.parent.mkdir(exist_ok=True)
sortie.to_csv(RECETTES, index=False)
print(f"{len(sortie)} recettes écrites dans data/recettes.csv :", sortie["split"].value_counts().to_dict())
print("\nExemple de texte envoyé au LLM :\n" + sortie["texte"][0][:800])
