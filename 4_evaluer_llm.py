"""Étape 4 (IA générative) : évaluer les fiches du LLM, prompt sans exemple contre prompt avec deux exemples.

    python 4_evaluer_llm.py

Les recettes de test servent de cas annotés : Food.com donne la vérité pour trois champs sur quatre.
  - temps_total_minutes    <-> TotalTime saisi par l'auteur de la recette
  - mode_cuisson           <-> mots-clés « Oven », « Stove Top », « No Cook »… (quand un seul est présent)
  - ingredients_principaux <-> liste complète des ingrédients : un ingrédient extrait absent de la liste
                               est « inventé » par le LLM
Le coût n'a pas de vérité dans Food.com : il n'est pas évalué (voir les limites dans le README).
Sortie : resultats/evaluation_llm.csv
"""
import re

import pandas as pd

from config import FICHES, FICHES_FEW_SHOT, RECETTES, RESULTATS
from llm import lire_fiches

test = pd.read_csv(RECETTES).query("split == 'test'").set_index("RecipeId")
test["ingredients_reels"] = test["ingredients_reels"].fillna("").str.split(" | ", regex=False)
prompts = {"sans exemple": lire_fiches(FICHES), "avec 2 exemples (few-shot)": lire_fiches(FICHES_FEW_SHOT)}
# Comparaison équitable : les mêmes recettes de test pour les deux prompts
ids = sorted(set(test.index) & set(prompts["sans exemple"]) & set(prompts["avec 2 exemples (few-shot)"]))
if not ids:
    raise SystemExit("Pas de fiches de test : lancez d'abord 2_extraire_fiches.py (voir le README)")


def mots(texte):
    """Mots d'un ingrédient, au singulier approximatif : 'Apples' -> {'apple'}, 'berries' -> {'berry'}."""
    resultat = set()
    for m in re.findall(r"[a-z]+", texte.lower()):
        if m.endswith("ies") and len(m) > 4:
            m = m[:-3] + "y"
        elif m.endswith("oes") and len(m) > 4:
            m = m[:-2]
        elif m.endswith("s") and not m.endswith("ss") and len(m) > 3:
            m = m[:-1]
        resultat.add(m)
    return resultat


def present(extrait, reels):
    """Vrai si tous les mots de l'ingrédient extrait se trouvent dans un des ingrédients de la recette."""
    return any(mots(extrait) <= mots(r) for r in reels)


lignes = []
for nom, fiches in prompts.items():
    r = pd.DataFrame([fiches[i] for i in ids], index=ids).join(test)
    rapport = r["temps_total_minutes"] / r["temps_reel_minutes"]
    avec_mode = r.dropna(subset=["mode_cuisson_mots_cles"])
    trouves = [present(i, reels) for l, reels in zip(r["ingredients_principaux"], r["ingredients_reels"]) for i in l]
    lignes.append({
        "prompt": nom,
        "recettes de test": len(r),
        "temps : erreur médiane (min)": (r["temps_total_minutes"] - r["temps_reel_minutes"]).abs().median(),
        "temps : part à ±25 %": rapport.between(0.75, 1.25).mean(),
        "mode de cuisson : exactitude": (avec_mode["mode_cuisson"] == avec_mode["mode_cuisson_mots_cles"]).mean(),
        "mode de cuisson : recettes vérifiables": len(avec_mode),
        "ingrédients : part non inventés": sum(trouves) / len(trouves),
    })
    erreurs = r.assign(ecart=(r["temps_total_minutes"] - r["temps_reel_minutes"]).abs()).nlargest(3, "ecart")
    print(f"--- {nom} : plus grosses erreurs de temps\n"
          + erreurs[["nom", "temps_reel_minutes", "temps_total_minutes"]].to_string() + "\n")

resultat = pd.DataFrame(lignes).set_index("prompt").T
pd.set_option("display.float_format", "{:.3f}".format)
print(resultat.to_string())
RESULTATS.mkdir(exist_ok=True)
resultat.round(3).to_csv(RESULTATS / "evaluation_llm.csv")
