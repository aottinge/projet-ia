"""Étape 3 (IA prédictive) : regrouper les recettes en familles avec un K-Means, puis sauvegarder le modèle.

    python 3_entrainer_clustering.py          # k = meilleure silhouette sur le test, entre 4 et 10
    python 3_entrainer_clustering.py --k 6    # k imposé

Expérience : on fait varier k (le nombre de familles) de 2 à 10 et on mesure
  - l'inertie sur l'entraînement (méthode du coude) ;
  - la silhouette sur les recettes de TEST, qui n'ont pas servi à placer les centres.
Sorties : modeles/clustering.joblib, resultats/choix_k.csv, resultats/choix_k.png
"""
import argparse

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline

from config import FICHES, GRAINE, MODELE, RECETTES, RESULTATS
from features import COUTS, VectoriseurFiche
from llm import lire_fiches

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=None)
args = parser.parse_args()

# 1. Les recettes et leur fiche LLM
fiches = lire_fiches(FICHES)
df = pd.read_csv(RECETTES)
df = df[df["RecipeId"].isin(fiches)].reset_index(drop=True)
df = pd.concat([df, pd.DataFrame([fiches[i] for i in df["RecipeId"]])], axis=1)
train, test = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True)
print(f"{len(train)} recettes d'entraînement, {len(test)} de test")


def nouveau_modele(k):
    return Pipeline([("vectoriseur", VectoriseurFiche()),
                     ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=GRAINE))])


# 2. Expérience : choix de k
lignes = []
for k in range(2, 11):
    m = nouveau_modele(k).fit(train)
    X_test = m[0].transform(test)
    lignes.append({"k": k, "inertie (train)": m[-1].inertia_,
                   "silhouette (train)": silhouette_score(m[0].transform(train), m[-1].labels_),
                   "silhouette (test)": silhouette_score(X_test, m[-1].predict(X_test))})
choix = pd.DataFrame(lignes).round(3)
print(choix.to_string(index=False))
RESULTATS.mkdir(exist_ok=True)
choix.to_csv(RESULTATS / "choix_k.csv", index=False)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
a1.plot(choix["k"], choix["inertie (train)"], "o-")
a1.set(title="Méthode du coude", xlabel="k", ylabel="inertie (entraînement)")
a2.plot(choix["k"], choix["silhouette (train)"], "o-", label="entraînement")
a2.plot(choix["k"], choix["silhouette (test)"], "o-", label="test")
a2.set(title="Silhouette (plus haut = familles mieux séparées)", xlabel="k")
a2.legend()
fig.tight_layout()
fig.savefig(RESULTATS / "choix_k.png", dpi=120)

k = args.k or int(choix[choix["k"].between(4, 10)].sort_values("silhouette (test)").iloc[-1]["k"])
print(f"\nk retenu : {k}")

# 3. Modèle final et portrait de chaque famille
modele = nouveau_modele(k).fit(train)
vect, kmeans = modele[0], modele[-1]
X = vect.transform(train)
train["famille"] = kmeans.labels_
train["distance_centre"] = kmeans.transform(X)[np.arange(len(X)), kmeans.labels_]

def frequences(recettes):
    return pd.Series([i for l in recettes["ingredients_principaux"] for i in set(l)]).value_counts() / len(recettes)


freq_globale = frequences(train)
familles = {}
for f, groupe in train.groupby("famille"):
    ingredients = frequences(groupe)
    modes = groupe["mode_cuisson"].value_counts(normalize=True)
    # Nom de la famille : ses 2 ingrédients les plus sur-représentés (fréquence dans la famille divisée
    # par la fréquence dans toutes les recettes), parmi ceux présents dans au moins 25 % de la famille
    typiques = (ingredients[ingredients >= 0.25] / freq_globale).dropna().sort_values(ascending=False)
    nom = f"{' / '.join(typiques.index[:2]) or 'divers'} — {modes.index[0]}"
    familles[int(f)] = {
        "nom": nom,
        "effectif": len(groupe),
        "temps_median_minutes": float(groupe["temps_total_minutes"].median()),
        "cout": groupe["cout_estime"].value_counts(normalize=True).reindex(COUTS, fill_value=0).round(2).to_dict(),
        "modes_cuisson": modes.head(3).round(2).to_dict(),
        "ingredients_frequents": ingredients.head(6).round(2).to_dict(),
        "exemples": groupe.nsmallest(5, "distance_centre")["nom"].tolist(),
    }
    print(f"Famille {f} ({len(groupe)} recettes) : {nom} | ex. : {', '.join(familles[f]['exemples'][:3])}")

MODELE.parent.mkdir(exist_ok=True)
joblib.dump({"pipeline": modele, "k": k, "familles": familles,
             "train": train[["nom", "famille", "temps_total_minutes", "cout_estime", "mode_cuisson",
                             "ingredients_principaux"]]}, MODELE)
print(f"\nModèle enregistré dans {MODELE.relative_to(MODELE.parents[1])}")
