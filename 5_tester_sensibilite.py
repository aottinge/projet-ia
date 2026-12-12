"""Étape 5 : quel champ de la fiche décide de la famille ?

    python 5_tester_sensibilite.py

Pour chaque recette de test, on modifie UN seul champ de la fiche du LLM et on regarde si le K-Means
enregistré change la recette de famille :
  - coût    : faible -> moyen, et moyen ou élevé -> faible ;
  - cuisson : four -> plaque de cuisson, et tout autre mode -> four.
On vérifie aussi ce que sépare un K-Means à k = 2 : le coût ou le four ?
Le modèle enregistré n'est pas modifié. Sortie : resultats/sensibilite.csv
"""
import joblib
import pandas as pd
from sklearn.cluster import KMeans

from config import FICHES, GRAINE, MODELE, RECETTES, RESULTATS
from llm import lire_fiches

sauvegarde = joblib.load(MODELE)
pipeline, train = sauvegarde["pipeline"], sauvegarde["train"]
vect = pipeline[0]

fiches = lire_fiches(FICHES)
test = pd.read_csv(RECETTES).query("split == 'test'")
test = pd.DataFrame([fiches[i] for i in test["RecipeId"] if i in fiches])

# 1. Un seul champ modifié à la fois
modifications = {
    "coût": test.assign(cout_estime=test["cout_estime"].map(lambda c: "moyen" if c == "faible" else "faible")),
    "mode de cuisson": test.assign(mode_cuisson=test["mode_cuisson"].map(
        lambda m: "plaque de cuisson" if m == "four" else "four")),
}
avant = pipeline.predict(test)
X = vect.transform(test)
resultat = pd.DataFrame([{
    "champ modifié": champ,
    "recettes de test": len(test),
    "changent de famille": int((pipeline.predict(modifie) != avant).sum()),
    "distance au carré ajoutée (médiane)": round(float(pd.Series(
        ((vect.transform(modifie) - X) ** 2).sum(axis=1)).median()), 2),
} for champ, modifie in modifications.items()])
print(resultat.to_string(index=False))
RESULTATS.mkdir(exist_ok=True)
resultat.to_csv(RESULTATS / "sensibilite.csv", index=False)

# 2. Que sépare k = 2 ?
groupes = pd.Series(KMeans(n_clusters=2, n_init=10, random_state=GRAINE).fit_predict(vect.transform(train)),
                    name="groupe (k = 2)")
print("\n" + pd.crosstab(groupes, train["cout_estime"]).to_string())
print("\n" + pd.crosstab(groupes, (train["mode_cuisson"] == "four").map({True: "four", False: "autre"})).to_string())
