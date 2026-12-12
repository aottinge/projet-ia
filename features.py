"""Transformer une fiche de recette (sortie du LLM) en vecteur de nombres pour le K-Means.

Le vecteur contient :
  - temps : log(1 + minutes), standardisé. Le log, car 10 min contre 40 min est un écart aussi
    important que 1 h contre 4 h ;
  - coût : 0 / 1 / 2 (faible / moyen / élevé), standardisé ;
  - mode de cuisson : 7 colonnes 0/1 (one-hot) ;
  - ingrédients : une colonne 0/1 par ingrédient du vocabulaire (multi-hot). Le vocabulaire est
    appris sur les recettes d'entraînement : ingrédients présents dans au moins 2 % d'entre elles.

Les colonnes 0/1 ne sont pas standardisées : un ingrédient présent dans 2 % des recettes vaudrait
environ 7 après standardisation et écraserait les autres variables dans le calcul des distances.
"""
from typing import get_args

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from llm import Cout, ModeCuisson

COUTS = list(get_args(Cout))
MODES = list(get_args(ModeCuisson))


class VectoriseurFiche(BaseEstimator, TransformerMixin):
    """Transformateur scikit-learn : fit() apprend sur l'entraînement, transform() s'applique à tout."""

    def __init__(self, freq_min=0.02):
        self.freq_min = freq_min

    def _brut(self, fiches):
        """Fiches -> matrice (une ligne par recette), avant standardisation."""
        df = pd.DataFrame(fiches)

        # 1 colonne : le temps, en log (10 -> 40 min compte autant que 1 h -> 4 h)
        temps = np.log1p(df["temps_total_minutes"].astype(float))

        # 1 colonne : le coût, en nombre (faible = 0, moyen = 1, élevé = 2), car c'est un ordre
        cout = df["cout_estime"].map(COUTS.index).astype(float)

        # 7 colonnes : le mode de cuisson en one-hot (1 dans la colonne du mode, 0 ailleurs)
        modes = [[1.0 if m == mode else 0.0 for mode in MODES] for m in df["mode_cuisson"]]

        # une colonne par ingrédient du vocabulaire : 1 s'il est dans la recette (multi-hot)
        ingredients = [[1.0 if v in liste else 0.0 for v in self.vocabulaire_]
                       for liste in df["ingredients_principaux"]]
        ingredients = np.array(ingredients).reshape(len(df), len(self.vocabulaire_))

        return np.column_stack([temps, cout, np.array(modes), ingredients])

    def fit(self, fiches, y=None):
        df = pd.DataFrame(fiches)
        # Vocabulaire : ingrédients présents dans au moins freq_min (2 %) des recettes d'entraînement
        compte = pd.Series([i for liste in df["ingredients_principaux"] for i in set(liste)]).value_counts()
        self.vocabulaire_ = sorted(compte[compte >= self.freq_min * len(df)].index)
        self.scaler_ = StandardScaler().fit(self._brut(df)[:, :2])   # temps et coût seulement
        return self

    def transform(self, fiches):
        X = self._brut(fiches)
        X[:, :2] = self.scaler_.transform(X[:, :2])
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(["temps (log)", "coût"] + [f"cuisson : {m}" for m in MODES]
                        + [f"ingrédient : {v}" for v in self.vocabulaire_])
