"""Application « Familles de recettes » : streamlit run app.py

1. l'utilisateur colle une recette en texte libre ;
2. le LLM la transforme en fiche JSON conforme à un schéma (IA générative : sortie structurée) ;
3. le K-Means, entraîné hors de l'application, lui attribue une famille (IA prédictive : clustering).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import FICHES, MODELE, RECETTES
from llm import FicheRecette, extraire_fiche, lire_fiches

st.set_page_config(page_title="Familles de recettes", layout="wide")


@st.cache_resource
def charger():
    """Chargé une seule fois : l'application ne réentraîne jamais le modèle."""
    recettes = pd.read_csv(RECETTES)
    fiches = lire_fiches(FICHES)
    fiches_connues = {t.strip(): fiches[i] for i, t in zip(recettes["RecipeId"], recettes["texte"]) if i in fiches}
    return joblib.load(MODELE), recettes.query("split == 'test'"), fiches_connues


if not MODELE.exists():
    st.error("Modèle introuvable : lancez d'abord 3_entrainer_clustering.py (voir le README).")
    st.stop()
sauvegarde, test, fiches_connues = charger()
pipeline, familles, train = sauvegarde["pipeline"], sauvegarde["familles"], sauvegarde["train"]
vect, kmeans = pipeline[0], pipeline[-1]

NOMS_FAMILLES = {
    0: "Desserts aux noix au four",
    1: "Sans cuisson : sauces, salades, boissons",
    2: "Pâtisseries simples au four",
    3: "Recettes à la plaque, très variées",
    4: "Plats de viande au four",
    5: "Recettes à la plaque, au beurre",
    6: "Gâteaux, biscuits et pains au four",
    7: "Plats de poulet à la plaque",
}
INGREDIENTS_FR = {
    "beef": "bœuf", "brown sugar": "sucre roux", "butter": "beurre", "cheddar cheese": "cheddar",
    "chicken": "poulet", "cream cheese": "fromage frais", "egg": "œuf", "flour": "farine", "garlic": "ail",
    "lemon": "citron", "lime": "citron vert", "mayonnaise": "mayonnaise", "milk": "lait", "onion": "oignon",
    "pecan": "noix de pécan", "potato": "pomme de terre", "raisin": "raisin sec", "sugar": "sucre",
    "tomato": "tomate",
}


def nom_famille(f):
    """Nom en français ; à défaut (modèle réentraîné avec un autre k), le nom automatique du script 3."""
    return NOMS_FAMILLES.get(f, familles[f]["nom"]) if len(familles) == len(NOMS_FAMILLES) else familles[f]["nom"]


def portrait(f):
    d = familles[f]
    c1, c2, c3 = st.columns(3)
    c1.metric("Recettes", d["effectif"])
    c2.metric("Temps médian", f"{d['temps_median_minutes']:.0f} min")
    c3.metric("Coût le plus fréquent", max(d["cout"], key=d["cout"].get))
    st.markdown("**Ingrédients fréquents** : " + ", ".join(
        f"{INGREDIENTS_FR.get(i, i)} ({p:.0%})" for i, p in d["ingredients_frequents"].items()))
    st.markdown("**Modes de cuisson** : " + ", ".join(f"{m} ({p:.0%})" for m, p in d["modes_cuisson"].items()))
    st.markdown("**Recettes typiques** : " + " · ".join(d["exemples"]))


st.title("Familles de recettes")
st.caption(f"K-Means à {sauvegarde['k']} familles, entraîné sur {len(train)} recettes Food.com")
AFFICHER_CLASSER = True
noms_onglets = (["Classer une recette"] if AFFICHER_CLASSER else []) + ["Les familles"]
onglets = dict(zip(noms_onglets, st.tabs(noms_onglets)))

if AFFICHER_CLASSER:
    with onglets["Classer une recette"]:
        if st.button("Prendre une recette de test au hasard"):
            st.session_state.texte = test["texte"].sample(1).iloc[0]
        texte = st.text_area("Collez une recette (anglais ou français)", key="texte", height=300)

        if st.button("Analyser", type="primary"):
            if not texte.strip():
                st.warning("Collez d'abord une recette (ou prenez-en une au hasard).")
                st.stop()
            try:
                with st.spinner("Le LLM remplit la fiche…"):
                    fiche, _ = extraire_fiche(texte)
            except Exception as e:
                if texte.strip() not in fiches_connues:
                    st.error(f"Échec de l'appel au LLM : {e}")
                    st.stop()
                st.warning(f"Le LLM ne répond pas ({type(e).__name__}). Fiche affichée : celle que le LLM "
                           "avait déjà produite pour cette recette (prompt sans exemple, data/fiches_llm.jsonl).")
                fiche = FicheRecette(**fiches_connues[texte.strip()])
            fiche = fiche.model_dump()
            gauche, droite = st.columns(2)
            with gauche:
                st.subheader("1. Fiche extraite par le LLM")
                st.json(fiche)
                inconnus = [i for i in fiche["ingredients_principaux"] if i not in vect.vocabulaire_]
                if inconnus:
                    st.caption("Ingrédients absents du vocabulaire du modèle, donc ignorés : " + ", ".join(inconnus))
            with droite:
                distances = kmeans.transform(vect.transform([fiche]))[0]
                f = int(np.argmin(distances))
                st.subheader(f"2. Famille {f} : {nom_famille(f)}")
                st.markdown("**Distance au centre de chaque famille** (la plus petite l'emporte)")
                st.bar_chart(pd.Series(distances, index=[f"{i} · {nom_famille(i)}" for i in familles]),
                             horizontal=True)
            st.subheader(f"Portrait de la famille {f}")
            portrait(f)

with onglets["Les familles"]:
    for f in familles:
        with st.expander(f"Famille {f} · {nom_famille(f)} ({familles[f]['effectif']} recettes)"):
            portrait(f)
