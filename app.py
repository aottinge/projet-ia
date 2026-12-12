"""Application « Familles de recettes » : streamlit run app.py

1. l'utilisateur colle une recette en texte libre ;
2. le LLM la transforme en fiche JSON conforme à un schéma (IA générative : sortie structurée) ;
3. le K-Means, entraîné hors de l'application, lui attribue une famille (IA prédictive : clustering).
"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config import FICHES, MODELE, RECETTES, RESULTATS
from llm import FicheRecette, extraire_fiche, lire_fiches, modele_par_defaut

st.set_page_config(page_title="Familles de recettes", page_icon="🍲", layout="wide")


@st.cache_resource
def charger():
    """Chargé une seule fois : l'application ne réentraîne jamais le modèle."""
    recettes = pd.read_csv(RECETTES)
    # Secours si le LLM ne répond pas : texte d'une recette du corpus -> fiche déjà produite par le LLM (étape 2)
    fiches = lire_fiches(FICHES)
    fiches_connues = {t.strip(): fiches[i] for i, t in zip(recettes["RecipeId"], recettes["texte"]) if i in fiches}
    return joblib.load(MODELE), recettes.query("split == 'test'"), fiches_connues


if not MODELE.exists():
    st.error("Modèle introuvable : lancez d'abord 3_entrainer_clustering.py (voir le README).")
    st.stop()
sauvegarde, test, fiches_connues = charger()
pipeline, familles, train = sauvegarde["pipeline"], sauvegarde["familles"], sauvegarde["train"]
vect, kmeans = pipeline[0], pipeline[-1]


def portrait(f):
    d = familles[f]
    c1, c2, c3 = st.columns(3)
    c1.metric("Recettes", d["effectif"])
    c2.metric("Temps médian", f"{d['temps_median_minutes']:.0f} min")
    c3.metric("Coût le plus fréquent", max(d["cout"], key=d["cout"].get))
    st.markdown("**Ingrédients fréquents** : " + ", ".join(f"{i} ({p:.0%})" for i, p in d["ingredients_frequents"].items()))
    st.markdown("**Modes de cuisson** : " + ", ".join(f"{m} ({p:.0%})" for m, p in d["modes_cuisson"].items()))
    st.markdown("**Recettes typiques** : " + " · ".join(d["exemples"]))


st.title("🍲 Familles de recettes")
st.caption(f"LLM : `{modele_par_defaut()}` · K-Means à {sauvegarde['k']} familles, "
           f"entraîné sur {len(train)} recettes Food.com")
# Onglets masqués pour l'instant (seulement à l'affichage, le code reste) : passer à True pour les réafficher.
AFFICHER_CLASSER = True
AFFICHER_EXPERIENCES = False
noms_onglets = (["Classer une recette"] if AFFICHER_CLASSER else []) + ["Les familles"] \
               + (["Expériences"] if AFFICHER_EXPERIENCES else [])
onglets = dict(zip(noms_onglets, st.tabs(noms_onglets)))

if AFFICHER_CLASSER:
    with onglets["Classer une recette"]:
        if "texte" not in st.session_state:
            st.session_state.texte = test["texte"].iloc[0]
        if st.button("🎲 Prendre une recette de test au hasard"):
            st.session_state.texte = test["texte"].sample(1).iloc[0]
        texte = st.text_area("Collez une recette (anglais ou français)", key="texte", height=300)
        few_shot = st.checkbox("Prompt avec deux exemples (few-shot)")

        if st.button("Analyser", type="primary"):
            try:
                with st.spinner("Le LLM remplit la fiche…"):
                    fiche, _ = extraire_fiche(texte, few_shot=few_shot)
            except Exception as e:
                if texte.strip() not in fiches_connues:
                    st.error(f"Échec de l'appel au LLM : {e}")
                    st.stop()
                # Le LLM ne répond pas (souvent une erreur 503 chez Gemini), mais cette recette est dans le corpus :
                # on montre la fiche que le LLM avait produite lors de l'extraction (data/fiches_llm.jsonl).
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
                st.subheader(f"2. Famille {f} : {familles[f]['nom']}")
                st.markdown("**Distance au centre de chaque famille** (la plus petite l'emporte)")
                st.bar_chart(pd.Series(distances, index=[f"{i} · {familles[i]['nom']}" for i in familles]),
                             horizontal=True)
            st.subheader(f"Portrait de la famille {f}")
            portrait(f)

with onglets["Les familles"]:
    for f in familles:
        with st.expander(f"Famille {f} · {familles[f]['nom']} ({familles[f]['effectif']} recettes)"):
            portrait(f)

if AFFICHER_EXPERIENCES:
    with onglets["Expériences"]:
        st.subheader("Clustering : combien de familles ?")
        if (RESULTATS / "choix_k.csv").exists():
            st.image(str(RESULTATS / "choix_k.png"))
            st.dataframe(pd.read_csv(RESULTATS / "choix_k.csv"), hide_index=True)
            st.caption("Silhouette : proche de 1 si chaque recette est bien plus proche de sa famille que des autres, "
                       "proche de 0 si les familles se chevauchent. Celle du test est calculée sur des recettes "
                       "qui n'ont pas servi à l'entraînement.")
        st.subheader("Sortie structurée : prompt sans exemple ou avec deux exemples ?")
        if (RESULTATS / "evaluation_llm.csv").exists():
            st.dataframe(pd.read_csv(RESULTATS / "evaluation_llm.csv", index_col=0))
            st.caption("Évalué sur les recettes de test, par comparaison aux données de Food.com.")
        else:
            st.info("Lancez 4_evaluer_llm.py pour afficher cette expérience.")
