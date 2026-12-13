# Familles de recettes — Clustering × Sorties structurées

Sujet 2 du projet. On colle une recette en texte libre dans l'application. Un **LLM** en extrait une fiche JSON qui respecte un schéma : ingrédients principaux, temps, coût estimé et mode de cuisson. Un **K-Means**, entraîné sur les fiches de centaines de recettes, indique ensuite à quelle famille de recettes elle appartient.

```
recette (texte libre) ──LLM, sortie structurée──▶ fiche JSON ──vectorisation──▶ K-Means ──▶ famille
```

## Installation et lancement

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                 # puis mettre sa clé Gemini dans .env
streamlit run app.py
```

Le modèle entraîné (`modeles/`), les fiches du LLM (`data/`) et les résultats (`resultats/`) sont dans le dépôt. L'application se lance donc directement. Seul le bouton « Analyser » appelle le LLM et a besoin de la clé.

L'application a deux onglets :
- **Classer une recette** : on colle une recette (ou on en prend une de test au hasard). À gauche, la fiche JSON produite par le LLM ; à droite, la famille choisie par le K-Means et la distance de la recette au centre de chaque famille. Si le LLM ne répond pas et que la recette fait partie du corpus, l'application affiche la fiche déjà produite lors de l'extraction, avec un avertissement.
- **Les familles** : le portrait de chacune des 8 familles.

Trois recettes de démonstration, avec leur fiche et leur famille attendues, sont dans `demo/DEMO.md`.

Pour tout refaire depuis le début, dans l'ordre :

| Script | Rôle |
|---|---|
| `1_preparer_donnees.py` | tire 500 recettes de `recipes.csv`, les écrit en texte libre et les sépare en entraînement (404) et test (96) |
| `2_extraire_fiches.py --pause 4.2` | envoie chaque recette au LLM ; les fiches sont enregistrées dans `data/fiches_llm.jsonl` |
| `2_extraire_fiches.py --few-shot --split test --pause 4.2 --sortie data/fiches_llm_few_shot.jsonl` | même chose avec le prompt à deux exemples, sur le test seulement |
| `3_entrainer_clustering.py` | expérience sur k, entraînement du K-Means, sauvegarde avec `joblib` |
| `4_evaluer_llm.py` | expérience : prompt sans exemple contre prompt avec deux exemples |
| `5_tester_sensibilite.py` | expérience : quel champ de la fiche décide de la famille ? |

Le script 2 sert aussi de cache : une recette déjà traitée n'est jamais renvoyée au LLM. On peut donc l'arrêter et le relancer.

**Clé d'API.** Elle est lue dans `.env`, qui est exclu du dépôt par `.gitignore`. Elle n'apparaît jamais dans le code.

## Données

- **Food.com – Recipes and Reviews**, de [irkaal sur Kaggle](https://www.kaggle.com/datasets/irkaal/foodcom-recipes-and-reviews), sous licence **CC0** (domaine public). Le fichier compte 522 517 recettes en anglais. `recipes.csv` (700 Mo) est le **seul jeu de données** du projet. Il est trop lourd pour GitHub : il faut le télécharger sur Kaggle et le placer à la racine.
- `data/recettes.csv` est un échantillon de 500 recettes tiré de `recipes.csv`. Les recettes retenues ont au moins 3 avis, une durée plausible et une liste d'ingrédients complète, et appartiennent aux 20 catégories les plus fréquentes. Le texte envoyé au LLM ne contient que le nom, les ingrédients et les étapes : la durée et les mots-clés en sont retirés, puisque c'est au LLM de les retrouver.
- `data/fiches_llm*.jsonl` contient les fiches produites par le LLM à partir de ces recettes.

## Rôle des deux notions

### IA générative : sortie structurée (`llm.py`)

Le schéma est une classe Pydantic `FicheRecette` :

| Champ | Type |
|---|---|
| `ingredients_principaux` | liste de 3 à 6 noms génériques, en anglais, au singulier |
| `temps_total_minutes` | entier ; les temps de repos et de réfrigération comptent |
| `cout_estime` | `Literal["faible", "moyen", "élevé"]` |
| `mode_cuisson` | `Literal` parmi 7 valeurs : four, plaque de cuisson, grill ou barbecue, friture, mijoteuse ou autocuiseur, micro-ondes, sans cuisson |

L'appel se fait avec `client.chat.completions.parse(response_format=FicheRecette)` et une température de 0. Les `Literal` interdisent au LLM d'inventer une valeur, par exemple « bon marché » au lieu de « faible ». La recette est placée entre des balises `<recette>`, et le prompt système précise que ce texte est une donnée, pas une instruction (protection contre l'injection de prompt).

**Le format est garanti, pas le contenu.** Le schéma oblige le LLM à choisir entre « faible », « moyen » et « élevé », mais pas à choisir la bonne valeur. Une fiche peut donc être valide et fausse, d'où l'évaluation de chaque champ (voir les expériences).

**Sans le LLM, pas de clustering possible.** Une recette collée par l'utilisateur est un texte libre, alors que le K-Means a besoin de nombres. C'est la fiche qui fait le lien.

### IA prédictive : clustering K-Means (`features.py`, `3_entrainer_clustering.py`)

Chaque fiche devient un vecteur de **50 nombres** :
- 1 pour le temps, sous la forme `log(1 + minutes)` puis standardisé ;
- 1 pour le coût (0, 1 ou 2), standardisé ;
- 7 pour le mode de cuisson, en one-hot (une case par mode) ;
- 41 pour les ingrédients, en multi-hot : une case par ingrédient présent dans au moins 2 % des recettes d'entraînement.

Les colonnes 0/1 ne sont pas standardisées. Sinon, un ingrédient rare prendrait une valeur d'environ 7 et écraserait tout le reste dans les distances.

Le K-Means (`n_init=10`) regroupe les recettes d'entraînement. Chaque famille est décrite par son effectif, son temps médian, son coût, ses ingrédients et modes fréquents, et ses recettes les plus proches du centre. Le K-Means ne donne que des numéros : le script 3 propose un nom à partir des deux ingrédients les plus sur-représentés dans la famille et de son mode de cuisson le plus fréquent, et c'est nous qui avons choisi, en lisant ces portraits, les noms en français affichés dans l'application. Le modèle est enregistré avec `joblib` et chargé une seule fois par l'application (`st.cache_resource`).

**Sans le clustering, pas de famille.** Le LLM sait décrire une recette, mais il ne connaît pas les familles qui structurent ce corpus.

## Expériences et résultats

### Clustering : combien de familles ?

Nous avons fait varier k de 2 à 10, avec deux mesures :
- l'**inertie** sur l'entraînement, pour la méthode du coude ;
- la **silhouette** sur l'entraînement et sur les recettes de **test**, qui n'ont pas servi à placer les centres.

Fiches du LLM : 404 recettes d'entraînement et 96 de test (`resultats/choix_k.csv`, `resultats/choix_k.png`).

| k | 2 | 3 | 4 | 5 | 6 | 7 | **8** | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| silhouette (train) | 0,199 | 0,148 | 0,152 | 0,151 | 0,149 | 0,133 | **0,152** | 0,140 | 0,139 |
| silhouette (test) | 0,211 | 0,147 | 0,144 | 0,152 | 0,150 | 0,134 | **0,160** | 0,150 | 0,157 |

- La meilleure silhouette est à k = 2, mais ce découpage n'est pas utile : il sépare seulement les recettes à coût « faible » des autres (voir l'expérience de sensibilité ci-dessous).
- Entre 4 et 10, la silhouette sur le test est la plus haute pour **k = 8**, et c'est la valeur retenue. La courbe d'inertie ne montre pas de coude net.
- Les silhouettes sur l'entraînement et sur le test sont proches. Les familles valent donc aussi pour des recettes non vues : le modèle ne s'est pas contenté d'apprendre les recettes d'entraînement.
- La silhouette reste faible (environ 0,15). Les familles se chevauchent : beaucoup de recettes sont à mi-chemin entre deux familles.

Les 8 familles obtenues :

| Famille | Recettes | Coût | Description |
|---|---|---|---|
| 0 | 32 | moyen | desserts aux noix (noix de pécan, cream cheese) au four |
| 1 | 41 | faible | sans cuisson : sauces, salades, boissons |
| 2 | 37 | faible | pâtisseries simples (sucre, farine) au four |
| 3 | 73 | moyen | recettes à la plaque, très variées |
| 4 | 36 | moyen | plats de viande (poulet, oignon) au four |
| 5 | 70 | faible | recettes à la plaque, au beurre |
| 6 | 98 | faible | gâteaux, biscuits et pains (farine, œuf) au four |
| 7 | 17 | moyen | plats de poulet à la plaque (poulet, ail) |

Chaque famille est presque « pure » en coût : 4 familles à coût faible, 4 à coût moyen. L'expérience suivante explique pourquoi.

### Clustering : quel champ de la fiche décide de la famille ?

`5_tester_sensibilite.py` reprend les 96 fiches de test et modifie **un seul champ** à la fois, puis regarde si le K-Means enregistré change la recette de famille (`resultats/sensibilite.csv`) :

| champ modifié | recettes qui changent de famille | distance au carré ajoutée (médiane) |
|---|---|---|
| coût (faible ↔ moyen) | **96 / 96** | 3,69 |
| mode de cuisson (four ↔ plaque) | 63 / 96 | 2,00 |

- **Le coût décide seul de la moitié du découpage.** Modifier le coût fait changer de famille *toutes* les recettes. À k = 2, les deux groupes correspondent exactement à « coût faible » (246 recettes) contre « coût moyen ou élevé » (158), alors que le four est réparti dans les deux.
- L'explication est géométrique : après standardisation, passer de « faible » à « moyen » déplace la recette d'environ 1,9 écart-type, soit une distance au carré de 3,7. Changer de mode de cuisson (one-hot) ne coûte que 2 (un 1 qui devient 0, un 0 qui devient 1), et un ingrédient seulement 1.
- C'est un choix de pondération, et il est discutable : le coût est le champ le moins fiable de la fiche (il n'est pas évalué, voir plus bas), mais c'est lui qui pèse le plus. Diviser la colonne coût par 2, ou la retirer, donnerait des familles davantage fondées sur les ingrédients.

Les recettes de démonstration (`demo/DEMO.md`) le montrent sur un exemple. Le poulet sauté à l'ail (2 blancs, 15 min, coût « faible ») tombe dans la famille 5, « recettes à la plaque, au beurre ». Le poulet mariné (4 blancs, 2 h de marinade, coût « moyen ») a les mêmes ingrédients principaux et le même mode de cuisson, mais tombe dans la famille 7, « plats de poulet à la plaque ». Avec seulement 2 blancs de poulet, le LLM estime le coût « faible », et la même recette marinée tombe dans la famille 2, « pâtisseries simples au four » : l'estimation du coût par le LLM décide de la famille.

### Sortie structurée : prompt sans exemple ou avec deux exemples (few-shot) ?

Les deux prompts sont évalués sur les mêmes recettes de test. Food.com fournit la vérité pour trois champs sur quatre :
- **temps** : comparé au `TotalTime` saisi par l'auteur ;
- **mode de cuisson** : comparé aux mots-clés Food.com (« Oven », « Stove Top », « No Cook »…), quand un seul mode est cité ;
- **ingrédients** : un ingrédient extrait qui n'apparaît pas dans la liste complète de la recette est compté comme « inventé ».

Les deux exemples du prompt few-shot ont été rédigés par nous. Ils ne viennent pas du jeu de données, pour qu'aucune recette évaluée ne serve aussi d'exemple.

Mesures sur 96 recettes de test (`resultats/evaluation_llm.csv`), avec le modèle `gemini-3.5-flash-lite`, en novembre 2026 :

| | sans exemple | avec 2 exemples |
|---|---|---|
| temps : erreur médiane | 10 min | 10 min |
| temps : part des recettes à ±25 % du vrai temps | 58 % | 51 % |
| mode de cuisson : exactitude (24 recettes vérifiables) | 92 % | 96 % |
| ingrédients : part non inventés | 97,3 % | 96,6 % |
| tokens envoyés par recette | environ 270 | environ 635 |

- **Les exemples n'apportent pas d'amélioration nette.** Le mode de cuisson gagne une recette sur 24, mais le temps est un peu moins bien estimé. Sur si peu de recettes, ces écarts ne sont pas significatifs.
- En revanche, le prompt avec exemples coûte **2,4 fois plus de tokens**. L'application garde donc par défaut le prompt sans exemple. Le schéma Pydantic, avec la description de chaque champ, suffit à guider ce LLM.
- Les grosses erreurs de temps sont souvent des cas ambigus. Pour « Oven-Dried Herbed Tomatoes », l'auteur indique 1 220 min et le LLM 720 min. Pour « Ezy-Sauce Tomato Relish », le LLM compte un temps de repos que l'auteur n'a pas compté.
- Les ingrédients « inventés » viennent souvent du nom de la recette, par exemple « chocolate » dans un titre alors que la recette n'en contient pas.

## Limites

- **Un coût qui pèse trop lourd.** Le coût estimé par le LLM, champ non vérifié, sépare à lui seul les familles en deux moitiés (expérience de sensibilité). Un LLM qui hésite entre « faible » et « moyen » change donc la famille de la recette.
- **Des familles qui se chevauchent.** La silhouette est faible (environ 0,15). La famille 3 (« recettes à la plaque, très variées ») regroupe ce qui ne rentre ailleurs. Le K-Means suppose des groupes « ronds » de taille comparable (les nôtres vont de 17 à 98 recettes), ce qui n'est pas le cas des recettes. On essaierait une classification ascendante hiérarchique (CAH) ou DBSCAN.
- **Un score de test un peu optimiste.** k a été choisi d'après la silhouette sur le test : ces recettes ont donc servi à choisir le modèle. Il faudrait un jeu de validation séparé, et garder le test pour la mesure finale.
- **Un vocabulaire limité.** Seuls les ingrédients présents dans au moins 2 % des recettes d'entraînement comptent. Un ingrédient rare dans la recette collée (le safran, par exemple) est ignoré par le modèle, et l'application le signale.
- **Le coût n'est pas évalué.** Food.com ne donne aucune vérité pour le coût. Il faudrait l'annoter à la main sur une cinquantaine de recettes.
- **Une vérité terrain imparfaite.** Le `TotalTime` de Food.com est saisi par les auteurs, qui oublient souvent les temps de repos. Le mode de cuisson n'est vérifiable que sur 24 recettes de test, donc une seule erreur fait varier l'exactitude de 4 points.
- **Un petit échantillon.** 500 recettes en tout, à cause du quota gratuit de Gemini (environ 500 requêtes par jour, 15 par minute, et de fréquentes erreurs 503 « modèle surchargé »).
- **Une dépendance au LLM.** Changer de modèle ou de version change les fiches, donc les familles. Il faudrait alors réentraîner le clustering. Les recettes du corpus sont toutes en anglais.

## Fichiers

| Fichier | Contenu |
|---|---|
| `config.py` | chemins |
| `llm.py` | schéma Pydantic, prompts, appel au LLM |
| `features.py` | fiche → vecteur |
| `app.py` | application Streamlit |
| `modeles/clustering.joblib` | pipeline vectorisation + K-Means, portraits des familles |
| `resultats/` | tableaux et figures des expériences |
