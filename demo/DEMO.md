# Recettes de démo pour l'oral

Trois recettes rédigées par nous, testées le 13/12/2026 avec `gemini-3.5-flash-lite` (deux essais chacune,
même famille les deux fois).

Mode d'emploi : onglet « Classer une recette » → coller le texte → « Analyser ».

**Attention** : ces recettes ne viennent pas du corpus. Si Gemini ne répond pas (erreur 503), l'application
ne peut pas afficher de fiche de secours : il faut montrer les captures d'écran.

## A. Vinaigrette simple

**Famille attendue** : 1 · Sans cuisson : sauces, salades, boissons

**Fiche obtenue** :

```json
{
  "ingredients_principaux": [
    "vinegar",
    "mustard",
    "garlic"
  ],
  "temps_total_minutes": 5,
  "cout_estime": "faible",
  "mode_cuisson": "sans cuisson"
}
```

Ingrédients hors vocabulaire, donc ignorés par le K-Means : vinegar

**Texte à coller** :

```
Vinaigrette simple. Ingrédients : 3 c. à soupe d'huile d'olive, 1 c. à soupe de vinaigre de vin rouge, 1 c. à café de moutarde, 1 gousse d'ail, sel, poivre. Étapes : Hacher l'ail. Fouetter tous les ingrédients ensemble dans un bol. Servir sur une salade verte.
```

Capture d'écran : `demo/demo_a.png` (à faire)

## B. Poulet sauté à l'ail

**Famille attendue** : 5 · Recettes à la plaque, au beurre

**Fiche obtenue** :

```json
{
  "ingredients_principaux": [
    "chicken",
    "garlic",
    "onion",
    "soy sauce"
  ],
  "temps_total_minutes": 15,
  "cout_estime": "faible",
  "mode_cuisson": "plaque de cuisson"
}
```

Ingrédients hors vocabulaire, donc ignorés par le K-Means : soy sauce

**Texte à coller** :

```
Poulet sauté à l'ail. Ingrédients : 2 blancs de poulet, 4 gousses d'ail, 1 oignon, 3 c. à soupe de sauce soja, 1 c. à soupe d'huile. Étapes : Émincer le poulet et l'oignon, hacher l'ail. Faire chauffer l'huile dans une poêle. Faire sauter le poulet 8 minutes, ajouter l'oignon et l'ail, cuire 5 minutes. Ajouter la sauce soja et servir.
```

Capture d'écran : `demo/demo_b.png` (à faire)

## C. Poulet mariné à l'ail

**Famille attendue** : 7 · Plats de poulet à la plaque

**Fiche obtenue** :

```json
{
  "ingredients_principaux": [
    "chicken",
    "garlic",
    "onion",
    "soy sauce"
  ],
  "temps_total_minutes": 135,
  "cout_estime": "moyen",
  "mode_cuisson": "plaque de cuisson"
}
```

Ingrédients hors vocabulaire, donc ignorés par le K-Means : soy sauce

**Texte à coller** :

```
Poulet mariné à l'ail. Ingrédients : 4 blancs de poulet, 4 gousses d'ail, 1 oignon, 3 c. à soupe de sauce soja, 1 c. à soupe d'huile. Étapes : Mélanger la sauce soja, l'ail haché et l'oignon émincé. Ajouter le poulet et laisser mariner 2 heures au réfrigérateur. Faire chauffer l'huile dans une poêle et cuire le poulet 15 minutes en le retournant une fois.
```

Capture d'écran : `demo/demo_c.png` (à faire)

## Ce que montre la démo

- **A** tombe dans la famille « sans cuisson », comme attendu. Le LLM ne donne pas toujours la même liste
  d'ingrédients (« vinegar » ou « red wine vinegar »), mais la famille ne change pas.
- **B et C** ont les mêmes ingrédients principaux, le même mode de cuisson (plaque), mais pas la même famille :
  le LLM estime C plus longue (135 min contre 15, à cause de la marinade) et plus chère (« moyen » contre
  « faible », C contient 4 blancs de poulet au lieu de 2).
- Le coût est le champ qui pèse le plus dans les distances (voir l'expérience de sensibilité du README) :
  avec 2 blancs de poulet, la recette C est estimée « faible » et tombe en famille 2 (« Pâtisseries simples au four »).
