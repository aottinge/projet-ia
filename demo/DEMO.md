# Recettes de démo pour l'oral

Deux recettes du **jeu de test** (jamais vues à l'entraînement), testées le 12/12/2026.
Si Gemini ne répond pas (erreur 503), l'application affiche la fiche déjà produite par le LLM
(`data/fiches_llm.jsonl`) avec un avertissement jaune : la démo reste possible.

Mode d'emploi : onglet « Classer une recette » → coller le texte → « Analyser ».

## Démo 1 : Raspberry Bars

**Vérité Food.com** : 55 min, mode « four »

**Fiche attendue du LLM** :

```json
{
  "ingredients_principaux": [
    "flour",
    "sugar",
    "pecans",
    "butter",
    "raspberry"
  ],
  "temps_total_minutes": 55,
  "cout_estime": "moyen",
  "mode_cuisson": "four"
}
```

**Famille attendue** : 0 · pecan / cream cheese — four  
Ingrédients ignorés (hors vocabulaire) : pecans, raspberry

**Texte à coller** :

```
Raspberry Bars

Ingredients:
- 2 1/4 flour
- 1 sugar
- 1 pecans
- 1 butter
- 1 margarine
- 1 egg

Instructions:
1. Preheat oven to 350 degrees F In a large mixing bowl, combine flour, sugar, pecans, butter& egg.
2. Beat at low speed, scraping bowl often, until mixture is crumbly (about 2-3 minutes).
3. Reserve 1 1/2 cups crumb mixture; set aside.
4. Press remaining crumb mixture on bottom of greased 8- or 9-inch square baking pan.
5. Spread preserves to within 1/2 inch of edge.
6. Crumble reserved crumb mixture over preserves.
7. Bake 40-50 minutes or until lightly browned.
8. Cool completely; cut into bars or squares.
```

Capture d'écran : `demo/demo1.png` (à faire)

## Démo 2 : Saucy Parmesan Chicken

**Vérité Food.com** : 45 min, mode « four »

**Fiche attendue du LLM** :

```json
{
  "ingredients_principaux": [
    "chicken",
    "parmesan cheese",
    "mayonnaise"
  ],
  "temps_total_minutes": 40,
  "cout_estime": "moyen",
  "mode_cuisson": "four"
}
```

**Famille attendue** : 4 · chicken / onion — four

**Texte à coller** :

```
Saucy Parmesan Chicken

Ingredients:
- 4 boneless skinless chicken breast halves
- 1 mayonnaise
- 1/2 parmesan cheese
- 1 1/2 oregano
- 1/8 pepper
- 1/8 paprika

Instructions:
1. Put chicken in a shallow 3-qt baking dish, that has been sprayed with cooking spray.
2. Bake, uncovered, at 375° for 20 minutes.
3. Mix mayonnaise, cheese, oregano and pepper; spread over chicken.
4. Sprinkle with paprika.
5. Bake 20 minutes more, or until juices run clear.
```

Capture d'écran : `demo/demo2.png` (à faire)
