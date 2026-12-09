# Bilan d'avancement — 9 décembre 2026

## Où on en est

| Bloc | État |
| --- | --- |
| Partie 1, tôles : exploration (étape 1) | fait |
| Partie 1, tôles : référence sans deep learning (étape 2) | fait |
| Partie 1, tôles : classification deep learning (étape 3) | fait |
| Partie 1, tôles : localisation (étape 4) | à faire |
| Partie 1, tôles : analyse des erreurs, robustesse | à faire |
| Partie 2, défauts rares | à faire |
| Partie 3, pompes : découpage et référence classique | fait, résultats provisoires |
| Partie 3, pompes : modèle deep learning, détection précoce | à faire |
| Hypothèses de coût et seuils | à faire (`config.py`, section `COUTS`) |
| Pipeline à commande unique, README racine, rapport | à faire |

Tous les chiffres ci-dessous sont sur la **validation**. Le test n'a été utilisé par aucun script.

## Données

- NEU-DET : 1 800 images 200×200, 6 types de défaut. Découpage commun `tp.decoupage_neu()` (valeurs par
  défaut, graine 0) : 1 080 entraînement, 120 validation, 600 test, soit 180 / 20 / 100 par type.
- 4 189 boîtes annotées, de 1 à 9 par image (2 le plus souvent).
- Taille médiane des boîtes, en part de l'image : 55 % pour `pitted_surface`, 4 % pour `inclusion`,
  7,5 % pour `scratches`. Réduire la résolution peut faire disparaître les petits défauts : à surveiller
  pour la localisation.
- 123 images (6,8 %) contiennent en plus un défaut d'un autre type que celui de leur nom de fichier :
  76 en entraînement, 5 en validation, 42 en test. Ce sont toujours les mêmes associations
  (`scratches` avec `inclusion`, `pitted_surface` avec `patches`, `patches` avec `inclusion`).
  Aucune image n'est dépourvue du type indiqué par son nom.
- SKAB : 34 séries étiquetées (37 401 mesures, 34,9 % en anomalie) et une série sans anomalie.
  Chaque série contient un seul épisode d'anomalie, qui commence vers la 570e seconde.

## Décisions prises

1. **Étiquette de classification** : le type du nom de fichier (type principal de l'image), comme dans
   `tp.decoupage_neu()`. On rapporte aussi une précision « tolérante », où une prédiction compte comme
   juste si le type prédit est présent dans les annotations de l'image.
2. **Métrique principale** : F1 macro, avec le rappel par type. L'accuracy seule n'est pas utilisée pour
   choisir un modèle.
3. **SKAB** : découpage par date de début des séries, sans couper de série. 20 séries en entraînement
   (8 février, 1er mars, `valve1/0` à `valve1/5`), 7 en validation (`valve1/6` à `valve1/12`),
   7 en test (`valve1/13` à `valve1/15`, `valve2/0` à `valve2/3`). Normalisation et seuils calculés sur
   l'entraînement seul. Le test contient des pannes `valve2` absentes de l'entraînement : choix à
   confirmer par le groupe.

## Résultats — partie 1, classification

Validation, 120 images, mêmes images et même métrique pour les trois méthodes.

| Méthode | Précision | F1 macro | Précision tolérante |
| --- | --- | --- | --- |
| LBP + HOG + statistiques, SVM RBF (C=1, γ=0,001) | 0,983 | 0,983 | 0,983 |
| ResNet18 ImageNet gelé + régression logistique (C=1) | 0,992 | 0,992 | 0,992 |
| ResNet18 fine-tuné, 160 px, meilleure époque (4 sur 8) | 1,000 | 1,000 | 1,000 |

Lecture :

- Les trois méthodes ne sont **pas départageables sur la validation** : l'écart est de 0 à 2 images
  sur 120. L'intervalle de confiance à 95 % de la référence classique va d'environ 94 % à 99,5 %.
  Seul le test (600 images) pourra les comparer.
- Le 1,000 du fine-tuning est optimiste : l'époque a été choisie sur cette même validation, et le F1
  varie fortement d'une époque à l'autre (0,762 à l'époque 2, 0,930 à l'époque 7).
- Les deux erreurs de la référence classique sont des `patches` (un classé `crazing`, un `scratches`).
- Durées sur CPU : descripteurs classiques 41 s, ResNet18 gelé 20 s, fine-tuning 55 à 80 s par époque.

Conclusion provisoire : la classification seule est presque résolue, y compris sans deep learning.
La localisation et les défauts rares seront plus discriminants.

## Résultats — partie 3, pompes (provisoires)

Validation, 7 séries. Seuil provisoire : quantile 99 % des scores normaux d'entraînement
(à remplacer par un seuil tiré des coûts). Chiffres obtenus sur les CSV SKAB d'origine,
à confirmer en lançant `projet/pompes/skab_reference.py`.

| Détecteur | Précision moyenne | Épisodes détectés | Délai médian | Séries avec fausse alerte |
| --- | --- | --- | --- | --- |
| Écart maximal par capteur | 0,434 | 7/7 | 0 s | 6/7 |
| PCA, erreur de reconstruction | 0,421 | 2/7 | 23,5 s | 2/7 |
| Isolation Forest | 0,857 | 7/7 | 62 s | 3/7 |

Points de vigilance :

- Le fonctionnement normal du 9 mars est décalé de 1,1 à 1,9 écart-type (température, accéléromètres,
  courant, débit) par rapport aux autres journées. C'est ce qui fait sonner le détecteur par capteur.
- Sans la série « sans anomalie » en entraînement, Isolation Forest ne détecte plus aucun épisode.
  Cause non identifiée.
- Recentrer chaque série sur ses premières secondes dégrade tous les détecteurs : option écartée.

## Pour reprendre le travail

- Les poids (`projet/modeles/`) ne sont pas versionnés. Pour repartir des mêmes modèles, relancer
  `reference_classique.py` (~1 min) puis `deep_classification.py` (~10 min).
- Ne pas changer `GRAINE` ni les paramètres de découpage dans `config.py` : le test doit rester le même.
- Les fonctions `lire_xml`, `lister_fichiers` (`toles/exploration.py`), `preparer`, `bilan`
  (`toles/reference_classique.py`) sont réutilisables pour la localisation et les défauts rares.

## Reste à faire, par ordre de priorité

1. **Localisation** (partie 1, étape 4) : détecteur sur le découpage commun
   (`tp.voc_vers_yolo(..., parties=tp.decoupage_neu())`), mAP par type.
2. **Défauts rares** (partie 2) : choisir le type, réduire son entraînement à ~15 images
   (plusieurs tirages), mesurer la perte et ce que récupèrent 2 ou 3 solutions.
3. **Hypothèses de coût** : remplir `COUTS` dans `config.py` avec une justification pour chacune.
4. **Pompes** : autoencodeur sur fenêtres glissantes, délai de détection, seuil tiré des coûts.
5. **Pipeline** `projet/main.py` à commande unique, moins de 15 min depuis les poids sauvegardés.
6. **Rapport** (10 pages) et README racine.
