# Bilan d'avancement — 19 décembre 2026

## Où on en est

| Bloc | État |
| --- | --- |
| Partie 1, tôles : exploration (étape 1) | fait |
| Partie 1, tôles : référence sans deep learning (étape 2) | fait |
| Partie 1, tôles : classification deep learning (étape 3) | fait |
| Partie 1, tôles : localisation (étape 4) | fait : référence sans DL et YOLO ; validation et test |
| Partie 1, tôles : analyse des erreurs, robustesse | localisation : fait (par type, par taille, conditions dégradées) |
| Partie 2, défauts rares | classification et localisation faites ; validation et test |
| Partie 3, pompes : découpage et référence classique | fait ; validation et test |
| Partie 3, pompes : modèle deep learning, détection précoce | fait : autoencodeur, seuils tirés des coûts, analyse série par série ; validation et test |
| Hypothèses de coût et seuils | fixées le 18/12 (`config.py`) ; seuils des tôles et de la partie 2 recalculés (0,30 → 0,10) |
| Pipeline à commande unique, README racine, rapport | `main.py` : les trois parties branchées, environ 1 à 3 min sur CPU (validation), 6 min pour le test ; README racine et rapport à faire |

Évaluation finale sur le test faite le 19/12, une seule fois (`main.py --partie test --confirmer-test`), tous
les réglages gelés ; ses résultats sont dans la section suivante et dans `projet/resultats/*_test.csv`. Plus rien
ne doit changer dans le code, les réglages ou les coûts. Les sections suivantes donnent les chiffres de
**validation**, sur lesquels tous les choix ont été faits.

## Résultats sur le test (19/12, une seule fois)

Mêmes scripts, mêmes réglages et mêmes règles de mesure que sur la validation.

### Partie 1, classification (600 images, 100 par type ; `classification_test.csv`)

| Méthode | Validation (F1 macro) | Test (F1 macro) |
| --- | --- | --- |
| Référence sans DL : LBP + HOG + SVM | 0,983 | **0,930** |
| ResNet18 gelé + régression logistique | 0,992 | **0,997** |
| ResNet18 fine-tuné (époque 3) | 1,000 | **0,997** |

Le test départage enfin les méthodes : la référence perd 5 points (rappel `patches` 0,81, `inclusion` 0,95,
`pitted_surface` et `scratches` 0,91), les deux ResNet18 restent à 2 erreurs sur 600. Le fine-tuning n'apporte rien
de plus que ResNet18 gelé, qui est plus simple et plus rapide.

### Partie 1, localisation (600 images, 1 438 défauts annotés ; `localisation_comparaison_test.csv`)

| Méthode (sans classe, IoU 0,3) | Précision | Rappel | F1 | Tôles où un défaut est trouvé |
| --- | --- | --- | --- | --- |
| Référence sans DL (écart au fond) | 0,533 | 0,328 | 0,406 | 68 % |
| YOLOv8n 640 px, seuil 0,10 | 0,433 | 0,928 | 0,591 | 99 % |

- Validation → test pour YOLO : rappel 0,94 → 0,93, précision 0,41 → 0,43, mAP@0.5 0,808 → 0,764
  (mAP@0.5:0.95 0,482 → 0,433). Avec le type exigé (IoU 0,5) : rappel 0,844 contre 0,163 pour la référence.
- 104 défauts ratés et 1 746 fausses alertes sur 600 tôles, soit environ 3 fausses alertes par tôle, comme en
  validation : c'est la conséquence voulue du rapport de coûts 20 pour 1.
- Rappel de YOLO par type : `crazing` 0,89, `inclusion` 0,92, `patches` 0,96, `pitted_surface` 0,88,
  `rolled-in_scale` 0,92, `scratches` 0,97. AP@0.5 par type : `crazing` 0,43 (le plus faible, 0,59 en validation),
  `rolled-in_scale` 0,62, `inclusion` 0,83, `pitted_surface` 0,83, `patches` 0,94, `scratches` 0,94.
- Rappel par taille : petits défauts (< 2 %, 99 boîtes) 87 % pour YOLO contre 0 % pour la référence ; moyens 90 %
  contre 22 % ; grands 95 % contre 44 %.

### Partie 2, défauts rares (`rares_classification_test.csv`, `rares_localisation_test.csv`)

Classification, 100 images `crazing`, 5 tirages :

| Classifieur, situation | Rappel `crazing` (val) | Rappel `crazing` (test) | F1 macro (test) |
| --- | --- | --- | --- |
| SVM, complet | 1,00 | 1,000 | 0,930 |
| SVM, réduit | 0,00 | 0,000 ± 0,000 | 0,722 |
| SVM, réduit + pondération | 0,37 | 0,482 ± 0,073 | 0,848 |
| SVM, réduit + augmentation | 0,79 | 0,856 ± 0,048 | 0,911 |
| SVM, réduit + augmentation + pondération | 0,82 | 0,896 ± 0,045 | 0,917 |
| ResNet18 gelé, réduit | 0,95 | 0,988 ± 0,011 | 0,995 |

Localisation, 3 tirages :

| Situation | AP@0.5 `crazing` (val) | AP@0.5 `crazing` (test) | Rappel `crazing`, bon type, IoU 0,5 (test) |
| --- | --- | --- | --- |
| complet | 0,591 | 0,434 | 0,695 |
| réduit (15 images) | 0,318 | 0,261 ± 0,034 | 0,590 ± 0,017 |
| réduit + suréchantillonnage | 0,301 | 0,206 ± 0,020 | 0,322 ± 0,032 |

Les conclusions de la validation se confirment : le SVM s'effondre sans augmentation, l'augmentation récupère
l'essentiel (rappel 0,90), ResNet18 gelé ne perd presque rien, YOLO perd environ 40 % de son AP sur `crazing` et
le suréchantillonnage fait pire.

### Partie 3, pompes (7 séries : `valve1/13` à `15`, `valve2/0` à `3` ; `pompes_comparaison_test.csv`)

| Détecteur | Coût (val) | AP (test) | Pannes détectées (test) | Délai médian (test) | Fausses alertes (test) | Coût (test) |
| --- | --- | --- | --- | --- | --- | --- |
| Autoencodeur | 3 078 € | 0,815 | 7/7 | 71 s | 4 | **3 122 €** |
| Isolation Forest (retenu sur la validation) | 1 007 € | 0,802 | 7/7 | 42 s | 7 | 4 192 € |
| Écart maximal par capteur | 5 715 € | 0,387 | 7/7 | 0 s | 14 | 7 194 € |
| PCA | 6 854 € | 0,359 | 7/7 | 0 s | 14 | 7 029 € |

- Toutes les pannes sont détectées, y compris les 4 pannes `valve2`, jamais vues à l'entraînement ni en validation.
- Le classement s'inverse : sur le test, l'autoencodeur coûte moins cher que l'Isolation Forest (4 fausses alertes
  contre 7, AP 0,815 contre 0,802). Le choix fait sur la validation (Isolation Forest) n'est pas modifié après coup ;
  l'écart, sur 7 séries, est à discuter dans le rapport.
- Délais les plus longs sur `valve2/0` (227 s pour l'autoencodeur, 273 s pour l'Isolation Forest) et `valve2/2`
  (244 s pour l'autoencodeur) : la panne nouvelle est vue, mais plus tard.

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
4. **Type rare (partie 2)** : `crazing`. C'est une fissuration, donc un défaut grave à laisser passer ; c'est
   déjà le point faible de YOLO (rappel 0,49 en validation) ; et il n'apparaît jamais comme défaut secondaire
   dans les images des autres types, donc le réduire à 15 images en entraînement le réduit vraiment.
   `inclusion` ou `patches` auraient gardé des dizaines de boîtes cachées dans d'autres images.

## Résultats — partie 1, classification

Validation, 120 images, mêmes images et même métrique pour les trois méthodes.

| Méthode | Précision | F1 macro | Précision tolérante |
| --- | --- | --- | --- |
| LBP + HOG + statistiques, SVM RBF (C=1, γ=0,001) | 0,983 | 0,983 | 0,983 |
| ResNet18 ImageNet gelé + régression logistique (C=1) | 0,992 | 0,992 | 0,992 |
| ResNet18 fine-tuné, 160 px, meilleure époque (3 sur 8) | 1,000 | 1,000 | 1,000 |

Lecture :

- Les trois méthodes ne sont **pas départageables sur la validation** : l'écart est de 0 à 2 images
  sur 120. L'intervalle de confiance à 95 % de la référence classique va d'environ 94 % à 99,5 %.
  Seul le test (600 images) pourra les comparer.
- Le 1,000 du fine-tuning est optimiste : l'époque a été choisie sur cette même validation, et le F1
  varie fortement d'une époque à l'autre (0,913 à l'époque 2, 0,820 à l'époque 7). Ré-entraîné le 18/12 sur une autre
  machine avec les mêmes réglages, la meilleure époque est passée de 4 à 3 : le fine-tuning n'est pas reproductible à
  l'identique d'un processeur à l'autre, la référence et ResNet18 gelé le sont (mêmes chiffres).
- Les deux erreurs de la référence classique sont des `patches` (un classé `crazing`, un `scratches`).
- Durées sur CPU : descripteurs classiques 41 s, ResNet18 gelé 14 à 20 s, fine-tuning 38 à 80 s par époque selon la
  machine. Les trois modèles retenus sont versionnés dans `projet/sauvegardes/` ; `deep_classification.py evaluer`
  les compare depuis ces sauvegardes en 10 s (`resultats/classification_val.csv`).

Conclusion provisoire : la classification seule est presque résolue, y compris sans deep learning.
La localisation et les défauts rares seront plus discriminants.

## Résultats — partie 1, localisation

Validation, 120 images, 263 défauts annotés. Même mesure pour les deux méthodes (`localisation_commun.py`) :
une boîte est correcte si son IoU avec un défaut annoté encore libre atteint 0,3 (contours flous, choix fixé
avant les mesures, comme à l'étape 11 du TD 2) ; 0,5 est aussi rapporté. Tableaux dans `projet/resultats/`.

| Méthode | Précision | Rappel | F1 | Tôles où un défaut est trouvé |
| --- | --- | --- | --- | --- |
| Référence sans DL : écart au fond local (flou 25, seuil 2 écarts-types, fermeture 9, aire 800 px) | 0,571 | 0,380 | 0,457 | 68 % |
| YOLOv8n 640 px, seuil de confiance 0,10 (tiré des coûts) | 0,414 | 0,943 | 0,575 | 100 % |

À IoU 0,5 : rappel 0,194 pour la référence, 0,886 pour YOLO. Avec le type exigé (IoU 0,5) : rappel 0,190 (type
donné par le SVM de la classification) contre 0,882. mAP@0.5 de YOLO : 0,808 (mAP@0.5:0.95 : 0,482), indépendant du
seuil.

Effet du seuil (`resultats/localisation_yolo_seuils_val.csv`) : au meilleur F1 (0,30), YOLO a 61 fausses alertes et
62 défauts ratés (précision 0,77, rappel 0,76, coût 65 050 €) ; au seuil tiré des coûts (0,10), 351 fausses alertes
et 15 défauts ratés (précision 0,41, rappel 0,94, coût 32 550 €). Avec un défaut manqué à 1 000 € et une fausse
alerte à 50 €, il vaut mieux faire revérifier environ 3 zones par tôle que laisser passer un défaut.

Rappel par type (IoU 0,3) et AP@0.5 de YOLO par type :

| | crazing | inclusion | patches | pitted_surface | rolled-in_scale | scratches |
| --- | --- | --- | --- | --- | --- | --- |
| Rappel, référence | 0,33 | 0,31 | 0,30 | 0,60 | 0,57 | 0,31 |
| Rappel, YOLO (seuil 0,10) | 0,93 | 0,94 | 0,98 | 0,92 | 0,91 | 0,97 |
| AP@0.5, YOLO | 0,59 | 0,89 | 0,94 | 0,83 | 0,68 | 0,93 |

Rappel par taille de défaut (part de l'image) : petits (< 2 %, 22 boîtes) 0 % pour la référence, 86 % pour YOLO ;
moyens (2 à 10 %, 98 boîtes) 29 % contre 92 % ; grands (> 10 %, 143 boîtes) 50 % contre 97 %.

Choix faits sur la validation :

- Référence : 256 réglages essayés (une première grille plus petite avait son optimum au bord, elle a été
  élargie). Les cinq meilleurs sont à moins de 0,03 de F1 : plateau, le réglage exact compte peu.
- YOLO : trois variantes ré-entraînées (100 époques au plus, arrêt si pas de progrès pendant 25, graine 0) ;
  mAP@0.5 val : yolov8n 320 px 0,787, **yolov8n 640 px 0,808**, yolov8s 640 px 0,758. Le plus gros modèle fait
  moins bien : avec 1 080 images d'entraînement, il sur-apprend. Écart n 320 / n 640 faible sur 120 images.
- Seuil de confiance 0,10 : celui qui minimise, sur la validation, 1 000 € × défauts ratés + 50 € × fausses
  alertes (`config.COUTS`, comptés par défaut et non par tôle). Avant que les coûts soient fixés, le seuil était
  celui du meilleur F1 (0,30).
- La meilleure époque, la variante et le seuil sont tous choisis sur la même validation (120 images) : les
  chiffres ci-dessus sont un peu optimistes, seul le test dira la vraie valeur.

Lecture :

- YOLO trouve 94 % des défauts contre 38 % pour la référence, au moins un défaut sur chaque tôle, et sait nommer
  le défaut. Le prix est la précision : 0,41, soit environ 3 fausses alertes par tôle de validation.
- Points faibles de YOLO, visibles dans l'AP (qui ne dépend pas du seuil) : `crazing` (0,59) et
  `rolled-in_scale` (0,68), des textures diffuses dont les contours sont ambigus, y compris dans les annotations
  (voir `resultats/localisation_exemples_val.png`). Au seuil 0,30, leur rappel n'était que de 0,49 et 0,55.
- La référence ne trouve aucun petit défaut : l'aire minimale qui limite ses fausses alertes les élimine.

Robustesse (validation dégradée, réglages et seuil gelés, `resultats/localisation_robustesse_val.csv`) :

| Condition | Rappel, référence | Rappel, YOLO |
| --- | --- | --- |
| aucune | 0,38 | 0,94 |
| flou sigma 1 / 2 | 0,20 / 0,16 | 0,64 / 0,53 |
| bruit écart-type 8 / 20 | 0,35 / 0,27 | 0,65 / **0,36** |
| sous-exposition x 0,6 / surexposition x 1,4 | 0,38 / 0,36 | 0,93 / 0,94 |

YOLO supporte bien les variations d'éclairage mais pas le flou ni surtout le bruit : avec un bruit fort, il perd
plus de la moitié de son rappel (0,94 → 0,36) et ne fait guère mieux que la référence (0,27). Conditions de déploiement à écrire dans la recommandation (mise au point et bruit de
la caméra contrôlés) ; piste : ajouter du bruit et du flou aux augmentations d'entraînement.

Limite importante pour l'usine : toutes les images NEU-DET contiennent un défaut. On ne peut donc pas mesurer les
fausses alertes sur des tôles saines, qui sont l'essentiel de la production.

Durées : entraînement de YOLOv8n 640 px 7,5 min sur GPU (RTX PRO 2000, environnement CUDA à part) ; évaluation
depuis les poids sauvegardés 15 s sur CPU, dans l'environnement du dépôt. Chiffres mis à jour le 18/12 avec les
coûts du groupe (seuil 0,30 → 0,10).

## Partie 2, défauts rares : méthode

Le type `crazing` garde 15 images d'entraînement sur 180 ; la validation (20 images `crazing`) et le test
(100) ne changent pas. Le tirage des 15 images est refait avec plusieurs graines (5 en classification, 3 en
localisation, les mêmes graines 0, 1, 2 dans les deux), et on donne moyenne et écart-type.

| Bloc | Situations comparées | Mesures |
| --- | --- | --- |
| Classification (`rares_classification.py`) | complet, réduit, réduit + pondération, réduit + augmentation (7 rotations et symétries par image), réduit + les deux ; pour le SVM et ResNet18 gelé, avec les réglages de la partie 1 | rappel et précision de `crazing`, F1 macro, rappel moyen des autres types |
| Localisation (`rares_localisation.py`) | complet (modèle de la partie 1), réduit, réduit + suréchantillonnage (×8) ; même variante YOLO et mêmes règles de mesure que la partie 1 | rappel de `crazing` (IoU 0,3, et IoU 0,5 avec le bon type), AP@0.5 de `crazing`, F1 global |

La part de la perte récupérée par une solution vaut (solution − réduit) / (complet − réduit) : 0 si elle ne
rattrape rien, 1 si elle revient au niveau complet.

Le fine-tuning complet de ResNet18 n'est pas refait pour la partie 2 : 10 min par entraînement sur CPU, multiplié
par 5 tirages et 5 situations, c'est hors budget.

### Résultats de classification (validation, 20 images `crazing`)

Moyenne ± écart-type sur 5 tirages (`resultats/rares_classification_val.csv`).

| Classifieur | Situation | Rappel `crazing` | Précision `crazing` | F1 macro | Part de la perte récupérée |
| --- | --- | --- | --- | --- | --- |
| SVM | complet | 1,000 | 0,952 | 0,983 | |
| SVM | réduit | 0,000 ± 0,000 | 0,000 ± 0,000 | 0,770 ± 0,000 | |
| SVM | réduit + pondération | 0,370 ± 0,097 | 1,000 ± 0,000 | 0,875 ± 0,022 | 0,37 |
| SVM | réduit + augmentation | 0,790 ± 0,055 | 0,953 ± 0,027 | 0,950 ± 0,009 | 0,79 |
| SVM | réduit + augmentation + pondération | 0,820 ± 0,045 | 0,942 ± 0,003 | 0,953 ± 0,008 | 0,82 |
| ResNet18 gelé | complet | 1,000 | 0,952 | 0,992 | |
| ResNet18 gelé | réduit | 0,950 ± 0,000 | 1,000 ± 0,000 | 0,992 ± 0,000 | |
| ResNet18 gelé | réduit + pondération | 0,960 ± 0,022 | 0,980 ± 0,027 | 0,990 ± 0,004 | 0,20 |
| ResNet18 gelé | réduit + augmentation | 0,960 ± 0,022 | 1,000 ± 0,000 | 0,993 ± 0,004 | 0,20 |
| ResNet18 gelé | réduit + augmentation + pondération | 0,960 ± 0,022 | 1,000 ± 0,000 | 0,993 ± 0,004 | 0,20 |

- Le SVM s'effondre avec 15 images : il ne reconnaît plus aucun `crazing` (rappel 0 sur tous les tirages).
  L'augmentation récupère l'essentiel (rappel 0,79), la pondération seule beaucoup moins (0,37) ; les deux ensemble
  donnent le meilleur résultat (0,82, soit 82 % de la perte récupérée).
- ResNet18 gelé perd très peu (rappel 0,95, une image ratée sur 20) : les caractéristiques apprises sur ImageNet
  suffisent à séparer `crazing` avec peu d'exemples. La part récupérée (0,20) porte sur une perte d'une seule image,
  elle n'est pas significative avec 20 images de validation.
- Les autres types ne se dégradent pas (rappel moyen 0,98 à 1,00 dans toutes les situations).

### Résultats de localisation

Validation, 43 défauts `crazing` annotés, moyenne ± écart-type sur 3 tirages des 15 images
(`resultats/rares_localisation_val.csv`, détail par tirage dans `rares_localisation_tirages_val.csv`). Même
variante (yolov8n 640 px), mêmes règles de mesure et même choix du seuil par les coûts, sur la validation, qu'en
partie 1 (seuil choisi pour chaque modèle : 0,10 pour le complet, 0,10 à 0,15 en réduit, 0,05 avec
suréchantillonnage).

| Situation | AP@0.5 `crazing` | Rappel `crazing`, bon type exigé (IoU 0,5) | Rappel `crazing`, position seule (IoU 0,3) | F1 global |
| --- | --- | --- | --- | --- |
| complet (modèle de la partie 1) | 0,591 | 0,860 | 0,930 | 0,575 |
| réduit (15 images) | 0,318 ± 0,043 | 0,659 ± 0,119 | 0,907 ± 0,023 | 0,588 ± 0,059 |
| réduit + suréchantillonnage (×8) | 0,301 ± 0,084 | 0,380 ± 0,075 | 0,674 ± 0,023 | 0,532 ± 0,043 |

Lecture :

- Avec 15 images, YOLO perd environ la moitié de son AP sur `crazing` (0,59 → 0,32). Avec le seuil bas tiré des
  coûts, il trouve encore la position de presque tous les défauts (0,93 → 0,91), mais il les nomme beaucoup moins
  bien : rappel avec le bon type 0,86 → 0,66.
- Le suréchantillonnage ne récupère rien et fait même pire (AP 0,30, rappel avec le bon type 0,38) : recopier les
  mêmes 15 images n'apporte pas d'information nouvelle au détecteur, contrairement à l'augmentation pour le SVM en
  classification. Ses trois modèles choisissent le plus petit seuil de la grille (0,05) : leurs scores sur
  `crazing` sont trop bas pour que le seuil compense.
- L'AP, qui ne dépend pas du seuil, est la mesure la plus fiable pour comparer les situations.
- Seuils et meilleures époques sont choisis sur la même validation : chiffres un peu optimistes.

Entraînements faits sur GPU Tesla T4 (notebook Kaggle, PyTorch 2.11 CUDA, environ 12,5 min par tirage) ;
évaluation depuis les poids versionnés dans `projet/sauvegardes/rares/`, 36 s sur CPU.

## Résultats — partie 3, pompes (provisoires)

Validation, 7 séries. Seuil provisoire : quantile 99 % des scores normaux d'entraînement
(à remplacer par un seuil tiré des coûts). Chiffres confirmés le 16/12 en relançant
`projet/pompes/skab_reference.py` (identiques).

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

### Autoencodeur (`projet/pompes/skab_autoencodeur.py`, 18/12)

Mêmes séries, mêmes mesures normales d'entraînement et même lissage que la référence. Score causal : erreur de
reconstruction de la fenêtre qui se termine à l'instant t.

Choix de la variante (validation, AP moyenne sur 3 graines ; `resultats/pompes_autoencodeur_variantes_val.csv`) :

| Variante | AP val (moyenne ± écart-type) |
| --- | --- |
| convolutif (TD 3), fenêtre 64 s, sans corrections | 0,354 ± 0,030 |
| convolutif (TD 3), fenêtre 64 s | 0,763 ± 0,048 |
| **dense, fenêtre 16 s, code de 4 nombres (retenu)** | **0,777 ± 0,029** |

Sans corrections, l'autoencodeur ne fait pas mieux que le hasard (0,35, soit la part d'anomalies) : il reconstruit
les anomalies aussi bien que le normal. Deux corrections le rendent utile :

- **recentrage** de chaque série sur ses 60 premières secondes (calibration au démarrage). Une anomalie ne décale
  les capteurs que de 0,1 à 0,2 écart-type global, alors que l'écart entre journées va jusqu'à 2 : sans
  recentrage, le changement de journée masque la panne. Hypothèse de déploiement : la première minute après le
  démarrage est normale (l'anomalie la plus précoce d'entraînement commence à 104 s) ;
- **pondération** de l'erreur de chaque capteur par l'inverse de son erreur normale d'entraînement : sinon la
  pression et le courant, bruités, dominent le score.

Hypothèses de coût (`config.py`) : panne manquée 10 000 € (arrêt de ligne ~4 h à 2 000 €/h et réparation),
fausse alerte 500 € (contrôle sans arrêt de ligne : pompe de secours ou vérification en marche, ~1 h de
technicien), retard 5 000 € par heure.
Une panne manquée vaut 20 fausses alertes.

Comparaison sur la validation (`resultats/pompes_comparaison_val.csv`), mêmes règles pour les quatre détecteurs :
épisode détecté si une alerte sonne pendant l'anomalie ; fausse alerte = intervention inutile avant l'anomalie
(une alerte qui dure ne relance pas d'intervention avant 5 min). Seuil de chaque détecteur : celui qui minimise le
coût total sur la validation.

| Détecteur | AP | Épisodes détectés | Délai médian | Séries avec fausse alerte | Coût total |
| --- | --- | --- | --- | --- | --- |
| Autoencodeur (dense, 16 s) | 0,747 | 7/7 | 67 s | 4/7 | 3 078 € |
| Écart maximal par capteur | 0,434 | 7/7 | 0 s | 6/7 | 5 715 € |
| PCA, erreur de reconstruction | 0,421 | 7/7 | 12 s | 7/7 | 6 854 € |
| **Isolation Forest** | **0,857** | **7/7** | 62 s | **1/7** | **1 007 €** |

Sensibilité (`resultats/pompes_sensibilite_couts_val.csv`) : avec une fausse alerte à 100 € ou à 2 500 €,
l'Isolation Forest reste le moins coûteux (607 € contre 1 246 €, 3 007 € contre 11 078 €).

Lecture :

- **L'autoencodeur ne bat pas l'Isolation Forest** : à détection égale (7/7), il déclenche 4 fausses alertes
  contre 1, et son délai maximal est plus long (321 s contre 100 s). Il fait mieux que les deux autres détecteurs.
- Avec un seuil tiré des coûts, tous les détecteurs détectent les 7 pannes : manquer une panne coûte trop cher.
  Ce qui les départage, ce sont les fausses alertes.
- Seuils, variante et époque sont choisis sur les mêmes 7 séries de validation : les chiffres sont optimistes.
- La validation ne contient que des pannes `valve1` du 9 mars ; le test contient des pannes `valve2`. Seul le
  test dira si les détecteurs se généralisent à un autre type de panne.

## Pour reprendre le travail

- NEU-DET : utiliser l'archive Kaggle `rdsunday/neu-urface-defect-database` (dossiers `IMAGES/` et
  `ANNOTATIONS/`). Une archive rangée autrement donne un autre découpage, donc un autre test (voir le README).
- Localisation : les poids et réglages retenus sont versionnés dans `projet/sauvegardes/` ; `localisation_yolo.py
  evaluer` repart de là sans rien ré-entraîner.
- Partie 2 : `localisation_yolo.entrainer_variante(variante, parties=..., dossier_jeu=..., dossier_sortie=...)`
  ré-entraîne YOLO sur un découpage modifié (type réduit à 15 images en entraînement), et les fonctions de
  `localisation_commun.py` donnent les mêmes mesures (dont le rappel par type) pour comparer.
- Classification : les trois modèles retenus sont versionnés dans `projet/sauvegardes/` (`toles_reference.joblib`,
  `toles_resnet18_gele.joblib`, `toles_resnet18_finetune.pt`). Pour les refaire : `reference_classique.py entrainer`
  (~1 min) puis `deep_classification.py entrainer` (~5 à 10 min sur CPU).
- Ne pas changer `GRAINE` ni les paramètres de découpage dans `config.py` : le test doit rester le même.
- Les fonctions `lire_xml`, `lister_fichiers` (`toles/exploration.py`), `preparer`, `bilan`
  (`toles/reference_classique.py`) sont réutilisables pour la localisation et les défauts rares.

## Reste à faire, par ordre de priorité

1. ~~Localisation~~ : fait (reste le seuil tiré des coûts, automatique une fois `COUTS` rempli).
2. ~~Défauts rares~~ (partie 2) : classification et localisation faites sur la validation ; reste le test.
3. ~~Hypothèses de coût~~ : fixées le 18/12 (tôles 1 000 / 50 € par défaut, pompes 10 000 / 500 / 5 000 €/h).
   Seuils et chiffres des parties 1 et 2 recalculés avec ces coûts (`main.py` sur la validation, 18/12).
4. ~~Pompes~~ : fait sur la validation, coûts des pompes fixés ; reste l'évaluation sur le test, à la fin.
5. ~~Pipeline~~ `projet/main.py` : les trois parties branchées, classification de la partie 1 comprise (modes
   `entrainer` / `evaluer`, modèles versionnés) ; 176 s sur CPU (i5-1335U, validation). Reste l'évaluation sur le test,
   une seule fois, tous ensemble.
6. **Rapport** (10 pages, `projet/rapport.pdf`) et README racine. L'évaluation sur le test est faite (19/12).
