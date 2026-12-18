# Projet Usine 4.0 — code

Le sujet est dans [`SUJET.md`](SUJET.md), l'état d'avancement dans [`BILAN.md`](BILAN.md).

## Prérequis

- `uv sync` à la racine du dépôt.
- NEU-DET décompressé dans `donnees/NEU/` (dossiers `IMAGES/` et `ANNOTATIONS/`, version Kaggle avec les `.xml`).
- SKAB est téléchargé automatiquement au premier lancement (`tp.charger_skab()`).

## Organisation

```
projet/
  main.py                       pipeline : relance les évaluations de chaque partie depuis les sauvegardes
  config.py                     graine, chemins, découpage, hypothèses de coût
  verifier_donnees.py           contrôle des données et du découpage
  toles/
    exploration.py              images, annotations, boîtes (étape 1)
    verifier_etiquettes.py      images contenant plusieurs types de défaut (étape 1)
    reference_classique.py      référence sans deep learning : LBP + HOG + SVM (étape 2)
    deep_classification.py      ResNet18 gelé et fine-tuné (étape 3)
    localisation_commun.py      mesure commune de la localisation (IoU, rappel par type et par taille, seuil)
    localisation_reference.py   localisation sans deep learning : écart au fond local (étape 4)
    localisation_yolo.py        localisation avec YOLO : entraînement, choix du seuil, comparaison (étape 4)
  rares/
    rares_commun.py             réduction du type rare à 15 images, tirages, part de la perte récupérée
    rares_classification.py     partie 2, classification : SVM et ResNet18 gelé, pondération et augmentation
    rares_localisation.py       partie 2, localisation : YOLO réduit et suréchantillonné
  pompes/
    skab_reference.py           découpage temporel et détecteurs classiques
    skab_autoencodeur.py        autoencodeur, seuils (coûts), comparaison série par série avec la référence
  sauvegardes/                  poids et réglages retenus, versionnés (le pipeline repart d'ici)
  resultats/                    tableaux et figures produits par les scripts, versionnés
  modeles/ cache/ sorties/      générés, non versionnés
```

## Lancement (depuis la racine du dépôt)

Les scripts sont à lancer dans cet ordre. Durées mesurées sur un portable, CPU.

| Commande | Durée | Produit |
| --- | --- | --- |
| `uv run python projet/verifier_donnees.py` | < 1 min | effectifs par partie |
| `uv run python projet/toles/exploration.py` | < 1 min | `sorties/annotations_neu.csv`, `sorties/exemples_neu.png` |
| `uv run python projet/toles/verifier_etiquettes.py` | < 10 s | bilan des images mixtes |
| `uv run python projet/toles/reference_classique.py entrainer` | ~1 min | `sauvegardes/toles_reference.joblib` |
| `uv run python projet/toles/deep_classification.py entrainer` | ~10 min | `sauvegardes/toles_resnet18_gele.joblib`, `sauvegardes/toles_resnet18_finetune.pt` |
| `uv run python projet/toles/deep_classification.py evaluer` | ~10 s (CPU) | `resultats/classification_val.csv` (les 3 méthodes) |
| `uv run python projet/pompes/skab_reference.py` | ~1 min | tableau de validation SKAB |
| `uv run python projet/pompes/skab_autoencodeur.py entrainer` | ~3 min (CPU, 3 variantes x 3 graines) | `sauvegardes/pompes_autoencodeur.pt`, `resultats/pompes_autoencodeur_variantes_val.csv` |
| `uv run python projet/pompes/skab_autoencodeur.py evaluer` | ~10 s (CPU) | `resultats/pompes_comparaison_val.csv`, `pompes_par_serie_val.csv`, `pompes_scores_val.png` |
| `uv run python projet/toles/localisation_reference.py` | ~15 s | `sauvegardes/localisation_reference.json`, réglages essayés |
| `python projet/toles/localisation_yolo.py entrainer` (GPU, voir plus bas) | ~25 min sur GPU (3 variantes) | `sauvegardes/localisation_yolo.pt` |
| `uv run python projet/toles/localisation_yolo.py evaluer` | ~15 s (CPU) | comparaison sur la validation dans `resultats/` |
| `uv run python projet/toles/localisation_yolo.py robustesse` | ~35 s (CPU) | validation sous flou, bruit, éclairage (option) |
| `uv run python projet/rares/rares_classification.py` | ~15 s (CPU, quelques minutes au premier lancement) | `resultats/rares_classification_val.csv` |
| `python projet/rares/rares_localisation.py entrainer` (GPU) | à mesurer (6 entraînements YOLO) | `sauvegardes/rares/*.pt` |
| `uv run python projet/rares/rares_localisation.py evaluer` | ~2 min (CPU) | `resultats/rares_localisation_val.csv` |

### Localisation : entraînement sur GPU

L'environnement du dépôt installe PyTorch en version CPU (`uv.lock`, à ne pas modifier). YOLO a été ré-entraîné sur
GPU dans un environnement à part, avec les mêmes versions que `uv.lock` sauf PyTorch en version CUDA :

```bash
uv venv --python 3.13 ~/.venvs/projet-dl-gpu
uv pip install --python ~/.venvs/projet-dl-gpu/bin/python torch==2.14.1 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cu130
uv pip freeze | grep -v -E "^(torch|torchvision)==" > /tmp/req.txt     # versions de l'environnement du dépôt
uv pip install --python ~/.venvs/projet-dl-gpu/bin/python -r /tmp/req.txt
~/.venvs/projet-dl-gpu/bin/python projet/toles/localisation_yolo.py entrainer
```

`evaluer` donne aussi la mesure « avec classe » de la référence à partir de `sauvegardes/toles_reference.joblib` (les
boîtes de la référence reçoivent alors le type prédit pour l'image par le SVM).

`rares_localisation.py entrainer` s'entraîne de la même façon, dans le même environnement GPU. On peut lancer une
partie des tirages seulement : `--tirages 0`.

Sans GPU, la même commande marche dans l'environnement du dépôt (`uv run python ...`), mais elle est beaucoup plus
longue. L'évaluation, elle, repart des poids sauvegardés et tourne sur CPU.

### NEU-DET : quelle archive

`tp.decoupage_neu()` trie les chemins des fichiers : une archive rangée autrement (par exemple `train/` et
`validation/`) donne un autre découpage, donc un autre jeu de test. Utiliser la version Kaggle
`rdsunday/neu-urface-defect-database` (dossiers `NEU-DET/IMAGES/` et `NEU-DET/ANNOTATIONS/`), décompressée dans
`donnees/NEU/`. Contrôle : `verifier_etiquettes.py` doit trouver 76, 5 et 42 images mixtes en entraînement,
validation et test.

`deep_classification.py entrainer --rapide` fait un essai d'une minute pour vérifier l'installation (rien n'est sauvegardé).

Aucun script ne lit le jeu de test pour l'instant : il sera évalué une seule fois, par le pipeline final.
Pipeline à commande unique, environ 3 min sur CPU (176 s mesurées sur un i5-1335U, caches déjà calculés) :
`uv run python projet/main.py` (validation) ou
`uv run python projet/main.py --partie test --confirmer-test` (évaluation finale, une seule fois). Il lance les
évaluations à partir des sauvegardes, sans ré-entraîner. Les trois parties y sont branchées (classification et
localisation des tôles, défauts rares, pompes) ; une partie s'ajoute en une ligne dans la liste `ETAPES` de
`main.py`, son script doit accepter `--partie val|test` et `--confirmer-test`.
