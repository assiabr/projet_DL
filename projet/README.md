# Projet Usine 4.0 — code

Le sujet est dans [`SUJET.md`](SUJET.md), l'état d'avancement dans [`BILAN.md`](BILAN.md).

## Prérequis

- `uv sync` à la racine du dépôt.
- NEU-DET décompressé dans `donnees/NEU/` (dossiers `IMAGES/` et `ANNOTATIONS/`, version Kaggle avec les `.xml`).
- SKAB est téléchargé automatiquement au premier lancement (`tp.charger_skab()`).

## Organisation

```
projet/
  config.py                     graine, chemins, découpage, hypothèses de coût
  verifier_donnees.py           contrôle des données et du découpage
  toles/
    exploration.py              images, annotations, boîtes (étape 1)
    verifier_etiquettes.py      images contenant plusieurs types de défaut (étape 1)
    reference_classique.py      référence sans deep learning : LBP + HOG + SVM (étape 2)
    deep_classification.py      ResNet18 gelé et fine-tuné (étape 3)
  pompes/
    skab_reference.py           découpage temporel et détecteurs classiques
  modeles/ cache/ sorties/      générés, non versionnés
```

## Lancement (depuis la racine du dépôt)

Les scripts sont à lancer dans cet ordre. Durées mesurées sur un portable, CPU.

| Commande | Durée | Produit |
| --- | --- | --- |
| `uv run python projet/verifier_donnees.py` | < 1 min | effectifs par partie |
| `uv run python projet/toles/exploration.py` | < 1 min | `sorties/annotations_neu.csv`, `sorties/exemples_neu.png` |
| `uv run python projet/toles/verifier_etiquettes.py` | < 10 s | bilan des images mixtes |
| `uv run python projet/toles/reference_classique.py` | ~1 min | `modeles/toles_reference.joblib` |
| `uv run python projet/toles/deep_classification.py` | ~10 min | `modeles/toles_resnet18_finetune.pt` |
| `uv run python projet/pompes/skab_reference.py` | ~1 min | tableau de validation SKAB |

`deep_classification.py --rapide` fait un essai d'une minute pour vérifier l'installation.

Aucun script ne lit le jeu de test pour l'instant : il sera évalué une seule fois, par le pipeline final.
Le pipeline à commande unique (`main.py`) n'est pas encore écrit.
