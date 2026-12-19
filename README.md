# Projet Usine 4.0 : inspection des tôles et surveillance des pompes

Projet du module « Application au deep learning », ING3 option IA, CY Tech (enseignant : Franklin Brasa).

L'étude répond à deux besoins d'une aciérie :

1. Inspection des tôles (NEU-DET) : reconnaître le type d'un défaut de surface et le localiser, y compris pour un
   défaut rare dont on n'a qu'une quinzaine d'images (`crazing`).
2. Maintenance des pompes (SKAB) : détecter les anomalies de fonctionnement à partir des capteurs, assez tôt pour
   intervenir.

Le rapport pour la direction de l'usine est dans `projet/rapport.pdf`.

## Membres du groupe

| Membre              | Compte GitHub          |
| ------------------- | ---------------------- |
| Romain Comparetto   | `romainc12`          |
| Adam Terrak         | `NayJi7`             |
| Assia Brouziyne     | `assiabr`            |
| Sofiane Ait El Hadj | `aitelhadjsofiane14` |

## Installation

L'environnement est géré par [uv](https://docs.astral.sh/uv/), qui installe aussi la bonne version de Python.

```bash
git clone https://github.com/assiabr/projet_DL
cd projet_DL
uv sync
```

## Données

- NEU-DET : télécharger l'archive Kaggle `rdsunday/neu-urface-defect-database` (compte Kaggle gratuit) et la
  décompresser dans `donnees/NEU/`. On doit obtenir `donnees/NEU/NEU-DET/IMAGES/` et
  `donnees/NEU/NEU-DET/ANNOTATIONS/`. Une archive rangée autrement donne un autre découpage, donc un autre jeu de test.
- SKAB : téléchargé automatiquement au premier lancement.

Contrôle des données et du découpage (1 800 images, 180 / 20 / 100 par type en entraînement / validation / test) :

```bash
uv run python projet/verifier_donnees.py
```

## Lancer le pipeline

Une seule commande relance les évaluations des trois parties à partir des modèles sauvegardés
(`projet/sauvegardes/`), sans ré-entraîner :

```bash
uv run python projet/main.py                                  # validation
uv run python projet/main.py --partie test --confirmer-test   # évaluation finale sur le test
```

Durée mesurée : 176 s sur CPU (Intel Core i5-1335U, sans GPU), caches déjà calculés. Le premier lancement sur une
machine neuve est plus long de quelques minutes : il calcule les descripteurs d'images et prépare le jeu YOLO.

| Étape du pipeline                                                  | Durée |
| ------------------------------------------------------------------- | ------ |
| Partie 1, classification (SVM, ResNet18 gelé, ResNet18 fine-tuné) | 10 s   |
| Partie 1, localisation (référence sans DL et YOLOv8n)             | 27 s   |
| Partie 2, défauts rares : classification                           | 14 s   |
| Partie 2, défauts rares : localisation                             | 121 s  |
| Partie 3, pompes                                                    | 4 s    |

Le jeu de test n'est lu qu'avec `--confirmer-test` : tous les réglages ont été faits sur la validation, et le test
n'est évalué qu'une seule fois, à la fin.

## Où sont les résultats

- `projet/resultats/` : tous les tableaux (`.csv`) et figures (`.png`) produits par le pipeline, suffixés `_val` ou
  `_test`.
- `projet/BILAN.md` : les résultats commentés, les décisions prises et les limites, partie par partie.
- `projet/sauvegardes/` : les modèles retenus et leurs réglages, versionnés.

## Refaire les entraînements

Les entraînements restent dans le code. Les commandes, leur ordre et leur durée sont dans
[`projet/README.md`](projet/README.md). Les entraînements YOLO (parties 1 et 2) ont été faits sur GPU ; les autres
tournent sur CPU en quelques minutes.

## Organisation du dépôt

```
README.md          ce fichier
projet/            code du pipeline, sauvegardes, résultats, BILAN.md et rapport.pdf
  main.py          pipeline à commande unique
  config.py        graine, découpage, hypothèses de coût
  toles/           partie 1 : classification et localisation des défauts
  rares/           partie 2 : défaut rare réduit à 15 images
  pompes/          partie 3 : détection d'anomalies sur SKAB
prenom_nom/        les TD de chaque membre
outils/, pyproject.toml, uv.lock   fournis par le dépôt du cours
```

## Usage des outils d'IA

Des assistants d'IA générative (Claude) ont servi d'outil d'aide : recherches, explications, débogage ou encore de rédaction (sauf pour le rapport). Les choix de méthode, les hypothèses de coût, la vérification des résultats et la rédaction du rapport sont le travail du groupe.
