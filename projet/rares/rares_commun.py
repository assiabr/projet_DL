"""Partie 2 : fonctions communes (réduction du type rare, tirages, part de la perte récupérée)."""
import sys
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parent.parent.parent
for _chemin in (RACINE / "outils", RACINE / "projet", RACINE / "projet" / "toles"):
    if str(_chemin) not in sys.path:
        sys.path.insert(0, str(_chemin))

import config  # noqa: E402

RESULTATS = config.PROJET / "resultats"
SAUVEGARDES = config.PROJET / "sauvegardes" / "rares"


def type_rare() -> str:
    if config.DEFAUT_RARE is None:
        raise SystemExit("Choisir le type rare dans config.py (DEFAUT_RARE).")
    return config.DEFAUT_RARE


def parties_reduites(parties: dict, type_choisi: str, n: int, graine: int, classe_de) -> dict:
    """Garde n images d'entraînement du type choisi ; validation et test ne changent pas."""
    candidates = sorted(nom for nom, p in parties.items() if p == "train" and classe_de(nom) == type_choisi)
    rng = np.random.default_rng(graine)
    gardees = set(rng.choice(candidates, size=n, replace=False))
    return {nom: p for nom, p in parties.items()
            if not (p == "train" and classe_de(nom) == type_choisi and nom not in gardees)}


def verifier_type_isole(annotations: dict, type_choisi: str, classe_de) -> int:
    """Nombre de boîtes du type choisi dans des images d'un autre type (doit valoir 0)."""
    return sum(classes.count(type_choisi) for nom, classes in annotations.items() if classe_de(nom) != type_choisi)


def part_recuperee(complet: float, reduit: float, solution: float) -> float:
    """(solution - réduit) / (complet - réduit) : 0 = rien rattrapé, 1 = retour au niveau complet."""
    perte = complet - reduit
    if abs(perte) < 1e-9:
        return float("nan")
    return (solution - reduit) / perte


def moyenne_ecart(valeurs) -> str:
    v = np.asarray(valeurs, dtype=float)
    if len(v) == 1:
        return f"{v[0]:.3f}"
    return f"{v.mean():.3f} ± {v.std(ddof=1):.3f}"
