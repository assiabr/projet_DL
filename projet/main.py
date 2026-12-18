"""Pipeline du projet : relance les évaluations de chaque partie à partir des sauvegardes (projet/sauvegardes/).

Depuis la racine du dépôt :
    uv run python projet/main.py                                  # sur la validation
    uv run python projet/main.py --partie test --confirmer-test   # évaluation finale, une seule fois

Chaque partie reste un script indépendant : on les lance l'un après l'autre et on mesure leur durée.
Les entraînements ne sont pas relancés ici (commandes dans projet/README.md).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJET = Path(__file__).resolve().parent

# (nom, script, arguments). Chaque partie s'ajoute ici quand elle est prête ; le script doit accepter
# --partie val|test et --confirmer-test.
ETAPES = [
    ("Partie 1, classification", "toles/deep_classification.py", ["evaluer"]),   # les 3 méthodes, référence comprise
    ("Partie 1, localisation", "toles/localisation_yolo.py", ["evaluer"]),
    ("Partie 2, classification", "rares/rares_classification.py", []),
    ("Partie 2, localisation", "rares/rares_localisation.py", ["evaluer"]),
    ("Partie 3, pompes", "pompes/skab_autoencodeur.py", ["evaluer"]),
]


def main():
    parser = argparse.ArgumentParser(description="Pipeline du projet Usine 4.0")
    parser.add_argument("--partie", default="val", choices=("val", "test"))
    parser.add_argument("--confirmer-test", action="store_true")
    args = parser.parse_args()
    if args.partie == "test" and not args.confirmer_test:
        raise SystemExit("Le test ne s'évalue qu'une seule fois, réglages gelés. "
                         "Ajoutez --confirmer-test si c'est bien l'évaluation finale.")

    debut = time.perf_counter()
    for nom, script, arguments in ETAPES:
        commande = [sys.executable, str(PROJET / script), *arguments, "--partie", args.partie]
        if args.confirmer_test:
            commande.append("--confirmer-test")
        print(f"\n===== {nom} =====", flush=True)
        t = time.perf_counter()
        subprocess.run(commande, check=True)      # on s'arrête à la première partie qui échoue
        print(f"({nom} : {time.perf_counter() - t:.0f} s)")
    print(f"\nTerminé en {time.perf_counter() - debut:.0f} s. Résultats dans projet/resultats/.")


if __name__ == "__main__":
    main()
