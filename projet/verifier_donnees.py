"""Étape 1 du projet : vérifier que les données et le découpage sont en place.

Lancer depuis la racine du dépôt :  uv run python projet/verifier_donnees.py
Ne modifie rien ; affiche les effectifs à recopier dans le rapport (cadre commun).
"""
import sys
from collections import Counter
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE / "outils"))
sys.path.insert(0, str(RACINE / "projet"))

import tp_utils as tp  # noqa: E402
import config  # noqa: E402


def verifier_neu() -> None:
    parties = tp.decoupage_neu(config.NEU_N_TEST_PAR_CLASSE, config.NEU_N_VAL_PAR_CLASSE, config.GRAINE)
    print(f"NEU-DET : {len(parties)} images au total")
    print("  par partie :", dict(Counter(parties.values())))
    # effectifs par type de défaut et par partie, d'après le préfixe du nom de fichier
    par_type = Counter()
    for nom, partie in parties.items():
        classe = tp._classe_neu(Path(nom))
        par_type[(classe, partie)] += 1
    for classe in tp.NEU_CLASSES:
        ligne = {p: par_type[(classe, p)] for p in ("train", "val", "test")}
        print(f"  {classe:16s} {ligne}")


def verifier_skab() -> None:
    skab = tp.charger_skab()
    series = skab["valve1"] + skab["valve2"] + skab["other"]
    n_lignes = sum(len(df) for df in series)
    n_anom = sum(int(df["anomaly"].sum()) for df in series)
    print(f"SKAB : {len(series)} séries étiquetées, {n_lignes} mesures, "
          f"{n_anom} marquées anomalie ({n_anom / n_lignes:.1%})")
    print("  1 série sans anomalie :", len(skab["anomaly-free"]), "mesures (non étiquetée)")
    for groupe in ("valve1", "valve2", "other"):
        dfs = skab[groupe]
        debut = min(df["datetime"].min() for df in dfs)
        fin = max(df["datetime"].max() for df in dfs)
        print(f"  {groupe:7s} {len(dfs):2d} séries, du {debut} au {fin}")


if __name__ == "__main__":
    verifier_neu()
    print()
    verifier_skab()
