"""Partie 2, localisation : YOLO de la partie 1 ré-entraîné avec 15 images du type rare.

    python projet/rares/rares_localisation.py entrainer          # GPU
    uv run python projet/rares/rares_localisation.py evaluer     # CPU
"""
import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

import rares_commun as rc_rares

TIRAGES = [0, 1, 2]
SURECHANTILLONNAGE = 8   # 15 images x 8 = 120 passages par époque
SITUATIONS = {"réduit": "reduit", "réduit + suréchantillonnage": "surech"}


# 1- Entraînement

def variante_retenue() -> dict:
    import localisation_commun as lc
    import localisation_yolo as ly
    infos = json.loads((lc.SAUVEGARDES / ly.NOM_INFOS).read_text())
    return next(v for v in ly.VARIANTES if v["nom"] == infos["variante"])


def dupliquer_images_rares(dossier_jeu: Path, noms: list, fois: int) -> int:
    ajoutees = 0
    for nom in noms:
        image = next((dossier_jeu / "images" / "train").glob(nom + ".*"))
        etiquette = dossier_jeu / "labels" / "train" / f"{nom}.txt"
        for k in range(1, fois):
            shutil.copy(image, image.with_name(f"{nom}_copie{k}{image.suffix}"))
            shutil.copy(etiquette, etiquette.with_name(f"{nom}_copie{k}.txt"))
            ajoutees += 1
    return ajoutees


def nom_poids(situation: str, tirage: int) -> str:
    return f"yolo_{SITUATIONS[situation]}_t{tirage}.pt"


def commande_entrainer(tirages: list) -> None:
    import config
    import localisation_commun as lc
    import localisation_yolo as ly
    import tp_utils as tp
    type_choisi = rc_rares.type_rare()
    classe_de = lambda nom: tp._classe_neu(Path(nom))  # noqa: E731
    variante = variante_retenue()
    parties = lc.parties_communes()
    rc_rares.SAUVEGARDES.mkdir(parents=True, exist_ok=True)
    fichier_infos = rc_rares.SAUVEGARDES / "localisation.json"
    infos = json.loads(fichier_infos.read_text()) if fichier_infos.exists() else {}

    for tirage in tirages:
        reduites = rc_rares.parties_reduites(parties, type_choisi, config.N_IMAGES_RARE, tirage, classe_de)
        gardees = sorted(n for n, p in reduites.items() if p == "train" and classe_de(n) == type_choisi)
        for situation, court in SITUATIONS.items():
            print(f"\n=== {situation}, tirage {tirage} ({len(gardees)} images {type_choisi}) ===")
            dossier_jeu = config.CACHE / "rares_yolo" / f"{court}_t{tirage}"
            if dossier_jeu.exists():
                shutil.rmtree(dossier_jeu)
            ly.preparer_jeu(reduites, dossier_jeu)
            if court == "surech":
                print(f"copies ajoutées : {dupliquer_images_rares(dossier_jeu, gardees, SURECHANTILLONNAGE)}")
            r = ly.entrainer_variante(variante, parties=reduites, dossier_jeu=dossier_jeu,
                                      dossier_sortie=config.SORTIES / "rares_yolo" / f"{court}_t{tirage}")
            shutil.copy(r["poids"], rc_rares.SAUVEGARDES / nom_poids(situation, tirage))
            infos[nom_poids(situation, tirage)] = {
                "situation": situation, "tirage": tirage, "type rare": type_choisi, "images gardées": gardees,
                "mAP@0.5 (val)": r["mAP@0.5 (val)"], "durée d'entraînement (min)": r["durée d'entraînement (min)"]}
            fichier_infos.write_text(json.dumps(infos, indent=2, ensure_ascii=False))
            print({k: v for k, v in r.items() if k != "poids"})


# 2- Évaluation

def mesurer_modele(modele, taille: int, partie: str, type_choisi: str, verites_val: dict, verites_: dict) -> dict:
    """Seuil choisi sur la validation, puis mesures sur la partie demandée."""
    import localisation_commun as lc
    import localisation_yolo as ly
    preds_val = ly.predire(modele, verites_val, taille)
    seuil, _, _ = lc.choisir_seuil(preds_val, verites_val)
    preds = preds_val if partie == "val" else ly.predire(modele, verites_, taille)
    preds = lc.filtrer(preds, seuil)
    sans_classe = lc.compter(preds, verites_)
    avec_classe = lc.compter(preds, verites_, lc.IOU_STRICT, avec_classe=True)
    s = lc.scores(sans_classe)
    return {"seuil": seuil,
            "rappel du type rare": lc.rappel_par_type(sans_classe)[type_choisi],
            "rappel du type rare, bon type exigé (IoU 0,5)": lc.rappel_par_type(avec_classe)[type_choisi],
            "AP@0.5 du type rare": ly.ap_par_type(modele, partie, taille).get(type_choisi, float("nan")),
            "F1 global": s["F1"], "rappel global": s["rappel"], "précision globale": s["précision"]}


def commande_evaluer(partie: str) -> None:
    import localisation_commun as lc
    import localisation_yolo as ly
    import tp_utils as tp
    type_choisi = rc_rares.type_rare()
    verites_val = lc.verites("val")
    verites_ = verites_val if partie == "val" else lc.verites("test")
    lignes = []

    modele, infos = ly.charger_modele()
    taille = infos["taille"]
    print(f"complet (modèle de la partie 1, {infos['variante']})...")
    lignes.append({"situation": "complet", "tirage": None,
                   **mesurer_modele(modele, taille, partie, type_choisi, verites_val, verites_)})
    for situation in SITUATIONS:
        for tirage in TIRAGES:
            poids = rc_rares.SAUVEGARDES / nom_poids(situation, tirage)
            if not poids.exists():
                print(f"absent, ignoré : {poids.name} (lancer d'abord la commande entrainer)")
                continue
            print(f"{situation}, tirage {tirage}...")
            lignes.append({"situation": situation, "tirage": tirage,
                           **mesurer_modele(ly._yolo(poids), taille, partie, type_choisi, verites_val, verites_)})

    tirages = pd.DataFrame(lignes)
    colonnes = ["rappel du type rare", "rappel du type rare, bon type exigé (IoU 0,5)", "AP@0.5 du type rare",
                "F1 global"]
    moy = tirages.groupby("situation", sort=False)[colonnes].mean()
    resume = []
    for situation, g in tirages.groupby("situation", sort=False):
        ligne = {"situation": situation, "tirages": len(g)}
        for col in colonnes:
            ligne[col] = rc_rares.moyenne_ecart(g[col])
        if situation.startswith("réduit +") and "réduit" in moy.index:
            for col in ("rappel du type rare", "AP@0.5 du type rare"):
                ligne[f"part récupérée ({col})"] = round(rc_rares.part_recuperee(
                    moy.loc["complet", col], moy.loc["réduit", col], moy.loc[situation, col]), 2)
        resume.append(ligne)
    resume = pd.DataFrame(resume)

    pd.set_option("display.width", 250)
    indice = tp.NEU_CLASSES.index(type_choisi)
    n_rares = sum(int((v["classes"] == indice).sum()) for v in verites_.values())
    print(f"\n=== {type_choisi}, {partie} ({n_rares} défauts {type_choisi} annotés) : moyenne ± écart-type ===")
    print(resume.to_string(index=False))
    rc_rares.RESULTATS.mkdir(exist_ok=True)
    resume.to_csv(rc_rares.RESULTATS / f"rares_localisation_{partie}.csv", index=False)
    tirages.round(4).to_csv(rc_rares.RESULTATS / f"rares_localisation_tirages_{partie}.csv", index=False)
    print(f"\ntableaux écrits dans {rc_rares.RESULTATS}")


# 3- Programme principal

def main():
    import localisation_commun as lc
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = ap.add_subparsers(dest="commande", required=True)
    e = sous.add_parser("entrainer")
    e.add_argument("--tirages", nargs="*", type=int, default=TIRAGES)
    v = sous.add_parser("evaluer")
    v.add_argument("--partie", default="val", choices=("val", "test"))
    v.add_argument("--confirmer-test", action="store_true")
    args = ap.parse_args()
    if args.commande == "entrainer":
        commande_entrainer(args.tirages)
    else:
        lc.verifier_partie(args.partie, args.confirmer_test)
        commande_evaluer(args.partie)


if __name__ == "__main__":
    main()
