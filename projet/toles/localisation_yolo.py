"""Partie 1, étape 4 : localiser et nommer les défauts des tôles avec YOLO (détecteur pré-entraîné COCO, ré-entraîné).

Trois commandes (la troisième, robustesse, mesure la validation sous flou, bruit et éclairage dégradés) :
  entrainer : ré-entraîne quelques variantes (taille du modèle, résolution) sur l'entraînement du découpage commun,
              les compare sur la validation (mAP@0.5) et sauvegarde la meilleure dans projet/sauvegardes/ ;
  evaluer   : recharge le modèle sauvegardé, choisit le seuil de confiance sur la validation (coûts de config.py,
              ou meilleur F1 tant qu'ils ne sont pas fixés), puis mesure YOLO et la référence sans deep learning
              avec les MÊMES règles (localisation_commun.py). Le test n'est lu qu'avec --partie test --confirmer-test.

Lancer depuis la racine du dépôt :
    python projet/toles/localisation_yolo.py entrainer     # sur GPU de préférence (quelques minutes par variante)
    uv run python projet/toles/localisation_yolo.py evaluer   # sur CPU, à partir des poids sauvegardés (~1 min)
Les entraînements du groupe ont été faits sur GPU (PyTorch CUDA dans un environnement à part, mêmes versions que
uv.lock sinon) ; l'évaluation à partir des poids sauvegardés tourne dans l'environnement CPU du dépôt.

Pour la partie 2 (défauts rares) : entrainer_variante() accepte un découpage `parties` modifié (par exemple avec un
type réduit à 15 images en entraînement) et un dossier de travail distinct ; validation et test ne changent pas.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import localisation_commun as lc
import localisation_reference as lr

# Variantes comparées sur la validation. Les images font 200 px : agrandir l'entrée aide à voir les petits défauts,
# au prix du temps de calcul.
VARIANTES = [
    {"nom": "yolov8n_320", "poids": "yolov8n.pt", "taille": 320},
    {"nom": "yolov8n_640", "poids": "yolov8n.pt", "taille": 640},
    {"nom": "yolov8s_640", "poids": "yolov8s.pt", "taille": 640},
]
EPOQUES = 100          # avec arrêt anticipé : on s'arrête si le mAP de validation ne progresse plus pendant PATIENCE
PATIENCE = 25
LOT = 16
NOM_POIDS = "localisation_yolo.pt"
NOM_INFOS = "localisation_yolo.json"


def preparer_jeu(parties: dict, dossier: Path) -> Path:
    """Jeu au format YOLO (images/ et labels/ par partie) qui respecte le découpage donné. Renvoie la config."""
    import tp_utils as tp
    import config
    if (dossier / "config.yaml").exists():
        return dossier / "config.yaml"
    return tp.voc_vers_yolo(config.DONNEES / "NEU", dossier, tp.NEU_CLASSES, graine=config.GRAINE, parties=parties)


def entrainer_variante(variante: dict, parties: dict | None = None, dossier_jeu: Path | None = None,
                       dossier_sortie: Path | None = None) -> dict:
    """Ré-entraîne une variante ; renvoie ses mesures de validation et le chemin de ses meilleurs poids."""
    import tp_utils as tp
    import config
    parties = parties if parties is not None else lc.parties_communes()
    dossier_jeu = dossier_jeu or config.CACHE / "neu_yolo"
    dossier_sortie = dossier_sortie or config.SORTIES / "yolo"
    cfg = preparer_jeu(parties, dossier_jeu)
    modele = tp.charger_yolo(variante["poids"])
    t0 = time.time()
    # La validation sert à choisir la meilleure époque (best.pt) : c'est un réglage, fait sur la validation.
    modele.train(data=str(cfg), epochs=EPOQUES, patience=PATIENCE, imgsz=variante["taille"], batch=LOT,
                 workers=2, seed=config.GRAINE, deterministic=True, plots=False, verbose=False,
                 project=str(dossier_sortie), name=variante["nom"], exist_ok=True)
    duree = time.time() - t0
    best = dossier_sortie / variante["nom"] / "weights" / "best.pt"
    r = _yolo(best).val(data=str(cfg), split="val", imgsz=variante["taille"], batch=LOT, workers=2, plots=False,
                        verbose=False)
    return {"variante": variante["nom"], "mAP@0.5 (val)": round(float(r.box.map50), 4),
            "mAP@0.5:0.95 (val)": round(float(r.box.map), 4), "durée d'entraînement (min)": round(duree / 60, 1),
            "poids": str(best), "taille": variante["taille"]}


def _yolo(chemin):
    from ultralytics import YOLO
    return YOLO(str(chemin))


def commande_entrainer(variantes: list) -> None:
    import torch
    print(f"appareil : {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'}")
    lignes = []
    for v in variantes:
        print(f"\n=== {v['nom']} ===")
        lignes.append(entrainer_variante(v))
        print({k: x for k, x in lignes[-1].items() if k != "poids"})
    tab = pd.DataFrame(lignes).sort_values("mAP@0.5 (val)", ascending=False).reset_index(drop=True)
    print("\nVariantes classées par mAP@0.5 sur la validation :")
    print(tab.drop(columns=["poids"]).to_string(index=False))
    lc.RESULTATS.mkdir(exist_ok=True)
    tab.drop(columns=["poids"]).to_csv(lc.RESULTATS / "localisation_yolo_variantes_val.csv", index=False)
    meilleure = tab.iloc[0]
    lc.SAUVEGARDES.mkdir(exist_ok=True)
    shutil.copy(meilleure["poids"], lc.SAUVEGARDES / NOM_POIDS)
    infos = {"variante": meilleure["variante"], "taille": int(meilleure["taille"]),
             "mAP@0.5 (val)": float(meilleure["mAP@0.5 (val)"]),
             "critere": "meilleur mAP@0.5 sur la validation parmi " + ", ".join(v["nom"] for v in variantes)}
    (lc.SAUVEGARDES / NOM_INFOS).write_text(json.dumps(infos, indent=2, ensure_ascii=False))
    print(f"\nretenu : {meilleure['variante']} -> {lc.SAUVEGARDES / NOM_POIDS}")


def charger_modele():
    infos = json.loads((lc.SAUVEGARDES / NOM_INFOS).read_text())
    return _yolo(lc.SAUVEGARDES / NOM_POIDS), infos


def predire(modele, verites_: dict, taille: int, conf_min: float = 0.01) -> dict:
    """Toutes les boîtes de score >= conf_min (le seuil de décision est appliqué ensuite).

    NMS agnostique : sur une même zone, on ne garde qu'une boîte, quel que soit son type ; sinon deux boîtes de
    types différents sur un même défaut compteraient comme une fausse alerte dans la mesure sans classe."""
    noms = list(verites_)
    sortie = {}
    for nom, r in zip(noms, modele.predict([str(verites_[n]["chemin"]) for n in noms], conf=conf_min, imgsz=taille,
                                           agnostic_nms=True, verbose=False, stream=True)):
        sortie[nom] = {"boites": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy(),
                       "classes": r.boxes.cls.cpu().numpy().astype(int)}
    return sortie


def ap_par_type(modele, partie: str, taille: int) -> dict:
    """AP@0.5 par type de défaut, calculé par Ultralytics sur la partie demandée (mesure standard en détection)."""
    import tp_utils as tp
    import config
    cfg = preparer_jeu(lc.parties_communes(), config.CACHE / "neu_yolo")
    r = modele.val(data=str(cfg), split=partie, imgsz=taille, batch=LOT, workers=0, plots=False, verbose=False)
    ap = {tp.NEU_CLASSES[int(i)]: round(float(a), 3) for i, a in zip(r.box.ap_class_index, r.box.ap50)}
    return {"mAP@0.5": round(float(r.box.map50), 3), "mAP@0.5:0.95": round(float(r.box.map), 3), **ap}


def ligne(methode: str, c: dict) -> dict:
    s = lc.scores(c)
    return {"méthode": methode, "vrais positifs": c["vp"], "fausses alertes": c["fa"], "oublis": c["oublis"],
            **{k: round(v, 3) for k, v in s.items()}}


def commande_evaluer(partie: str) -> None:
    modele, infos = charger_modele()
    taille = infos["taille"]
    lc.RESULTATS.mkdir(exist_ok=True)
    suffixe = partie

    # 1. Seuil de confiance : toujours choisi sur la validation, puis figé.
    verites_val = lc.verites("val")
    preds_val = predire(modele, verites_val, taille)
    seuil, critere, essais = lc.choisir_seuil(preds_val, verites_val)
    pd.DataFrame(essais).to_csv(lc.RESULTATS / "localisation_yolo_seuils_val.csv", index=False)
    print(f"YOLO retenu : {infos['variante']} ; seuil de confiance {seuil} ({critere})")

    # 2. Mesure sur la partie demandée, mêmes règles pour les deux méthodes.
    verites_ = verites_val if partie == "val" else lc.verites("test")
    preds_yolo = lc.filtrer(preds_val if partie == "val" else predire(modele, verites_, taille), seuil)
    reglage = json.loads((lc.SAUVEGARDES / "localisation_reference.json").read_text())["reglage"]
    preds_ref = lr.predire(verites_, reglage)
    preds_ref_type = lr.ajouter_type_svm(preds_ref, verites_)

    comparaison, par_type, par_taille = [], [], []
    for nom_m, p, p_type in (("référence sans DL (écart au fond)", preds_ref, preds_ref_type),
                             (f"YOLO {infos['variante']}, seuil {seuil}", preds_yolo, preds_yolo)):
        c03 = lc.compter(p, verites_, lc.IOU_CORRECT)
        comparaison.append({"mesure": "sans classe, IoU 0,3", **ligne(nom_m, c03)})
        comparaison.append({"mesure": "sans classe, IoU 0,5", **ligne(nom_m, lc.compter(p, verites_, lc.IOU_STRICT))})
        if p_type is not None:
            comparaison.append({"mesure": "avec classe, IoU 0,5",
                                **ligne(nom_m, lc.compter(p_type, verites_, lc.IOU_STRICT, avec_classe=True))})
        par_type.append({"méthode": nom_m, **{t: round(v, 3) for t, v in lc.rappel_par_type(c03).items()}})
        par_taille.append({"méthode": nom_m, **{t: f"{r:.3f} ({n} boîtes)"
                                                for t, (r, n) in lc.rappel_par_taille(c03).items()}})

    tab = pd.DataFrame(comparaison)
    n_defauts = sum(len(v["boites"]) for v in verites_.values())
    print(f"\n=== {partie} : {len(verites_)} images, {n_defauts} défauts annotés ===")
    print(tab.to_string(index=False))
    print("\nRappel par type de défaut (sans classe, IoU 0,3) :")
    print(pd.DataFrame(par_type).to_string(index=False))
    print("\nRappel par taille de défaut (sans classe, IoU 0,3) :")
    print(pd.DataFrame(par_taille).to_string(index=False))
    ap = ap_par_type(modele, partie, taille)
    print("\nYOLO, AP@0.5 par type (Ultralytics) :", ap)

    tab.to_csv(lc.RESULTATS / f"localisation_comparaison_{suffixe}.csv", index=False)
    pd.DataFrame(par_type).to_csv(lc.RESULTATS / f"localisation_rappel_par_type_{suffixe}.csv", index=False)
    pd.DataFrame(par_taille).to_csv(lc.RESULTATS / f"localisation_rappel_par_taille_{suffixe}.csv", index=False)
    pd.DataFrame([ap]).to_csv(lc.RESULTATS / f"localisation_yolo_ap_par_type_{suffixe}.csv", index=False)
    figure_exemples(verites_, preds_yolo, preds_ref, lc.RESULTATS / f"localisation_exemples_{suffixe}.png")
    print(f"\ntableaux et figure écrits dans {lc.RESULTATS}")


def figure_exemples(verites_: dict, preds_yolo: dict, preds_ref: dict, sortie: Path, par_type: int = 2) -> None:
    """Deux images par type : annotations (vert), YOLO (rouge), référence (bleu)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import tp_utils as tp
    noms = []
    for c in range(len(tp.NEU_CLASSES)):
        noms += [n for n, v in verites_.items() if tp._classe_neu(Path(n)) == tp.NEU_CLASSES[c]][:par_type]
    fig, axes = plt.subplots(len(tp.NEU_CLASSES), par_type, figsize=(3 * par_type, 3 * len(tp.NEU_CLASSES)))
    for ax, nom in zip(axes.ravel(), noms):
        ax.imshow(lr.lire_gris(verites_[nom]["chemin"]), cmap="gray")
        for boites, couleur in ((verites_[nom]["boites"], "lime"), (preds_yolo[nom]["boites"], "red"),
                                (preds_ref[nom]["boites"], "deepskyblue")):
            for x1, y1, x2, y2 in boites:
                ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color=couleur, lw=1.5))
        ax.set_title(nom, fontsize=8)
        ax.axis("off")
    fig.suptitle("vert : annotation ; rouge : YOLO ; bleu : référence sans deep learning", fontsize=9)
    fig.tight_layout()
    fig.savefig(sortie, dpi=110)
    plt.close(fig)


# Conditions dégradées (non exigé par le sujet) : ce qu'une caméra de ligne peut subir.
PERTURBATIONS = {
    "aucune": lambda g, rng: g,
    "flou léger (sigma 1)": lambda g, rng: _flou(g, 1.0),
    "flou fort (sigma 2)": lambda g, rng: _flou(g, 2.0),
    "bruit léger (écart-type 8)": lambda g, rng: g + rng.normal(0, 8, g.shape),
    "bruit fort (écart-type 20)": lambda g, rng: g + rng.normal(0, 20, g.shape),
    "sous-exposition (x 0,6)": lambda g, rng: g * 0.6,
    "surexposition (x 1,4)": lambda g, rng: g * 1.4,
}


def _flou(g, sigma):
    import cv2
    return cv2.GaussianBlur(g, (0, 0), sigma)


def commande_robustesse() -> None:
    """Validation dégradée : mêmes réglages (gelés), mêmes règles de mesure, une ligne par perturbation."""
    import cv2
    import config
    modele, infos = charger_modele()
    seuil = choisir_seuil_fige(modele, infos)
    reglage = json.loads((lc.SAUVEGARDES / "localisation_reference.json").read_text())["reglage"]
    verites_ = lc.verites("val")
    lignes = []
    for nom_p, f in PERTURBATIONS.items():
        rng = np.random.default_rng(config.GRAINE)
        gris = {n: np.clip(f(lr.lire_gris(v["chemin"]), rng), 0, 255).astype(np.float32) for n, v in verites_.items()}
        preds_ref = {n: lr.detecter(g, **reglage) for n, g in gris.items()}
        noms = list(gris)
        images = [cv2.cvtColor(gris[n].astype(np.uint8), cv2.COLOR_GRAY2BGR) for n in noms]
        preds_yolo = {}
        for n, r in zip(noms, modele.predict(images, conf=seuil, imgsz=infos["taille"], agnostic_nms=True,
                                             verbose=False, stream=True)):
            preds_yolo[n] = {"boites": r.boxes.xyxy.cpu().numpy(), "scores": r.boxes.conf.cpu().numpy(),
                             "classes": r.boxes.cls.cpu().numpy().astype(int)}
        for nom_m, p in (("référence sans DL", preds_ref), (f"YOLO {infos['variante']}", preds_yolo)):
            s = lc.scores(lc.compter(p, verites_, lc.IOU_CORRECT))
            lignes.append({"perturbation": nom_p, "méthode": nom_m, **{k: round(v, 3) for k, v in s.items()}})
    tab = pd.DataFrame(lignes)
    print("Validation dégradée (sans classe, IoU 0,3), réglages et seuil gelés :")
    print(tab.to_string(index=False))
    lc.RESULTATS.mkdir(exist_ok=True)
    tab.to_csv(lc.RESULTATS / "localisation_robustesse_val.csv", index=False)


def choisir_seuil_fige(modele, infos) -> float:
    """Le seuil de confiance choisi sur la validation non dégradée (même règle que commande_evaluer)."""
    verites_val = lc.verites("val")
    seuil, _, _ = lc.choisir_seuil(predire(modele, verites_val, infos["taille"]), verites_val)
    return seuil


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = ap.add_subparsers(dest="commande", required=True)
    e = sous.add_parser("entrainer")
    e.add_argument("--variantes", nargs="*", help="noms des variantes à entraîner (par défaut : toutes)")
    v = sous.add_parser("evaluer")
    v.add_argument("--partie", default="val", choices=("val", "test"))
    v.add_argument("--confirmer-test", action="store_true")
    sous.add_parser("robustesse", help="validation dégradée (flou, bruit, éclairage), non exigé par le sujet")
    args = ap.parse_args()
    if args.commande == "entrainer":
        commande_entrainer([x for x in VARIANTES if not args.variantes or x["nom"] in args.variantes])
    elif args.commande == "robustesse":
        commande_robustesse()
    else:
        lc.verifier_partie(args.partie, args.confirmer_test)
        commande_evaluer(args.partie)


if __name__ == "__main__":
    np.set_printoptions(precision=3)
    main()
