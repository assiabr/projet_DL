"""Partie 1, étape 4 : référence sans deep learning pour localiser les défauts des tôles.

Idée (étape 11 du TD 2) : une tôle saine est une texture régulière ; un défaut s'écarte du fond local.
  1. fond local = image en niveaux de gris très floutée (flou gaussien d'écart-type sigma) ;
  2. écart = |image - fond| ; on garde les pixels dont l'écart dépasse moyenne + k écarts-types (de l'image) ;
  3. fermeture morphologique (dilatation puis érosion, noyau carré) : relie les morceaux d'un même défaut ;
  4. chaque composante connexe d'au moins `aire` pixels donne une boîte.
Cette méthode localise sans nommer le défaut. Pour un système classique complet, chaque boîte reçoit le type
prédit pour l'image par la référence de classification (SVM sur descripteurs de texture, reference_classique.py).

Réglages (sigma, k, noyau, aire) choisis sur la validation (meilleur F1, sans classe, IoU >= 0,3).
Le test n'est lu que par --partie test --confirmer-test, une seule fois, à la fin.

Lancer depuis la racine du dépôt :
    uv run python projet/toles/localisation_reference.py              # réglage et mesure sur la validation
Écrit : projet/sauvegardes/localisation_reference.json (réglages retenus)
        projet/resultats/localisation_reference_reglages_val.csv (tous les réglages essayés)
"""
import argparse
import itertools
import json
import time

import cv2
import numpy as np
import pandas as pd

import localisation_commun as lc

# Grille élargie après un premier essai dont le meilleur réglage tombait au bord (sigma 25, noyau 15, aire 400).
GRILLE = {"sigma": (10, 25, 40, 60), "k": (1.0, 1.5, 2.0, 2.5), "noyau": (9, 15, 25, 35), "aire": (150, 400, 800, 1500)}


def boites_depuis_masque(masque: np.ndarray, aire_min: int) -> np.ndarray:
    """Boîtes englobantes (n, 4) [x1, y1, x2, y2] des composantes connexes d'au moins aire_min pixels."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(masque.astype(np.uint8), connectivity=8)
    boites = [[x, y, x + w, y + h] for x, y, w, h, a in stats[1:] if a >= aire_min]   # 0 = le fond
    return np.array(boites, dtype=np.float32).reshape(-1, 4)


def detecter(gris: np.ndarray, sigma: float, k: float, noyau: int, aire: int) -> dict:
    """Boîtes d'une image en niveaux de gris (float32). Score : écart moyen dans la boîte (pour classer les boîtes)."""
    ecart = np.abs(gris - cv2.GaussianBlur(gris, (0, 0), sigma))
    masque = (ecart > ecart.mean() + k * ecart.std()).astype(np.uint8)
    masque = cv2.morphologyEx(masque, cv2.MORPH_CLOSE, np.ones((noyau, noyau), np.uint8))
    boites = boites_depuis_masque(masque, aire)
    score = np.array([ecart[int(y1):int(y2), int(x1):int(x2)].mean() for x1, y1, x2, y2 in boites], dtype=np.float32)
    return {"boites": boites, "scores": score, "classes": np.zeros(len(boites), dtype=int)}


def lire_gris(chemin) -> np.ndarray:
    return cv2.imread(str(chemin), cv2.IMREAD_GRAYSCALE).astype(np.float32)


def predire(verites_: dict, reglage: dict) -> dict:
    return {nom: detecter(lire_gris(v["chemin"]), **reglage) for nom, v in verites_.items()}


def ajouter_type_svm(predictions: dict, verites_: dict) -> dict | None:
    """Donne à chaque boîte le type prédit pour l'image par la référence de classification (si elle a été entraînée)."""
    import joblib
    import config
    import reference_classique as rc
    chemin = config.PROJET / "sauvegardes" / rc.NOM_SAUVEGARDE
    if not chemin.exists():
        print("(référence de classification absente : lancer reference_classique.py entrainer pour la mesure « avec classe »)")
        return None
    ref = joblib.load(chemin)
    noms = list(verites_)
    X = np.stack([rc.extraire(verites_[n]["chemin"]) for n in noms])
    types = ref["modele"].predict(X)
    return {n: {**predictions[n], "classes": np.full(len(predictions[n]["boites"]), t, dtype=int)}
            for n, t in zip(noms, types)}


def regler(verites_val: dict) -> tuple[dict, pd.DataFrame]:
    """Essaie toute la grille sur la validation ; renvoie le meilleur réglage (F1 sans classe, IoU >= 0,3)."""
    gris = {nom: lire_gris(v["chemin"]) for nom, v in verites_val.items()}
    lignes = []
    for sigma, k, noyau, aire in itertools.product(*GRILLE.values()):
        reglage = {"sigma": sigma, "k": k, "noyau": noyau, "aire": aire}
        preds = {nom: detecter(g, **reglage) for nom, g in gris.items()}
        sc = lc.scores(lc.compter(preds, verites_val))
        lignes.append({**reglage, **{c: round(v, 4) for c, v in sc.items()}})
    tab = pd.DataFrame(lignes).sort_values(["F1", "rappel"], ascending=False).reset_index(drop=True)
    meilleur = {c: tab.loc[0, c].item() for c in GRILLE}
    return meilleur, tab


def mesurer(predictions: dict, verites_: dict, avec_type: dict | None) -> dict:
    """Les mesures communes, dans le format des tableaux de résultats."""
    c03 = lc.compter(predictions, verites_, lc.IOU_CORRECT)
    c05 = lc.compter(predictions, verites_, lc.IOU_STRICT)
    res = {"sans classe, IoU 0,3": lc.scores(c03), "sans classe, IoU 0,5": lc.scores(c05),
           "rappel par type (IoU 0,3)": lc.rappel_par_type(c03),
           "rappel par taille (IoU 0,3)": lc.rappel_par_taille(c03)}
    if avec_type is not None:
        res["avec classe, IoU 0,5"] = lc.scores(lc.compter(avec_type, verites_, lc.IOU_STRICT, avec_classe=True))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--partie", default="val", choices=("val", "test"))
    ap.add_argument("--confirmer-test", action="store_true")
    args = ap.parse_args()
    lc.verifier_partie(args.partie, args.confirmer_test)
    lc.SAUVEGARDES.mkdir(exist_ok=True)
    lc.RESULTATS.mkdir(exist_ok=True)
    chemin_reglage = lc.SAUVEGARDES / "localisation_reference.json"

    if args.partie == "val":
        verites_val = lc.verites("val")
        t0 = time.time()
        reglage, tab = regler(verites_val)
        print(f"{len(tab)} réglages essayés sur la validation en {time.time() - t0:.0f} s ; les 5 meilleurs :")
        print(tab.head(5).to_string(index=False))
        tab.to_csv(lc.RESULTATS / "localisation_reference_reglages_val.csv", index=False)
        chemin_reglage.write_text(json.dumps({"reglage": reglage, "critere": "meilleur F1 sur la validation, "
                                              "sans classe, IoU >= 0,3"}, indent=2, ensure_ascii=False))
        verites_ = verites_val
    else:
        reglage = json.loads(chemin_reglage.read_text())["reglage"]
        verites_ = lc.verites("test")

    preds = predire(verites_, reglage)
    res = mesurer(preds, verites_, ajouter_type_svm(preds, verites_))
    print(f"\nRéglage retenu : {reglage}")
    for cle, v in res.items():
        print(f"{cle} : " + ", ".join(f"{k} {x if isinstance(x, tuple) else round(x, 3)}" for k, x in v.items()))


if __name__ == "__main__":
    main()
