"""Partie 1, étape 2 : référence sans deep learning pour la classification des tôles.

Descripteurs de texture faits main (LBP, HOG, statistiques d'intensité et de gradient) puis un classifieur
classique. Les réglages se font uniquement sur la validation.

Lancer depuis la racine du dépôt :
    uv run python projet/toles/reference_classique.py entrainer     # choix du modèle sur la validation (~1 min)
    uv run python projet/toles/reference_classique.py evaluer       # depuis projet/sauvegardes/
    uv run python projet/toles/reference_classique.py evaluer --partie test --confirmer-test   # une seule fois
Le modèle retenu est versionné dans projet/sauvegardes/toles_reference.joblib.

Étiquette utilisée : le type du nom de fichier (type principal). Métrique tolérante : une prédiction est
aussi comptée juste si ce type figure dans les annotations .xml de l'image (images mixtes).
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog, local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

VERSION_DESCRIPTEURS = "lbp8+lbp16+hog25+stats-v1"   # à changer si on modifie extraire() : invalide le cache


def extraire(chemin) -> np.ndarray:
    """Vecteur de descripteurs d'une image (niveaux de gris, 200x200). Accepte un chemin ou une image PIL."""
    image = chemin if isinstance(chemin, Image.Image) else Image.open(chemin)
    g = np.asarray(image.convert("L"), dtype=np.uint8)
    morceaux = []
    for p, r in ((8, 1), (16, 2)):                       # texture locale, invariante à l'éclairage
        lbp = local_binary_pattern(g, p, r, method="uniform")
        h, _ = np.histogram(lbp, bins=p + 2, range=(0, p + 2))
        morceaux.append(h / h.sum())
    morceaux.append(hog(g, orientations=9, pixels_per_cell=(25, 25), cells_per_block=(2, 2)))  # orientation des contours
    gf = g.astype(np.float32)
    gy, gx = np.gradient(gf)
    mag = np.hypot(gx, gy)
    morceaux.append(np.array([gf.mean(), gf.std(), *np.percentile(gf, [5, 25, 50, 75, 95]), mag.mean(), mag.std()]))
    return np.concatenate(morceaux).astype(np.float32)


def preparer(dossier: Path, parties: dict, classe_de, classes: list, lire_xml, lister_fichiers) -> dict:
    """{partie: (noms, chemins, y, ensembles de classes annotées)} pour train, val et test."""
    images, xmls = lister_fichiers(dossier)
    sortie = {}
    for partie in ("train", "val", "test"):
        noms = sorted(n for n, p in parties.items() if p == partie and n in images)
        y = np.array([classes.index(classe_de(n)) for n in noms])
        annotees = [{b["classe"] for b in lire_xml(xmls[n])} if n in xmls else set() for n in noms]
        sortie[partie] = (noms, [images[n] for n in noms], y, annotees)
    return sortie


def descripteurs(chemins: list, cache: Path | None) -> np.ndarray:
    if cache is not None and cache.exists():
        d = np.load(cache, allow_pickle=False)
        if str(d["version"]) == VERSION_DESCRIPTEURS and len(d["X"]) == len(chemins):
            return d["X"]
    X = np.stack([extraire(c) for c in chemins])
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, version=VERSION_DESCRIPTEURS)
    return X


def candidats(graine: int) -> dict:
    """Grille volontairement courte : avec 120 images de validation, chaque candidat de plus augmente le risque
    de choisir un modèle juste parce qu'il a eu de la chance sur la validation."""
    c = {}
    for C in (1, 10, 100):
        for gamma in ("scale", 0.001):
            c[f"SVM rbf C={C} gamma={gamma}"] = make_pipeline(StandardScaler(), SVC(C=C, gamma=gamma, random_state=graine))
    for C in (0.1, 1, 10):
        c[f"Régression logistique C={C}"] = make_pipeline(
            StandardScaler(), LogisticRegression(C=C, max_iter=2000, random_state=graine))
    for n in (300,):
        c[f"Forêt aléatoire n={n}"] = RandomForestClassifier(n_estimators=n, random_state=graine, n_jobs=-1)
    return c


def bilan(y, pred, annotees, classes) -> dict:
    tolerant = np.mean([(classes[p] == classes[t]) or (classes[p] in a) for t, p, a in zip(y, pred, annotees)])
    return {"précision": float(np.mean(y == pred)), "F1 macro": float(f1_score(y, pred, average="macro")),
            "précision tolérante": float(tolerant),
            "rappel par type": dict(zip(classes, recall_score(y, pred, average=None, labels=range(len(classes))).round(3)))}


NOM_SAUVEGARDE = "toles_reference.joblib"


def chemins_projet():
    racine = Path(__file__).resolve().parent.parent.parent
    for chemin in (racine / "outils", racine / "projet", Path(__file__).resolve().parent):
        if str(chemin) not in sys.path:
            sys.path.insert(0, str(chemin))
    return racine


def charger_jeu() -> dict:
    """Découpage commun du projet : {partie: (noms, chemins, y, classes annotées)}."""
    import tp_utils as tp
    import config
    import exploration as ex
    parties = tp.decoupage_neu(config.NEU_N_TEST_PAR_CLASSE, config.NEU_N_VAL_PAR_CLASSE, config.GRAINE)
    return preparer(config.DONNEES / "NEU", parties, lambda n: tp._classe_neu(Path(n)), tp.NEU_CLASSES,
                    ex.lire_xml, ex.lister_fichiers)


# 1- Entraînement : choix du modèle sur la validation

def commande_entrainer():
    import tp_utils as tp
    import config
    import joblib

    jeu = charger_jeu()
    t0 = time.time()
    X = {p: descripteurs(jeu[p][1], config.CACHE / f"toles_descripteurs_{p}.npz") for p in ("train", "val")}
    print(f"descripteurs : {X['train'].shape[1]} par image ({time.time() - t0:.0f} s)")
    # le test n'est pas chargé ici : il ne sert qu'une fois, dans le pipeline final
    y_tr, y_va, ann_va = jeu["train"][2], jeu["val"][2], jeu["val"][3]

    lignes, modeles = [], {}
    for nom, modele in candidats(config.GRAINE).items():
        t = time.time()
        modele.fit(X["train"], y_tr)
        b = bilan(y_va, modele.predict(X["val"]), ann_va, tp.NEU_CLASSES)
        modeles[nom] = modele
        lignes.append({"candidat": nom, "F1 macro (val)": round(b["F1 macro"], 3),
                       "précision (val)": round(b["précision"], 3), "durée (s)": round(time.time() - t, 1)})
    tab = pd.DataFrame(lignes).sort_values("F1 macro (val)", ascending=False)
    print("\nCandidats classés par F1 macro sur la validation :")
    print(tab.to_string(index=False))

    meilleur = tab.iloc[0].candidat
    pred = modeles[meilleur].predict(X["val"])
    b = bilan(y_va, pred, ann_va, tp.NEU_CLASSES)
    print(f"\nMeilleur : {meilleur}")
    print(f"validation : précision {b['précision']:.3f}, F1 macro {b['F1 macro']:.3f}, "
          f"précision tolérante {b['précision tolérante']:.3f}")
    print("rappel par type :", {k: float(v) for k, v in b["rappel par type"].items()})
    print("matrice de confusion (lignes = vrai type, colonnes = prédit) :")
    print(pd.DataFrame(confusion_matrix(y_va, pred), index=tp.NEU_CLASSES, columns=tp.NEU_CLASSES).to_string())
    sauvegardes = config.PROJET / "sauvegardes"
    sauvegardes.mkdir(exist_ok=True)
    joblib.dump({"nom": meilleur, "modele": modeles[meilleur], "version_descripteurs": VERSION_DESCRIPTEURS},
                sauvegardes / NOM_SAUVEGARDE)
    print(f"\nmodèle sauvegardé dans {sauvegardes / NOM_SAUVEGARDE}")


# 2- Évaluation depuis la sauvegarde

def evaluer_reference(jeu: dict, partie: str) -> dict:
    """Mesures du modèle sauvegardé sur une partie (val ou test). Aucun réglage n'est fait ici."""
    import config
    import joblib
    import tp_utils as tp
    ref = joblib.load(config.PROJET / "sauvegardes" / NOM_SAUVEGARDE)
    if ref["version_descripteurs"] != VERSION_DESCRIPTEURS:
        raise SystemExit("Descripteurs modifiés depuis l'entraînement : relancer la commande entrainer.")
    X = descripteurs(jeu[partie][1], config.CACHE / f"toles_descripteurs_{partie}.npz")
    pred = ref["modele"].predict(X)
    return {"méthode": f"référence sans DL ({ref['nom']})", **bilan(jeu[partie][2], pred, jeu[partie][3], tp.NEU_CLASSES),
            "prédictions": pred}


def commande_evaluer(partie: str):
    chemins_projet()
    import config
    jeu = charger_jeu()
    b = evaluer_reference(jeu, partie)
    print(f"{b['méthode']}, {partie} ({len(jeu[partie][2])} images) : précision {b['précision']:.3f}, "
          f"F1 macro {b['F1 macro']:.3f}, précision tolérante {b['précision tolérante']:.3f}")
    print("rappel par type :", {k: float(v) for k, v in b["rappel par type"].items()})
    ligne = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()
             if k not in ("rappel par type", "prédictions")}
    ligne.update({f"rappel {k}": float(v) for k, v in b["rappel par type"].items()})
    resultats = config.PROJET / "resultats"
    resultats.mkdir(exist_ok=True)
    pd.DataFrame([ligne]).to_csv(resultats / f"classification_reference_{partie}.csv", index=False)


# 3- Programme principal

def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sous = ap.add_subparsers(dest="commande", required=True)
    sous.add_parser("entrainer")
    v = sous.add_parser("evaluer")
    v.add_argument("--partie", default="val", choices=("val", "test"))
    v.add_argument("--confirmer-test", action="store_true")
    args = ap.parse_args()
    chemins_projet()
    if args.commande == "entrainer":
        commande_entrainer()
    else:
        import localisation_commun as lc
        lc.verifier_partie(args.partie, args.confirmer_test)
        commande_evaluer(args.partie)


if __name__ == "__main__":
    main()
